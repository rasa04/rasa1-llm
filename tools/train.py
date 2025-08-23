import torch
from dataclasses import dataclass
from typing import Optional
from .data import build_tokens_and_vocab
from .model import TinyGPT10
from .utils import pick_device, build_EPB, build_dataset, save_bundle, load_bundle

@dataclass
class TrainConfig:
    mode: str = "lm"           # "lm" или "ruen"
    max_items: int = 4000
    vocab_size: int = 8000
    steps: int = 1500
    batch: int = 256
    ctx: int = 5               # 2*ctx = число обучаемых параметров
    seed: int = 42
    resume: Optional[str] = None
    save_to: str = "artifacts/tiny10.pt"

def train_and_save(cfg: TrainConfig):
    torch.manual_seed(cfg.seed)
    device = pick_device()
    print(f"[device] {device.type.upper()} | mode={cfg.mode}")

    # Если резюм — используем старый вокаб/EPB, иначе строим с нуля
    if cfg.resume:
        ckpt = load_bundle(cfg.resume, device)
        words = ckpt["words"]
        ctx_loaded = ckpt.get("ctx", cfg.ctx)
        if ctx_loaded != cfg.ctx:
            print(f"[warn] ckpt.ctx={ctx_loaded} != args.ctx={cfg.ctx} -> используем args.ctx={cfg.ctx}")
        # новый поток токенов, но с фиксированным словарём
        words, vocab, inv_vocab, token_ids = build_tokens_and_vocab(cfg.mode, cfg.max_items, cfg.vocab_size,
                                                                    words_override=words)
        X, Y = build_dataset(token_ids, cfg.ctx)
        N = X.size(0)
        if N < cfg.batch:
            print(f"[warn] batch {cfg.batch} > dataset {N} -> batch={N}")
            cfg.batch = N
        # Восстанавливаем EPB из чекпоинта и создаём модель
        sd = ckpt["state_dict"]
        E, P, B = sd["E"], sd["P"], sd["B"]
        model = TinyGPT10(E, P, B, cfg.ctx).to(device)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[resume] loaded: missing={missing}, unexpected={unexpected}")
    else:
        # свежий словарь и EPB
        words, vocab, inv_vocab, token_ids = build_tokens_and_vocab(cfg.mode, cfg.max_items, cfg.vocab_size)
        X, Y = build_dataset(token_ids, cfg.ctx)
        N = X.size(0)
        if N < cfg.batch:
            print(f"[warn] batch {cfg.batch} > dataset {N} -> batch={N}")
            cfg.batch = N
        E, P, B = build_EPB(words, seed=123)
        model = TinyGPT10(E, P, B, cfg.ctx).to(device)

    print(f"Vocab size: {len(words)}, tokens: {len(token_ids)}")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"TRAINABLE params = {n_params} (ожид. {2*cfg.ctx})")
    assert n_params == 2 * cfg.ctx

    opt = torch.optim.AdamW(model.parameters(), lr=0.1)
    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()
    for step in range(1, cfg.steps + 1):
        idx = torch.randint(0, len(X), (cfg.batch,))
        xb = X[idx].to(device, non_blocking=True)
        yb = Y[idx].to(device, non_blocking=True)
        logits = model(xb)
        loss = loss_fn(logits, yb)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % 300 == 0 or step == 1:
            print(f"step {step:4d}/{cfg.steps}: loss={loss.item():.4f}")

    save_bundle(cfg.save_to, model, words, cfg.ctx, cfg.mode, cfg.vocab_size, cfg.seed)

    # маленькая демка
    model.eval()
    with torch.no_grad():
        ctx_ids = X[-1].unsqueeze(0).to(device)
        probs = torch.softmax(model(ctx_ids), dim=-1)[0].to("cpu")
        topk = torch.topk(probs, k=min(10, len(words)))
        inv_vocab = {i:w for i,w in enumerate(words)}
        print("\nTop:", ", ".join(inv_vocab[i.item()] for i in topk.indices))
