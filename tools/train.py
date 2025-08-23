# tools/train.py
import torch
from dataclasses import dataclass
from typing import Optional, List
from .data import build_tokens_and_vocab
from .model import TinyAgg
from .utils import pick_device, build_EPB, build_dataset, save_bundle, load_bundle

@dataclass
class TrainConfig:
    mode: str = "lm"
    max_items: int = 4000
    vocab_size: int = 8000
    steps: int = 10000
    batch: int = 256
    ctx: int = 128
    embed_dim: int = 128
    seed: int = 42
    resume: Optional[str] = None
    save_to: str = "artifacts/tiny.pt"
    train_head: bool = False
    train_embed: bool = False
    always_tokens: Optional[List[str]] = None
    log_every: int = 1000
    cache_dir: str = "cache"

def train_and_save(cfg: TrainConfig):
    torch.manual_seed(cfg.seed)
    device = pick_device()
    print(f"[device] {device.type.upper()} | mode={cfg.mode} | D={cfg.embed_dim}")

    if cfg.resume:
        ckpt = load_bundle(cfg.resume, device)
        words_old = ckpt["words"]
        words, vocab, inv_vocab, token_ids = build_tokens_and_vocab(
            cfg.mode, cfg.max_items, cfg.vocab_size,
            words_override=words_old, always_include=cfg.always_tokens,
            cache_dir=cfg.cache_dir
        )
        X, Y = build_dataset(token_ids, cfg.ctx)
        E, P, B = ckpt["state_dict"]["E"], ckpt["state_dict"]["P"], ckpt["state_dict"]["B"]
        D = E.size(1)
        model = TinyAgg(E, P, B, cfg.ctx, D, cfg.train_head, cfg.train_embed).to(device)
        missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
        print(f"[resume] loaded: missing={missing}, unexpected={unexpected}")
    else:
        words, vocab, inv_vocab, token_ids = build_tokens_and_vocab(
            cfg.mode, cfg.max_items, cfg.vocab_size,
            always_include=cfg.always_tokens, cache_dir=cfg.cache_dir
        )
        X, Y = build_dataset(token_ids, cfg.ctx)
        E, P, B = build_EPB(words, D=cfg.embed_dim, seed=123)
        D = cfg.embed_dim
        model = TinyAgg(E, P, B, cfg.ctx, D, cfg.train_head, cfg.train_embed).to(device)

    N = X.size(0)
    if N < cfg.batch:
        print(f"[warn] batch {cfg.batch} > dataset {N} -> batch={N}")
        cfg.batch = N

    print(f"Vocab size: {len(words)}, tokens: {len(token_ids)}")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"TRAINABLE params = {n_params} (= C*D {'+ head/embed' if (cfg.train_head or cfg.train_embed) else ''})")

    opt = torch.optim.AdamW(model.parameters(), lr=0.05)
    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()
    for step in range(1, cfg.steps + 1):
        idx = torch.randint(0, N, (cfg.batch,))
        xb = X[idx].to(device, non_blocking=True); yb = Y[idx].to(device, non_blocking=True)
        loss = loss_fn(model(xb), yb)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % cfg.log_every == 0 or step == 1:
            print(f"step {step:5d}/{cfg.steps}: loss={loss.item():.4f}")

    save_bundle(cfg.save_to, model, words, cfg.ctx, cfg.mode, cfg.vocab_size, cfg.seed, embed_dim=D)

    # демо
    model.eval()
    with torch.no_grad():
        xb = X[-1:].to(device)
        probs = torch.softmax(model(xb), dim=-1)[0].cpu()
        topk = torch.topk(probs, k=min(10, len(words)))
        inv_vocab = {i:w for i,w in enumerate(words)}
        print("\nTop:", ", ".join(inv_vocab[i.item()] for i in topk.indices))
