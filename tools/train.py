# tools/train.py
import math, time, torch, os
from dataclasses import dataclass
from typing import Optional, List
from .data import build_tokens_and_vocab, stream_wikipedia_ru_en, stream_opus_ru_en
from .model import TinyAgg, TinyTX
from .utils import (
    pick_device, build_EPB, save_bundle, load_bundle,
    OnlineBatcher, tokens_to_tensor_info
)

@dataclass
class TrainConfig:
    # данные
    mode: str = "lm"
    max_items: int = 10000
    vocab_size: int = 16000
    cache_dir: str = "cache"
    tokenizer: str = "spm"                # "spm"|"regex"
    spm_sample_items: int = 50000

    # модель
    arch: str = "tx"                      # "tx"|"agg"
    ctx: int = 256
    embed_dim: int = 512
    # гиперы TinyTX
    n_layers: int = 2
    n_heads: int = 8
    mlp_mult: float = 4.0
    attn_drop: float = 0.0
    resid_drop: float = 0.0
    mlp_drop: float = 0.0

    # обучение
    steps: int = 20000
    batch: int = 256
    grad_accum: int = 1
    seed: int = 42
    resume: Optional[str] = None
    save_to: str = "artifacts/rasa.pt"
    train_head: bool = False
    train_embed: bool = False
    always_tokens: Optional[List[str]] = None
    log_every: int = 1000

    # оптимизатор и регуляризация
    lr_body: float = 3e-3
    lr_head: float = 3e-4
    lr_embed: float = 1e-3
    weight_decay: float = 0.01
    label_smoothing: float = 0.05
    clip_grad_norm: float = 1.0

    # шедулер
    warmup_steps: int = 2000
    min_lr_ratio: float = 0.05  # финальный LR = base_lr * min_lr_ratio

    # AMP
    amp_dtype: str = "bf16"  # "bf16"|"fp16"|"off"

def _build_model(E, P, B, cfg: TrainConfig):
    arch = cfg.arch.lower()
    if arch == "agg":
        return TinyAgg(E, P, B, cfg.ctx, E.size(1), cfg.train_head, cfg.train_embed), "TinyAgg"
    elif arch == "tx":
        m = TinyTX(
            E, P, B, cfg.ctx, E.size(1),
            n_layers=cfg.n_layers, n_heads=cfg.n_heads, mlp_mult=cfg.mlp_mult,
            attn_drop=cfg.attn_drop, resid_drop=cfg.resid_drop, mlp_drop=cfg.mlp_drop,
            train_head=cfg.train_head, train_embed=cfg.train_embed
        )
        return m, "TinyTX"
    else:
        raise SystemExit(f"unknown arch={cfg.arch}")

def _lr_scale(step: int, warmup: int, total: int, min_ratio: float) -> float:
    if step <= warmup:
        return step / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    # cos → [1 .. min_ratio]
    return (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t)))

def train_and_save(cfg: TrainConfig):
    torch.manual_seed(cfg.seed)
    device = pick_device()
    print(f"[device] {device.type.upper()} | mode={cfg.mode} | D={cfg.embed_dim}")

    # ------- 1) данные (SPM по умолчанию) -------
    if cfg.resume:
        ckpt = load_bundle(cfg.resume, device)
        words_old = ckpt["words"]
        # при резюме — фиксируем словарь (для regex режима), но в spm это игнорируется
        words, vocab, inv_vocab, token_ids = build_tokens_and_vocab(
            cfg.mode, cfg.max_items, cfg.vocab_size,
            words_override=words_old,
            always_include=cfg.always_tokens,
            cache_dir=cfg.cache_dir,
            tokenizer=cfg.tokenizer,
            spm_sample_items=cfg.spm_sample_items
        )
        E, P, B = ckpt["state_dict"]["E"], ckpt["state_dict"]["P"], ckpt["state_dict"]["B"]
        D = E.size(1)
    else:
        words, vocab, inv_vocab, token_ids = build_tokens_and_vocab(
            cfg.mode, cfg.max_items, cfg.vocab_size,
            always_include=cfg.always_tokens,
            cache_dir=cfg.cache_dir,
            tokenizer=cfg.tokenizer,
            spm_sample_items=cfg.spm_sample_items
        )
        E, P, B = build_EPB(words, D=cfg.embed_dim, seed=123)
        D = cfg.embed_dim

    L = len(token_ids)
    if L <= cfg.ctx + 1:
        raise SystemExit(f"Too few tokens: {L} (need > {cfg.ctx+1})")
    print(f"Vocab size: {len(words)}, tokens: {L} | tokens_tensor={tokens_to_tensor_info(token_ids)}")

    # валидация: последний 1e6 токенов (или 1/50 корпуса)
    VAL_N = min(1_000_000, L // 50)
    train_tokens = L - VAL_N
    print(f"[split] train_tokens={train_tokens:,} | val_tokens={VAL_N:,}")

    # ------- 2) модель -------
    model, arch_name = _build_model(E, P, B, cfg)
    model = model.to(device)

    # при резюме — можно подгрузить веса
    if cfg.resume:
        missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
        print(f"[resume] loaded: missing={missing}, unexpected={unexpected}")

    # ------- 3) оптимизатор / группы -------
    head_names = {"P", "B"}; embed_names = {"E"}
    head_params, embed_params, body_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        if name in head_names:   head_params.append(p)
        elif name in embed_names: embed_params.append(p)
        else:                    body_params.append(p)

    param_groups = []
    base_lrs = []
    if body_params:
        param_groups.append({"params": body_params, "lr": cfg.lr_body})
        base_lrs.append(cfg.lr_body)
    if head_params:
        param_groups.append({"params": head_params, "lr": cfg.lr_head})
        base_lrs.append(cfg.lr_head)
    if embed_params:
        param_groups.append({"params": embed_params, "lr": cfg.lr_embed})
        base_lrs.append(cfg.lr_embed)

    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.99), weight_decay=cfg.weight_decay)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"TRAINABLE params = {n_params} (= C*D {'+ head + embed' if (cfg.train_head or cfg.train_embed) else ''})")
    print(f"[optim] groups: body={cfg.lr_body} | head={cfg.lr_head} | embed={cfg.lr_embed}")

    # ------- 4) лосс и AMP -------
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    use_amp = (cfg.amp_dtype.lower() != "off")
    amp_dtype = torch.bfloat16 if cfg.amp_dtype.lower()=="bf16" else torch.float16
    if use_amp:
        print(f"[amp] autocast dtype={amp_dtype}")

    # ------- 5) батчеры -------
    batcher_train = OnlineBatcher(token_ids[:train_tokens], ctx=cfg.ctx, batch=cfg.batch, device=device)
    batcher_val   = OnlineBatcher(token_ids[train_tokens:], ctx=cfg.ctx, batch=cfg.batch, device=device)

    # Новый API GradScaler (устраняем FutureWarning)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    seen_tokens = 0
    t0 = time.perf_counter()
    best_val = float("inf")
    warmup = int(cfg.warmup_steps)

    model.train()
    opt.zero_grad(set_to_none=True)

    for step in range(1, cfg.steps + 1):
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            xb, yb = batcher_train.sample_batch()
            logits = model(xb)
            loss = loss_fn(logits, yb) / max(1, cfg.grad_accum)

        scaler.scale(loss).backward()

        if step % cfg.grad_accum == 0:
            # LR schedule
            scale = _lr_scale(step, warmup, cfg.steps, cfg.min_lr_ratio)
            for pg, base in zip(opt.param_groups, base_lrs):
                pg["lr"] = base * scale

            if cfg.clip_grad_norm > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad_norm)

            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

        seen_tokens += xb.size(0) * xb.size(1)

        if step % cfg.log_every == 0 or step == 1:
            # валидация на одном батче (быстро)
            model.eval()
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                xvb, yvb = batcher_val.sample_batch()
                vloss = loss_fn(model(xvb), yvb)
            model.train()

            dt = time.perf_counter() - t0
            tps = seen_tokens / max(dt, 1e-9)
            print(f"step {step:5d}/{cfg.steps}: loss={loss.item()*cfg.grad_accum:.4f} | vloss={vloss.item():.4f} | {tps:,.0f} tok/s | B={cfg.batch} x {cfg.grad_accum}")
            t0 = time.perf_counter(); seen_tokens = 0

            if vloss.item() < best_val:
                best_val = vloss.item()
                # сохраняем «лучший» — добавляем мету токенайзера и arch
                spm_path = None
                spm_bytes = None
                if cfg.tokenizer == "spm":
                    spm_path = os.path.join(cfg.cache_dir, "tokenizers", f"lm_spm{cfg.vocab_size}.model")
                    if os.path.exists(spm_path):
                        with open(spm_path, "rb") as f:
                            spm_bytes = f.read()
                    else:
                        print(f"[warn] SPM model not found at {spm_path}")
                save_bundle(
                    cfg.save_to.replace(".pt","_best.pt"),
                    model, words, cfg.ctx, cfg.mode, cfg.vocab_size, cfg.seed,
                    embed_dim=D,
                    tokenizer_kind=cfg.tokenizer,
                    tokenizer_path=spm_path,
                    spm_model_bytes=spm_bytes,
                    arch=arch_name,
                    amp_dtype=cfg.amp_dtype,
                )

    # финальный сейв (те же метаданные токенизатора)
    spm_path = None
    spm_bytes = None
    if cfg.tokenizer == "spm":
        spm_path = os.path.join(cfg.cache_dir, "tokenizers", f"lm_spm{cfg.vocab_size}.model")
        if os.path.exists(spm_path):
            with open(spm_path, "rb") as f:
                spm_bytes = f.read()
        else:
            print(f"[warn] SPM model not found at {spm_path}")
    save_bundle(
        cfg.save_to,
        model, words, cfg.ctx, cfg.mode, cfg.vocab_size, cfg.seed,
        embed_dim=D,
        tokenizer_kind=cfg.tokenizer,
        tokenizer_path=spm_path,
        spm_model_bytes=spm_bytes,
        arch=arch_name,
        amp_dtype=cfg.amp_dtype,
    )

    # демо top-k
    model.eval()
    with torch.no_grad():
        xb, _ = batcher_train.sample_batch(b_override=1)
        probs = torch.softmax(model(xb), dim=-1)[0].cpu()
        topk = torch.topk(probs, k=min(10, len(words)))
        inv_vocab = {i:w for i,w in enumerate(words)}
        print("\nTop:", ", ".join(inv_vocab[i.item()] for i in topk.indices))
