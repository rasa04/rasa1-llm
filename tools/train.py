# tools/train.py
import math
import time
import torch
from dataclasses import dataclass
from typing import Optional, List, Dict

from .data import build_tokens_and_vocab
from .model import TinyAgg
from .utils import (
    pick_device, build_EPB, save_bundle, load_bundle,
    OnlineBatcher, tokens_to_tensor_info
)

# submodules (см. ниже файлы в tools/train/)
from .trainer.optim import build_optimizer_and_groups
from .trainer.schedule import WarmupCosine
from .trainer.ema import EMA
from .trainer.loops import evaluate_avg_loss


@dataclass
class TrainConfig:
    # ---- данные ----
    mode: str = "lm"
    max_items: int = 10_000
    vocab_size: int = 10_000
    cache_dir: str = "cache"

    # ---- модель ----
    ctx: int = 256
    embed_dim: int = 640
    train_head: bool = False
    train_embed: bool = False

    # ---- обучение ----
    steps: int = 10_000
    batch: int = 256
    grad_accum: int = 1
    seed: int = 42

    # ---- лоссы/регуляризация ----
    label_smoothing: float = 0.1
    clip_grad_norm: float = 1.0
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.99

    # ---- лернинг-рэйты (базовые) ----
    lr_body: float = 3e-3
    lr_head: float = 3e-4
    lr_embed: float = 1e-3

    # ---- расписание ----
    warmup_steps: int = 0          # 0 => 10% от steps
    min_lr_ratio: float = 0.1      # финальный LR = base_lr * min_lr_ratio

    # ---- AMP / compile / EMA ----
    amp: bool = True               # autocast+GradScaler
    compile: bool = False          # torch.compile (2.5+)
    ema_decay: float = 0.0         # 0 = выключено; напр. 0.999

    # ---- валидация/лог/чекпоинты ----
    eval_every: int = 0            # каждые N шагов; 0 = не валидируем
    val_tokens: int = 1_000_000    # сколько токенов на вал (макс)
    log_every: int = 1000
    save_every: int = 0            # промежуточные сейвы; 0 = выкл
    save_best: bool = True

    # ---- ввод/вывод ----
    resume: Optional[str] = None
    save_to: str = "artifacts/rasa.pt"
    always_tokens: Optional[List[str]] = None


def _amp_dtype(device: torch.device):
    if device.type != "cuda":
        return torch.float32
    try:
        # на 3060 bf16 обычно доступен
        if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            return torch.bfloat16
    except Exception:
        pass
    return torch.float16


def _split_train_val(token_ids: List[int], want_val_tokens: int) -> Dict[str, List[int]]:
    L = len(token_ids)
    val_len = min(max(50_000, L // 50), min(want_val_tokens, L // 5))  # 2%..20% датасета, но не меньше 50k
    if val_len < 50_000:  # если датасет совсем мал, отдаём всё под train
        return {"train": token_ids, "val": []}
    return {"train": token_ids[:-val_len], "val": token_ids[-val_len:]}


def train_and_save(cfg: TrainConfig):
    # --- детерминированность
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = pick_device()
    print(f"[device] {device.type.upper()} | mode={cfg.mode} | D={cfg.embed_dim}")

    # --- данные
    if cfg.resume:
        ckpt = load_bundle(cfg.resume, device)
        words_old = ckpt["words"]
        words, vocab, inv_vocab, token_ids = build_tokens_and_vocab(
            cfg.mode, cfg.max_items, cfg.vocab_size,
            words_override=words_old,
            always_include=cfg.always_tokens,
            cache_dir=cfg.cache_dir,
        )
        E, P, B = ckpt["state_dict"]["E"], ckpt["state_dict"]["P"], ckpt["state_dict"]["B"]
        D = E.size(1)
        model = TinyAgg(E, P, B, cfg.ctx, D, cfg.train_head, cfg.train_embed).to(device)
        missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
        print(f"[resume] loaded: missing={missing}, unexpected={unexpected}")
    else:
        words, vocab, inv_vocab, token_ids = build_tokens_and_vocab(
            cfg.mode, cfg.max_items, cfg.vocab_size,
            always_include=cfg.always_tokens,
            cache_dir=cfg.cache_dir,
        )
        E, P, B = build_EPB(words, D=cfg.embed_dim, seed=123)
        D = cfg.embed_dim
        model = TinyAgg(E, P, B, cfg.ctx, D, cfg.train_head, cfg.train_embed).to(device)

    # --- инфо
    L = len(token_ids)
    if L <= cfg.ctx + 1:
        raise SystemExit(f"Too few tokens: {L} (need > ctx+1={cfg.ctx+1})")
    print(f"Vocab size: {len(words)}, tokens: {L} | tokens_tensor={tokens_to_tensor_info(token_ids)}")

    # --- train/val разбиение
    splits = _split_train_val(token_ids, cfg.val_tokens)
    tr_ids, val_ids = splits["train"], splits["val"]
    if val_ids:
        print(f"[split] train_tokens={len(tr_ids):,} | val_tokens={len(val_ids):,}")
    else:
        print("[split] no validation split (too few tokens)")

    # --- оптимизатор + LR-группы
    opt, base_lrs = build_optimizer_and_groups(
        model,
        lr_body=cfg.lr_body,
        lr_head=cfg.lr_head,
        lr_embed=cfg.lr_embed,
        betas=(cfg.beta1, cfg.beta2),
        weight_decay=cfg.weight_decay,
    )

    # --- лосс
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    # --- шедулер (warmup + cosine)
    warmup = cfg.warmup_steps or max(100, int(0.1 * cfg.steps))
    sched = WarmupCosine(total_steps=cfg.steps, warmup_steps=warmup, min_lr_ratio=cfg.min_lr_ratio)

    # --- AMP
    use_amp = bool(cfg.amp and device.type == "cuda")
    amp_dtype = _amp_dtype(device)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # --- EMA (по trainable параметрам)
    ema = EMA(model, decay=cfg.ema_decay) if cfg.ema_decay and cfg.ema_decay < 1.0 else None

    # --- компиляция
    if cfg.compile and hasattr(torch, "compile"):
        model = torch.compile(model)  # noqa

    # --- батчеры
    train_batcher = OnlineBatcher(tr_ids, ctx=cfg.ctx, batch=cfg.batch, device=device)
    val_batcher = OnlineBatcher(val_ids, ctx=cfg.ctx, batch=cfg.batch, device=device) if val_ids else None

    # --- счётчики/лог
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"TRAINABLE params = {n_params} (= C*D {'+ head' if cfg.train_head else ''}{' + embed' if cfg.train_embed else ''})")
    print(f"[optim] groups: body={base_lrs['body']:.4g} | head={base_lrs['head']:.4g} | embed={base_lrs['embed']:.4g}")
    if use_amp:
        print(f"[amp] autocast dtype={amp_dtype}")

    model.train()
    opt.zero_grad(set_to_none=True)

    seen_tokens = 0
    t0 = time.perf_counter()
    best_val = float("inf")
    best_path = cfg.save_to.replace(".pt", ".best.pt")

    def _apply_lr_scale(step: int):
        scale = sched.scale(step)
        for pg in opt.param_groups:
            # у каждого pg запомнен свой base_lr
            pg["lr"] = pg.get("_base_lr", pg["lr"]) * scale

    # --- основной цикл
    for step in range(1, cfg.steps + 1):
        _apply_lr_scale(step)

        total_loss = 0.0
        for micro in range(cfg.grad_accum):
            xb, yb = train_batcher.sample_batch(b_override=cfg.batch)

            with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                logits = model(xb)
                loss = loss_fn(logits, yb) / cfg.grad_accum

            scaler.scale(loss).backward()
            total_loss += loss.detach().item()

        # grad-clip
        if cfg.clip_grad_norm and cfg.clip_grad_norm > 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad_norm)

        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

        # EMA обновление
        if ema is not None:
            ema.update(model)

        seen_tokens += cfg.grad_accum * cfg.batch * cfg.ctx

        # ---- лог
        if step % cfg.log_every == 0 or step == 1:
            dt = time.perf_counter() - t0
            tps = seen_tokens / max(dt, 1e-9)
            print(f"step {step:5d}/{cfg.steps}: loss={total_loss:.4f} | {tps:,.0f} tok/s | B={cfg.batch} x {cfg.grad_accum}")
            t0 = time.perf_counter()
            seen_tokens = 0

        # ---- eval/best-ckpt
        do_eval = (cfg.eval_every and (step % cfg.eval_every == 0)) and val_batcher is not None
        if do_eval:
            model.eval()
            if ema is not None:
                ema.swap_to_eval(model)
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                # ≈ 200k токенов на валидацию по умолчанию
                eval_batches = max(10, 200_000 // max(1, cfg.batch * cfg.ctx))
                val_loss = evaluate_avg_loss(model, val_batcher, eval_batches, loss_fn)
            if ema is not None:
                ema.swap_back(model)
            model.train()
            print(f"[val] step {step}: loss={val_loss:.4f}  (≈{eval_batches * cfg.batch * cfg.ctx:,} tokens)")

            if cfg.save_best and val_loss < best_val:
                best_val = val_loss
                save_bundle(best_path, model, words, cfg.ctx, cfg.mode, cfg.vocab_size, cfg.seed, embed_dim=D)

        # ---- промежуточные сейвы
        if cfg.save_every and (step % cfg.save_every == 0):
            path_mid = cfg.save_to.replace(".pt", f".step{step}.pt")
            save_bundle(path_mid, model, words, cfg.ctx, cfg.mode, cfg.vocab_size, cfg.seed, embed_dim=D)

    # --- финальный сейв
    save_bundle(cfg.save_to, model, words, cfg.ctx, cfg.mode, cfg.vocab_size, cfg.seed, embed_dim=D)

    # --- демо top-k (EMA берём, если есть)
    model.eval()
    if ema is not None:
        ema.swap_to_eval(model)
    with torch.no_grad():
        xb, _ = train_batcher.sample_batch(b_override=1)
        probs = torch.softmax(model(xb), dim=-1)[0].cpu()
        topk = torch.topk(probs, k=min(10, len(words)))
        inv_vocab = {i: w for i, w in enumerate(words)}
        print("\nTop:", ", ".join(inv_vocab[i.item()] for i in topk.indices))
    if ema is not None:
        ema.swap_back(model)
