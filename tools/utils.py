# tools/utils.py
import os, math, hashlib, torch
from typing import List, Tuple, Optional

def pick_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

@torch.no_grad()
def frozen_embed_nd(token: str, D: int) -> torch.Tensor:
    # детерминированный «случайный» вектор из хэша токена
    seed = int.from_bytes(hashlib.sha1(token.encode("utf-8")).digest()[:8], "little")
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(D, generator=g)
    v = v / (v.norm() + 1e-8)
    return v.to(torch.float32)

def build_EPB(words: List[str], D: int = 2, seed: int = 123) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    E = torch.stack([frozen_embed_nd(w, D) for w in words])           # [V,D]
    g = torch.Generator().manual_seed(seed)
    P = torch.randn(D, len(words), generator=g) / math.sqrt(D)        # [D,V]
    B = torch.randn(len(words), generator=g) * 0.01                   # [V]
    return E, P, B

# ---------- RAM-safe online batching ----------

class OnlineBatcher:
    """
    Держим только 1D tokens[int32] на CPU и формируем батчи на лету.
    Возвращаем на device готовые long-индексы.
    """
    def __init__(self, token_ids: List[int], ctx: int, batch: int, device: torch.device):
        self.ctx = int(ctx)
        self.batch = int(batch)
        self.device = device

        # Храним компактно: int32 на CPU
        self.tokens_cpu = torch.as_tensor(token_ids, dtype=torch.int32, device="cpu")
        self.L = int(self.tokens_cpu.numel())
        if self.L <= self.ctx + 1:
            raise ValueError(f"Too few tokens: {self.L} (need > {self.ctx+1})")

        # "ленивая" оконная view: [L-C, C+1] — без копии памяти
        self.windows = self.tokens_cpu.unfold(0, self.ctx + 1, 1)  # shape: [L-C, C+1]

        # Рэнгены
        self.cpu_gen = torch.Generator(device="cpu").manual_seed(1234)
        self.ar_ctx = torch.arange(self.ctx, dtype=torch.int64, device="cpu")  # для индексации

    def sample_batch(self, b_override: Optional[int] = None):
        B = int(b_override or self.batch)
        max_row = self.L - self.ctx - 1
        # случайные строки из окон
        row_idx = torch.randint(0, max_row, (B,), generator=self.cpu_gen)
        # берём окна и делим на (x,y)
        bw = self.windows.index_select(0, row_idx)                # [B, C+1] int32 view
        xb = bw[:, :self.ctx].to(dtype=torch.int64)               # индексы должны быть long
        yb = bw[:, self.ctx].to(dtype=torch.int64)

        # на device (non_blocking=True ускоряет pinned-копии)
        xb = xb.to(self.device, non_blocking=True)
        yb = yb.to(self.device, non_blocking=True)
        return xb, yb

def tokens_to_tensor_info(token_ids: List[int]) -> str:
    L = len(token_ids)
    approx_mb = L * 4 / (1024**2)  # int32
    return f"len={L}, ~{approx_mb:.1f} MB (int32)"

# ---------- чекпоинт ----------

def save_bundle(path, model, words, ctx, mode, vocab_size, seed, embed_dim: int,
                token_re=r"[A-Za-z]+|[А-Яа-яЁё]+|<sep>|<eos>",
                always_tokens=None,
                tokenizer_kind: Optional[str] = None,
                tokenizer_path: Optional[str] = None,
                spm_model_bytes: Optional[bytes] = None,   # <— добавили
                arch: Optional[str] = None,                # <— добавили
                amp_dtype: Optional[str] = None,           # <— опционально логируем
                **kwargs):                                  # <— проглатываем лишнее
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    # Соберём метаданные токенизатора в двух форматах (новый + совместимость со старым)
    tok_meta = {}
    if tokenizer_kind: tok_meta["kind"] = tokenizer_kind
    if tokenizer_path: tok_meta["path"] = tokenizer_path
    if spm_model_bytes is not None:
        tok_meta["spm_bytes"] = spm_model_bytes  # удобно для автономного чата

    bundle = {
        "state_dict": model.state_dict(),
        "words": words,
        "ctx": ctx,
        "mode": mode,
        "vocab_size": vocab_size,
        "seed": seed,
        "embed_dim": embed_dim,
        "token_re": token_re,
        "always_tokens": always_tokens,
        "tokenizer": tok_meta,                # старый путь чтения в chat_with_rasa
        "tokenizer_kind": tokenizer_kind,     # плоские поля — новый путь
        "tokenizer_path": tokenizer_path,
        "amp_dtype": amp_dtype,
        "arch": arch or "TinyAgg-CxD",        # если не передали — оставим дефолт
        "format": 3,
    }
    torch.save(bundle, path)
    tinfo = []
    if tokenizer_kind: tinfo.append(f"tok={tokenizer_kind}")
    if arch: tinfo.append(f"arch={arch}")
    print(f"[save] Saved: {path} (V={len(words)}, ctx={ctx}, D={embed_dim}"
          + (", " + ", ".join(tinfo) if tinfo else "") + ")")

def load_bundle(path, device=None):
    return torch.load(path, map_location=device or "cpu")
