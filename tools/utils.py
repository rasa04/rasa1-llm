# rasa1/utils.py
import os, math, hashlib, torch
from typing import List, Tuple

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

def build_dataset(token_ids: List[int], C: int):
    if len(token_ids) <= C:
        raise SystemExit(f"Недостаточно токенов для контекста C={C} (len={len(token_ids)}).")
    X, Y = [], []
    for t in range(C, len(token_ids)):
        X.append(token_ids[t - C:t])
        Y.append(tokens := token_ids[t])
    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)

def save_bundle(path, model, words, ctx, mode, vocab_size, seed, embed_dim: int,
                token_re=r"[A-Za-z]+|[А-Яа-яЁё]+|<sep>|<eos>"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    bundle = {
        "state_dict": model.state_dict(),
        "words": words,
        "ctx": ctx,
        "mode": mode,
        "vocab_size": vocab_size,
        "seed": seed,
        "embed_dim": embed_dim,
        "token_re": token_re,
        "arch": "TinyAgg-CxD",
        "format": 2,
    }
    torch.save(bundle, path)
    print(f"[save] Saved: {path} (V={len(words)}, ctx={ctx}, D={embed_dim})")

def load_bundle(path, device=None):
    return torch.load(path, map_location=device or "cpu")
