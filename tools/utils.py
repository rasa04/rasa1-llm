import os, math, hashlib, torch
from typing import List, Tuple

def pick_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

@torch.no_grad()
def frozen_embed_2d(token: str) -> torch.Tensor:
    h = int(hashlib.sha1(token.encode("utf-8")).hexdigest(), 16)
    mod = 1_000_003
    a = ((h % mod) / mod) * 2.0 - 1.0
    b = (((h // mod) % mod) / mod) * 2.0 - 1.0
    return torch.tensor([a, b], dtype=torch.float32)

def build_EPB(words: List[str], seed: int = 123) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    E = torch.stack([frozen_embed_2d(w) for w in words])  # [V,2]
    g = torch.Generator().manual_seed(seed)
    P = torch.randn(2, len(words), generator=g) / math.sqrt(2.0)  # [2,V]
    B = torch.randn(len(words), generator=g) * 0.01                # [V]
    return E, P, B

def build_dataset(token_ids: List[int], C: int):
    if len(token_ids) <= C:
        raise SystemExit(f"Недостаточно токенов для контекста C={C} (len={len(token_ids)}).")
    X, Y = [], []
    for t in range(C, len(token_ids)):
        X.append(token_ids[t - C:t])
        Y.append(token_ids[t])
    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)

def save_bundle(path, model, words, ctx, mode, vocab_size, seed, token_re=r"[A-Za-z]+|[А-Яа-яЁё]+|<sep>|<eos>"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    bundle = {
        "state_dict": model.state_dict(),   # включает buffers E, P, B и параметры a/b
        "words": words,                     # вокаб в том же порядке
        "ctx": ctx,
        "mode": mode,
        "vocab_size": vocab_size,
        "seed": seed,
        "token_re": token_re,
        "arch": "TinyGPT10-2d-fixed",
        "format": 1,
    }
    torch.save(bundle, path)
    print(f"[save] Saved: {path} (V={len(words)}, ctx={ctx})")

def load_bundle(path, device=None):
    return torch.load(path, map_location=device or "cpu")
