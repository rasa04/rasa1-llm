# chat_with_rasa.py
import argparse, time, os, torch
from tools.model import TinyAgg, TinyTX
from tools.utils import pick_device, load_bundle

try:
    import sentencepiece as spm
    _HAS_SPM = True
except Exception:
    _HAS_SPM = False


def apply_rep_penalty(logits: torch.Tensor, generated_ids, penalty: float):
    """CTRL-style repetition penalty: понижает логиты уже встречавшихся токенов."""
    if penalty <= 1.0 or not generated_ids:
        return logits
    for t in set(generated_ids):
        v = logits[t].item()
        if v > 0:
            logits[t] /= penalty
        else:
            logits[t] *= penalty
    return logits


def mask_no_repeat_ngram(logits: torch.Tensor, ctx_ids, n: int):
    """Запрещаем продолжать последний (n-1)-порядок уже встречавшимся n-граммам."""
    if n <= 1 or len(ctx_ids) < n - 1:
        return logits
    prefix = tuple(ctx_ids[-(n - 1):])
    banned = set()
    for i in range(len(ctx_ids) - n + 1):
        if tuple(ctx_ids[i:i + n - 1]) == prefix:
            banned.add(ctx_ids[i + n - 1])
    if banned:
        logits[list(banned)] = -float("inf")
    return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--max_new", type=int, default=40)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--rep_penalty", type=float, default=1.15)
    ap.add_argument("--no_repeat_ngram", type=int, default=3)
    ap.add_argument("--spm", type=str, default=None, help="Путь к .model (опц., перекрывает путь из ckpt)")
    args = ap.parse_args()

    device = pick_device()
    ckpt = load_bundle(args.ckpt, device)
    words = ckpt["words"]; V = len(words)
    vocab = {w: i for i, w in enumerate(words)}
    inv_vocab = {i: w for w, i in vocab.items()}
    C = ckpt.get("ctx", 128); D = ckpt.get("embed_dim", 512)
    arch = str(ckpt.get("arch", "TinyTX"))

    sd = ckpt["state_dict"]
    E, P, B = sd["E"], sd["P"], sd["B"]

    # восстановим модель (терпим суффиксы в arch)
    if arch.startswith("TinyAgg"):
        model = TinyAgg(E, P, B, C, D, train_head=False, train_embed=False).to(device)
    elif arch.startswith("TinyTX"):
        model = TinyTX(
            E, P, B, C, D,
            n_layers=ckpt.get("n_layers", 2),
            n_heads=ckpt.get("n_heads", 8),
            mlp_mult=ckpt.get("mlp_mult", 4.0),
            train_head=False, train_embed=False
        ).to(device)
    else:
        raise ValueError(f"Unknown arch in ckpt: {arch}")

    model.load_state_dict(sd, strict=False)
    model.eval()
    print(f"[loaded] {args.ckpt} | V={V}, ctx={C}, D={D} | arch={arch}")

    # --- токенизация: SPM из ckpt (байты/путь) или из аргумента --spm ---
    sp = None
    tok_meta = ckpt.get("tokenizer", {})  # старый формат: {"kind":"spm","spm_bytes":...,"path":...}
    tok_kind = ckpt.get("tokenizer_kind", tok_meta.get("kind"))
    tok_path = args.spm or ckpt.get("tokenizer_path", tok_meta.get("path"))
    spm_bytes = tok_meta.get("spm_bytes")

    if _HAS_SPM and tok_kind == "spm":
        sp = spm.SentencePieceProcessor()
        try:
            if spm_bytes:
                sp.LoadFromSerializedProto(spm_bytes)
            elif tok_path and os.path.exists(tok_path):
                sp.Load(tok_path)
            else:
                print("[warn] SPM not found in ckpt (no bytes/path) — fallback to regex vocab.")
                sp = None
        except Exception as e:
            print(f"[warn] Failed to load SPM: {e} — fallback to regex vocab.")
            sp = None

    pad_id = vocab.get("<pad>", 0)
    eos_id = vocab.get("<eos>", None)

    def encode(text: str):
        if sp is not None:
            ids = sp.encode(text, out_type=int)
            if eos_id is not None:
                ids.append(eos_id)
            return ids
        # fallback для старых чекпойнтов: regex-токенизация по словарю
        import re
        toks = re.findall(r"[A-Za-z]+|[А-Яа-яЁё]+|<sep>|<eos>", text.lower())
        ids = [vocab[t] for t in toks if t in vocab]
        if eos_id is not None:
            ids.append(eos_id)
        return ids

    def decode(ids):
        if sp is not None:
            return sp.decode(ids)
        # склеим пьесы похоже на SPM: заменим ▁ на пробел и почистим многопробелье
        txt = "".join(inv_vocab.get(i, "") for i in ids)
        return " ".join(txt.replace("▁", " ").split())

    g = torch.Generator(device=device).manual_seed(42)

    while True:
        try:
            line = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break

        ids = encode(line)
        if not ids:
            print("Rasa1> (нет известных токенов во вводе)")
            continue

        # Паддинг <pad> слева (НЕ повтор первого токена!)
        ctx = ([pad_id] * max(0, C - len(ids)) + ids)[-C:]
        out = []
        start = time.time()

        for _ in range(args.max_new):
            x = torch.tensor([ctx], dtype=torch.long, device=device)
            with torch.no_grad():
                logits = model(x)[0]  # [V]

                # Анти-повторы до софтмакса
                full_hist = ctx + out
                logits = apply_rep_penalty(logits, full_hist, args.rep_penalty)
                logits = mask_no_repeat_ngram(logits, full_hist, args.no_repeat_ngram)

                # Температура и выборка
                logits = logits / max(args.temp, 1e-6)

                if args.top_k < V:
                    topk = torch.topk(logits, k=args.top_k)
                    probs = torch.softmax(topk.values, dim=-1)

                    if args.top_p < 1.0:
                        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                        cumsum = torch.cumsum(sorted_probs, dim=-1)
                        cutoff = torch.searchsorted(cumsum, torch.tensor(args.top_p, device=probs.device))
                        cutoff = int(cutoff.clamp(max=sorted_probs.numel() - 1).item())
                        sorted_probs = sorted_probs[:cutoff + 1]
                        sorted_idx = sorted_idx[:cutoff + 1]
                        cand = topk.indices[sorted_idx]
                        probs = sorted_probs
                    else:
                        cand = topk.indices

                    idx = cand[torch.multinomial(probs, num_samples=1, generator=g)].item()
                else:
                    probs = torch.softmax(logits, dim=-1)
                    idx = torch.multinomial(probs, num_samples=1, generator=g).item()

            out.append(idx)
            if eos_id is not None and idx == eos_id:
                break
            ctx = (ctx + [idx])[-C:]

        print("Rasa1>", decode(out))
        if out:
            tps = len(out) / max(1e-9, time.time() - start)
            print(f"\n{tps:.2f} tokens/sec")


if __name__ == "__main__":
    main()
