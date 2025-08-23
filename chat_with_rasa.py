# chat_with_rasa.py — улучшенный декодер
import argparse, time, torch, math
from tools.model import TinyAgg
from tools.utils import pick_device, load_bundle
from tools.tokenization import tokenize

def apply_repetition_penalty(logits: torch.Tensor,
                             history_ids: torch.Tensor,
                             penalty: float) -> torch.Tensor:
    # logits: [V], history_ids: [t] (int64), оба на одном девайсе
    if penalty <= 1.0 or history_ids is None or history_ids.numel() == 0:
        return logits
    uniq = torch.unique(history_ids)
    # уменьшить логиты уже встречавшихся токенов:
    logits.index_put_((uniq,), logits.index_select(0, uniq) / penalty)
    return logits

def apply_presence_frequency(logits, counts, presence=0.0, frequency=0.0):
    if presence <= 0.0 and frequency <= 0.0:
        return logits
    # counts: dict[token_id] -> int
    if not counts:
        return logits
    ids = torch.tensor(list(counts.keys()), dtype=torch.long, device=logits.device)
    cts = torch.tensor([counts[i] for i in ids.tolist()], dtype=torch.float32, device=logits.device)
    delta = presence * (cts > 0).float() + frequency * cts
    logits.index_add_(0, ids, -delta)
    return logits

def block_no_repeat_ngram(candidates, generated, n):
    """Возвращает bool mask размера [V] с True для ЗАПРЕЩЕННЫХ токенов."""
    if n <= 1 or len(generated) < n - 1:
        return torch.zeros_like(candidates, dtype=torch.bool)
    # строим набор запрещённых продолжений для последнего окна длины n-1
    tail = tuple(generated[-(n-1):])
    banned = set()
    for i in range(len(generated) - (n-1)):
        if tuple(generated[i:i+n-1]) == tail:
            banned.add(generated[i+n-1])
    if not banned:
        return torch.zeros_like(candidates, dtype=torch.bool)
    mask = torch.zeros_like(candidates, dtype=torch.bool)
    idx = torch.tensor(list(banned), dtype=torch.long, device=candidates.device)
    mask.index_fill_(0, idx, True)
    return mask

def top_k_top_p_filtering(logits, top_k=0, top_p=1.0):
    # top-k
    if top_k > 0:
        th = torch.topk(logits, k=min(top_k, logits.numel())).values[-1]
        logits = torch.where(logits < th, torch.tensor(float('-inf'), device=logits.device), logits)
    # top-p (nucleus)
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumsum = torch.cumsum(probs, dim=-1)
        keep = cumsum <= top_p
        # всегда оставляем хотя бы 1 токен
        keep[..., 0] = True
        remove = ~keep
        sorted_logits = torch.where(remove, torch.tensor(float('-inf'), device=logits.device), sorted_logits)
        logits = torch.empty_like(logits)
        logits.scatter_(0, sorted_idx, sorted_logits)
    return logits

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--max_new", type=int, default=60)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    ap.add_argument("--rep_window", type=int, default=256)
    ap.add_argument("--no_repeat_ngram", type=int, default=3)
    ap.add_argument("--presence_penalty", type=float, default=0.0)
    ap.add_argument("--frequency_penalty", type=float, default=0.0)
    args = ap.parse_args()

    device = pick_device()
    ckpt = load_bundle(args.ckpt, device)
    words = ckpt["words"]; V = len(words)
    vocab = {w:i for i,w in enumerate(words)}; inv_vocab = {i:w for w,i in vocab.items()}
    C = ckpt.get("ctx", 5); D = ckpt.get("embed_dim", None)

    sd = ckpt["state_dict"]; E, P, B = sd["E"], sd["P"], sd["B"]
    model = TinyAgg(E, P, B, C, E.size(1)).to(device)
    model.load_state_dict(sd, strict=False); model.eval()
    print(f"[loaded] {args.ckpt} | V={V}, ctx={C}, D={E.size(1)} | missing=[], unexpected=[]")

    gen = torch.Generator(device=device).manual_seed(42)

    def encode(toks): return [vocab[t] for t in toks if t in vocab]
    def decode(ids):   return " ".join(inv_vocab[i] for i in ids)

    while True:
        try:
            line = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye"); break

        toks = tokenize(line)
        ids = encode(toks)
        if not ids:
            print("Rasa1> (нет известных токенов во вводе)"); continue

        # заполняем контекст слева
        ctx_ids = (ids if len(ids) >= C else ([ids[0]]*(C-len(ids)) + ids))[-C:]
        out = []
        # счётчики для penalties
        counts = {}
        start_time = time.time()

        for _ in range(args.max_new):
            x = torch.tensor([ctx_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                logits = model(x)[0]  # [V]

            # penalties
            window_ids = (ctx_ids + out)[-(args.rep_window):]
            window_t = torch.tensor(window_ids, dtype=torch.long, device=device)
            logits = apply_repetition_penalty(logits, window_t, args.repetition_penalty)

            # presence/frequency
            if args.presence_penalty > 0.0 or args.frequency_penalty > 0.0:
                counts.clear()
                for t in window_ids:
                    counts[t] = counts.get(t, 0) + 1
                logits = apply_presence_frequency(logits, counts, args.presence_penalty, args.frequency_penalty)

            # no-repeat-ngram
            if args.no_repeat_ngram > 1:
                ban = block_no_repeat_ngram(logits, window_ids, args.no_repeat_ngram)
                logits = logits.masked_fill(ban, float('-inf'))

            # temp + top-k/p
            logits = logits / max(args.temp, 1e-6)
            logits = top_k_top_p_filtering(logits, top_k=args.top_k, top_p=args.top_p)

            probs = torch.softmax(logits, dim=-1)
            idx = torch.multinomial(probs, num_samples=1, generator=gen).item()

            out.append(idx)
            ctx_ids = (ctx_ids + [idx])[-C:]

        elapsed = time.time() - start_time
        print("Rasa1>", decode(out))
        if elapsed > 0 and out:
            print(f"\n{len(out)/elapsed:.2f} tokens/sec")
        else:
            print("\n0.00 tokens/sec")

if __name__ == "__main__":
    main()
