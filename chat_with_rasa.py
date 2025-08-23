# chat_with_rasa.py — интерактивный генератор поверх сохранённого чекпоинта rasa1
import argparse, time, torch
from tools.model import TinyAgg
from tools.utils import pick_device, load_bundle
from tools.data import tokenize   # <-- было from tools.tokenization import tokenize

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="путь к сохранённой модели (.pt)")
    ap.add_argument("--max_new", type=int, default=30)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--temp", type=float, default=1.0)
    args = ap.parse_args()

    device = pick_device()
    ckpt = load_bundle(args.ckpt, device)
    words = ckpt["words"]
    V = len(words)
    vocab = {w:i for i,w in enumerate(words)}
    inv_vocab = {i:w for w,i in vocab.items()}
    C = ckpt.get("ctx", 5)

    sd = ckpt["state_dict"]
    E, P, B = sd["E"], sd["P"], sd["B"]
    D = ckpt.get("embed_dim", E.size(1))     # <-- ВАЖНО: вытаскиваем D
    model = TinyAgg(E, P, B, C, D,           # <-- передаём D
                    train_head=False, train_embed=False).to(device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.eval()
    print(f"[loaded] {args.ckpt} | V={V}, ctx={C}, D={D} | missing={missing}, unexpected={unexpected}")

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
        ctx = (ids if len(ids)>=C else ([ids[0]]*(C-len(ids)) + ids))[-C:]
        out = []
        start_time = time.time()
        for _ in range(args.max_new):
            x = torch.tensor([ctx], dtype=torch.long, device=device)
            with torch.no_grad():
                logits = model(x)[0] / max(args.temp, 1e-6)
                topk = torch.topk(logits, k=min(args.top_k, V))
                probs = torch.softmax(topk.values, dim=-1)
                idx = topk.indices[torch.multinomial(probs, num_samples=1, generator=gen)].item()
            out.append(idx)
            ctx = (ctx + [idx])[-C:]
        elapsed = time.time() - start_time
        print("Rasa1>", decode(out))
        print(f"\n{(len(out)/elapsed) if elapsed>0 else 0.0:.2f} tokens/sec")

if __name__ == "__main__":
    main()
