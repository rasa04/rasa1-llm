"""
chat_with_rasa.py

Интерактивный генератор текста на основе сохранённого чекпоинта TinyGPT (rasa1).
Позволяет вести диалог с языковой моделью через командную строку.

Аргументы командной строки:
---------------------------
--ckpt <путь>      (обязательный)
    Путь к файлу с сохранённой моделью (чекпоинт .pt), содержащему веса, словарь и параметры модели.
    Пример: --ckpt ./checkpoints/rasa1_epoch10.pt

--max_new <int>    (по умолчанию: 30)
    Максимальное количество новых токенов, которые модель сгенерирует в ответ на ваш ввод.
    Пример: --max_new 50

--top_k <int>      (по умолчанию: 20)
    Сколько наиболее вероятных токенов рассматривать при генерации каждого следующего токена (top-k sampling).
    Пример: --top_k 10

--temp <float>     (по умолчанию: 1.0)
    Температура генерации. Чем выше значение, тем более случайным будет выбор следующего токена.
    Пример: --temp 0.7

Примеры запуска:
----------------
1. Минимальный пример (обязателен только --ckpt):
    python chat_with_rasa.py --ckpt ./checkpoints/rasa1.pt

2. С указанием максимальной длины и температуры:
    python chat_with_rasa.py --ckpt ./checkpoints/rasa1.pt --max_new 50 --temp 0.8

3. С уменьшенным top_k для более "консервативных" ответов:
    python chat_with_rasa.py --ckpt ./checkpoints/rasa1.pt --top_k 5

После запуска скрипта вы можете вводить текстовые сообщения, на которые модель будет отвечать.
Для выхода используйте Ctrl+C или Ctrl+D.

"""

# chat_with_rasa.py — интерактивный генератор поверх сохранённого чекпоинта rasa1
import argparse, time, torch
from tools.model import TinyGPT10
from tools.utils import pick_device, load_bundle
from tools.tokenization import tokenize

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

    sd = ckpt["state_dict"]  # в нём же buffers E/P/B и параметры a/b
    E, P, B = sd["E"], sd["P"], sd["B"]
    model = TinyGPT10(E, P, B, C).to(device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.eval()
    print(f"[loaded] {args.ckpt} | V={V}, ctx={C} | missing={missing}, unexpected={unexpected}")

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
        if elapsed > 0 and out:
            tps = len(out) / elapsed
            print(f"\n{tps:.2f} tokens/sec")
        else:
            print("\n0.00 tokens/sec")

if __name__ == "__main__":
    main()
