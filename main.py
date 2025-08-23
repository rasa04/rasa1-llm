"""
main.py — CLI для обучения Tiny (rasa1) с кэшированием примеров и «взрослой» тренировкой.

Архитектура модели (TinyAgg):
- Замороженные E (V×D) и голова P/B (D×V, V) по умолчанию.
- Всегда обучаемый блок — контекстный миксер A ∈ R^{C×D} (trainable = C*D).
- Можно «разморозить» голову и/или эмбеддинги флагами, а также задать отдельные LR для групп.

ИСТОЧНИКИ ДАННЫХ
--mode ["lm","ruen"]  (по умолчанию: lm)
    lm   — Wikipedia RU/EN, обычная языковая модель (next-token).
    ruen — OPUS-100 ru<sep>en, пары переводов (после <sep> чаще идёт EN).

--max_items INT       (по умолчанию: 10000)
    Сколько текстовых примеров вытянуть из стрима/кэша перед тренировкой.
--vocab_size INT      (по умолчанию: 10000)
    Размер словаря. Влияет на V; память E и P растёт примерно как V×D.
--cache_dir PATH      (по умолчанию: "cache")
    Директория дискового кэша токенизированных примеров.
--always_tokens "a,b,<sep>,<eos>"
    Токены, которые гарантированно попадут в словарь.

МОДЕЛЬ
--ctx INT             (по умолчанию: 256)
    Контекст C. База trainable-параметров = C*D.
--embed_dim INT       (по умолчанию: 640)
    Размер эмбеддингов D. Увеличивает ёмкость и стоимость слоёв на D.

РАЗМОРОЗКА КРУПНЫХ МАТРИЦ (дорого по VRAM/времени)
--train_head          (флаг; по умолчанию: False)
    Обучать выходную голову P/B (D×V и V). Рекомендуется уменьшить V/D.
--train_embed         (флаг; по умолчанию: False)
    Обучать эмбеддинги E (V×D). Ещё одна тяжёлая матрица.

ОБУЧЕНИЕ
--steps INT           (по умолчанию: 10000)
    Количество шагов оптимизации.
--batch INT           (по умолчанию: 256)
    Размер мини-батча.
--grad_accum INT      (по умолчанию: 1)
    Градиентная аккумуляция (эффективный батч = batch×grad_accum).
--seed INT            (по умолчанию: 42)

ОПТИМИЗАТОР / ЛОСС / РЕГУЛЯРИЗАЦИЯ
--lr_body FLOAT       (по умолчанию: 3e-3)   LR для миксера (A: C×D).
--lr_head FLOAT       (по умолчанию: 3e-4)   LR для головы (P/B: D×V, V).
--lr_embed FLOAT      (по умолчанию: 1e-3)   LR для эмбеддингов (E: V×D).
--beta1 FLOAT         (по умолчанию: 0.9)    AdamW β1.
--beta2 FLOAT         (по умолчанию: 0.99)   AdamW β2.
--weight_decay FLOAT  (по умолчанию: 0.01)   AdamW weight decay.
--label_smoothing F   (по умолчанию: 0.1)    Label smoothing в CrossEntropy.
--clip_grad_norm F    (по умолчанию: 1.0)    Градиентный клиппинг L2. 0 — выкл.

РАСПИСАНИЕ LR
--warmup_steps INT    (по умолчанию: 0 → 10% от steps)
    Кол-во шагов линейного разогрева.
--min_lr_ratio FLOAT  (по умолчанию: 0.1)
    Минимальный коэффициент косинусного спада относительно base LR.

AMP / COMPILE / EMA
--no_amp              (флаг) Отключить AMP (по умолчанию AMP включён при CUDA).
--compile             (флаг) torch.compile (если доступно) — ускорение вперёд.
--ema_decay FLOAT     (по умолчанию: 0.0)  EMA по trainable-параметрам (например, 0.999).

ВАЛИДАЦИЯ / СЕЙВЫ / ЛОГИ
--eval_every INT      (по умолчанию: 0)   Каждые N шагов считать val loss (0 — выкл).
--val_tokens INT      (по умолчанию: 1000000) Сколько токенов отдать под валидацию (верхняя граница).
--save_every INT      (по умолчанию: 0)   Промежуточные чекпоинты каждые N шагов (0 — выкл).
--save_to PATH        (по умолчанию: artifacts/rasa.pt) Финальный чекпоинт.
--resume PATH         Продолжить с чекпоинта.
--log_every INT       (по умолчанию: 1000) Логировать шаги/скорость/лосс.

ПАМЯТЬ (грубо, FP32):
- E и P (заморожены по умолчанию) занимают ~4·V·D байт каждая.
- Если включить --train_head/--train_embed: на оптимизатор нужно ~×4 от размера обучаемой матрицы
  (веса + градиенты + моменты Adam).

ПРАКТИКА НА RTX 3060 12GB:
- Начни с обучаемого миксера (C×D) и замороженных E/P: дёшево и стабильно.
- Чтобы получить «видимый смысл» — включай --train_head (и при необходимости --train_embed),
  но уменьши V/D (например, V=8–16k, D=256–512), увеличь steps и используй grad_accum.
"""
import argparse
import time
from tools.train import TrainConfig, train_and_save

def parse_args():
    ap = argparse.ArgumentParser()
    # данные
    ap.add_argument("--mode", choices=["lm","ruen"], default="lm")
    ap.add_argument("--max_items", type=int, default=10000)
    ap.add_argument("--vocab_size", type=int, default=10000)
    ap.add_argument("--cache_dir", type=str, default="cache")
    ap.add_argument("--always_tokens", type=str, default="")

    # модель
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--embed_dim", type=int, default=640)
    ap.add_argument("--train_head", action="store_true")
    ap.add_argument("--train_embed", action="store_true")

    # обучение
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)

    # оптимизатор / лосс / регуляризация
    ap.add_argument("--lr_body", type=float, default=3e-3)
    ap.add_argument("--lr_head", type=float, default=3e-4)
    ap.add_argument("--lr_embed", type=float, default=1e-3)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.99)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--clip_grad_norm", type=float, default=1.0)

    # расписание
    ap.add_argument("--warmup_steps", type=int, default=0)
    ap.add_argument("--min_lr_ratio", type=float, default=0.1)

    # amp / compile / ema
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--ema_decay", type=float, default=0.0)

    # валидация / сейвы / логи / ввод-вывод
    ap.add_argument("--eval_every", type=int, default=0)
    ap.add_argument("--val_tokens", type=int, default=1_000_000)
    ap.add_argument("--save_every", type=int, default=0)
    ap.add_argument("--save_to", type=str, default="artifacts/rasa.pt")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--log_every", type=int, default=1000)

    return ap.parse_args()

if __name__ == "__main__":
    start_time = time.time()
    a = parse_args()

    cfg = TrainConfig(
        # данные
        mode=a.mode, max_items=a.max_items, vocab_size=a.vocab_size,
        cache_dir=a.cache_dir,
        always_tokens=[s.strip() for s in a.always_tokens.split(",") if s.strip()] or None,

        # модель
        ctx=a.ctx, embed_dim=a.embed_dim,
        train_head=bool(a.train_head), train_embed=bool(a.train_embed),

        # обучение
        steps=a.steps, batch=a.batch, grad_accum=a.grad_accum, seed=a.seed,

        # оптимизатор / лосс / регуляризация
        lr_body=a.lr_body, lr_head=a.lr_head, lr_embed=a.lr_embed,
        beta1=a.beta1, beta2=a.beta2, weight_decay=a.weight_decay,
        label_smoothing=a.label_smoothing, clip_grad_norm=a.clip_grad_norm,

        # расписание
        warmup_steps=a.warmup_steps, min_lr_ratio=a.min_lr_ratio,

        # amp / compile / ema
        amp=(not a.no_amp), compile=bool(a.compile), ema_decay=a.ema_decay,

        # валидация / сейвы / логи / ввод-вывод
        eval_every=a.eval_every, val_tokens=a.val_tokens,
        save_every=a.save_every, save_to=a.save_to, resume=(a.resume or None),
        log_every=a.log_every,
    )
    train_and_save(cfg)
    elapsed = time.time() - start_time
    print(f"Training finished in {elapsed:.2f} seconds")
