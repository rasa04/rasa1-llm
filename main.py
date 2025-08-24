"""
main.py — CLI для обучения rasa1 c кэшированием и «взрослой» тренировкой.

КЛЮЧЕВЫЕ ИДЕИ
- Токенизация по умолчанию SentencePiece (SPM) → нет OOV, лучше loss.
- Две архитектуры:
  • TinyAgg: замороженные E (V×D) и голова P/B (D×V, V), обучается только A ∈ R^{C×D}.
  • TinyTX: мини-трансформер (1–2 блока SDPA+MLP) поверх E, с LM-головой P/B.
- Раздельные LR для «тела» (миксер/блоки), головы P/B и эмбеддингов E.
- Тёплый старт (warmup) + косинусный спад, label smoothing, grad-clip, AMP.

ТРЕБУЕТСЯ: Python ≥3.9, PyTorch ≥2.1, datasets, sentencepiece (для --tokenizer spm).

───────────────────────────────────────────────────────────────────────────────
ИСТОЧНИКИ ДАННЫХ
--mode ["lm","ruen"]          Источник: lm — Wikipedia RU/EN (next-token),
                              ruen — OPUS-100 (ru <sep> en <eos>).
--max_items INT               Сколько «примеров» вытянуть из стрима/кэша.
--vocab_size INT              Размер словаря SPM/regex; влияет на V.
--tokenizer ["spm","regex"]   Токенизатор: sentencepiece (по умолчанию) или
                              упрощённый regex (слова). Для SPM нужен пакет
                              `pip install sentencepiece`.
--spm_sample_items INT        Сколько строк брать для обучения SPM (по умолчанию 50k).
--cache_dir PATH              Директория дискового кэша.
--always_tokens "a,b,<sep>,<eos>"
                              Пользовательские спец-токены, которые обязательно
                              попадут в словарь (для SPM — user_defined_symbols).

МОДЕЛЬ
--arch ["tx","agg"]           Архитектура: "tx" (TinyTX, трансформер) или "agg"
                              (TinyAgg, только контекстный миксер A).
--ctx INT                     Контекст C (длина окна, по умолчанию 256).
--embed_dim INT               Размер эмбеддингов D.
# TinyTX гиперпараметры
--n_layers INT                Число трансформер-блоков (по умолчанию 2).
--n_heads INT                 Число голов внимания (по умолчанию 8).
--mlp_mult FLOAT              Во сколько раз шире MLP (по умолчанию 4.0).
--attn_drop FLOAT             Dropout в внимании.
--resid_drop FLOAT            Dropout на остаточных связях.
--mlp_drop FLOAT              Dropout внутри MLP.
# Разморозка крупных матриц (дорого по VRAM/времени)
--train_head                  Обучать голову P/B (D×V и V).
--train_embed                 Обучать эмбеддинги E (V×D).

ОБУЧЕНИЕ
--steps INT                   Количество шагов оптимизации.
--batch INT                   Размер мини-батча.
--grad_accum INT              Градиентная аккумуляция (эффективный батч = batch×grad_accum).
--seed INT                    Сид.

ОПТИМИЗАТОР / РЕГУЛЯРИЗАЦИЯ / ЛОСС
--lr_body FLOAT               Базовая LR для «тела» (миксер/блоки).
--lr_head FLOAT               Базовая LR для головы P/B (обычно на порядок меньше).
--lr_embed FLOAT              Базовая LR для эмбеддингов E.
--weight_decay FLOAT          AdamW weight decay.
--label_smoothing FLOAT       Label smoothing в CrossEntropy (стабилизация).
--clip_grad_norm FLOAT        L2-клиппинг градиента (0 — выкл).

РАСПИСАНИЕ LR
--warmup_steps INT            Шаги линейного разогрева (если 0, задайте явно).
--min_lr_ratio FLOAT          Нижняя граница косинусного спада (доля от base LR).

AMP
--amp_dtype ["bf16","fp16","off"]
                              Тип autocast (bf16/fp16/выкл). На RTX 30xx/40xx
                              обычно лучше bf16.

ЛОГИ/СЕЙВ
--log_every INT               Частота логирования шагов/скорости/loss.
--save_to PATH                Путь финального чекпоинта.
--resume PATH                 Продолжить обучение с чекпоинта.

ПАМЯТЬ (грубо, FP32):
- E и P (если заморожены) занимают ~4·V·D байт каждая на девайсе.
- Если включить --train_head/--train_embed: учитывайте память под Adam (≈4× параметры:
  веса+градиенты+m+v).

ПРАКТИКА (RTX 3060 12GB):
- Начните с TinyTX + замороженные E/P и LR для «тела» ~3e-3.
- Чтобы получить заметный смысл — включите --train_head (и при необходимости --train_embed),
  но уменьшите V/D (например, V≈12–16k, D≈512), увеличьте steps и/или grad_accum.
───────────────────────────────────────────────────────────────────────────────
Пример для ~12M trainable:
python main.py --mode lm --tokenizer spm --vocab_size 16000 --max_items 100000 ^
  --arch tx --ctx 256 --embed_dim 512 --n_layers 2 --n_heads 8 --mlp_mult 4 ^
  --train_head --train_embed ^
  --batch 256 --grad_accum 2 --steps 30000 ^
  --lr_body 3e-3 --lr_head 3e-4 --lr_embed 1e-3 ^
  --warmup_steps 3000 --min_lr_ratio 0.05 ^
  --label_smoothing 0.05 --clip_grad_norm 1.0 ^
  --amp_dtype bf16 --log_every 200 --save_to artifacts/rasa1_12M_tx.pt
"""
import argparse
import time
from tools.train import TrainConfig, train_and_save

def parse_args():
    ap = argparse.ArgumentParser()

    # данные
    ap.add_argument("--mode", choices=["lm","ruen"], default="lm")
    ap.add_argument("--max_items", type=int, default=10000)
    ap.add_argument("--vocab_size", type=int, default=16000)
    ap.add_argument("--tokenizer", choices=["spm","regex"], default="spm")
    ap.add_argument("--spm_sample_items", type=int, default=50000)
    ap.add_argument("--cache_dir", type=str, default="cache")
    ap.add_argument("--always_tokens", type=str, default="")

    # модель
    ap.add_argument("--arch", choices=["tx","agg"], default="tx")
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--embed_dim", type=int, default=512)
    # TinyTX гиперпараметры
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--mlp_mult", type=float, default=4.0)
    ap.add_argument("--attn_drop", type=float, default=0.0)
    ap.add_argument("--resid_drop", type=float, default=0.0)
    ap.add_argument("--mlp_drop", type=float, default=0.0)
    # разморозка
    ap.add_argument("--train_head", action="store_true")
    ap.add_argument("--train_embed", action="store_true")

    # обучение
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)

    # оптимизатор / лосс / регуляризация
    ap.add_argument("--lr_body", type=float, default=3e-3)
    ap.add_argument("--lr_head", type=float, default=3e-4)
    ap.add_argument("--lr_embed", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--label_smoothing", type=float, default=0.05)
    ap.add_argument("--clip_grad_norm", type=float, default=1.0)

    # расписание
    ap.add_argument("--warmup_steps", type=int, default=2000)
    ap.add_argument("--min_lr_ratio", type=float, default=0.05)

    # AMP
    ap.add_argument("--amp_dtype", choices=["bf16","fp16","off"], default="bf16")

    # логи / сейвы
    ap.add_argument("--log_every", type=int, default=1000)
    ap.add_argument("--save_to", type=str, default="artifacts/rasa.pt")
    ap.add_argument("--resume", type=str, default="")

    return ap.parse_args()

if __name__ == "__main__":
    start_time = time.time()
    a = parse_args()

    cfg = TrainConfig(
        # данные
        mode=a.mode,
        max_items=a.max_items,
        vocab_size=a.vocab_size,
        cache_dir=a.cache_dir,
        tokenizer=a.tokenizer,
        spm_sample_items=a.spm_sample_items,
        always_tokens=[s.strip() for s in a.always_tokens.split(",") if s.strip()] or None,

        # модель
        arch=a.arch,
        ctx=a.ctx,
        embed_dim=a.embed_dim,
        n_layers=a.n_layers,
        n_heads=a.n_heads,
        mlp_mult=a.mlp_mult,
        attn_drop=a.attn_drop,
        resid_drop=a.resid_drop,
        mlp_drop=a.mlp_drop,
        train_head=bool(a.train_head),
        train_embed=bool(a.train_embed),

        # обучение
        steps=a.steps,
        batch=a.batch,
        grad_accum=a.grad_accum,
        seed=a.seed,

        # оптимизатор / лосс / регуляризация
        lr_body=a.lr_body,
        lr_head=a.lr_head,
        lr_embed=a.lr_embed,
        weight_decay=a.weight_decay,
        label_smoothing=a.label_smoothing,
        clip_grad_norm=a.clip_grad_norm,

        # расписание
        warmup_steps=a.warmup_steps,
        min_lr_ratio=a.min_lr_ratio,

        # AMP
        amp_dtype=a.amp_dtype,

        # логи / сейвы
        log_every=a.log_every,
        save_to=a.save_to,
        resume=(a.resume or None),
    )

    train_and_save(cfg)
    elapsed = time.time() - start_time
    print(f"Training finished in {elapsed:.2f} seconds")
