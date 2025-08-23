"""
main.py

CLI для обучения Tiny (rasa1) с кэшированием входных примеров.

Ключи:
--mode ["lm","ruen"] (по умолчанию lm)
--max_items int      (по умолчанию 4000)
--vocab_size int     (по умолчанию 8000)
--steps int          (по умолчанию 10000)
--batch int          (по умолчанию 256)
--ctx int            (по умолчанию 128)
--embed_dim int      (по умолчанию 128)
--seed int           (по умолчанию 42)
--resume str         (чекпоинт для резюма)
--save_to str        (по умолчанию artifacts/rasa.pt)
--train_head         (флаг)
--train_embed        (флаг)
--always_tokens str  (через запятую: "hello,hi,привет")
--log_every int      (по умолчанию 1000)
--cache_dir str      (по умолчанию "cache")
"""
import argparse
from tools.train import TrainConfig, train_and_save

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["lm","ruen"], default="lm")
    ap.add_argument("--max_items", type=int, default=4000)
    ap.add_argument("--vocab_size", type=int, default=8000)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--embed_dim", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--save_to", type=str, default="artifacts/rasa.pt")
    ap.add_argument("--train_head", action="store_true")
    ap.add_argument("--train_embed", action="store_true")
    ap.add_argument("--always_tokens", type=str, default="")
    ap.add_argument("--log_every", type=int, default=1000)
    ap.add_argument("--cache_dir", type=str, default="cache")
    return ap.parse_args()

if __name__ == "__main__":
    a = parse_args()
    cfg = TrainConfig(
        mode=a.mode, max_items=a.max_items, vocab_size=a.vocab_size,
        steps=a.steps, batch=a.batch, ctx=a.ctx, embed_dim=a.embed_dim,
        seed=a.seed, resume=(a.resume or None), save_to=a.save_to,
        train_head=bool(a.train_head), train_embed=bool(a.train_embed),
        always_tokens=[s.strip() for s in a.always_tokens.split(",") if s.strip()] or None,
        log_every=a.log_every, cache_dir=a.cache_dir
    )
    train_and_save(cfg)
