import argparse
from tools.train import TrainConfig, train_and_save

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["lm", "ruen"], default="lm",
                    help="lm: Wikipedia RU/EN; ruen: OPUS-100 RU<sep>EN")
    ap.add_argument("--max_items", type=int, default=4000)
    ap.add_argument("--vocab_size", type=int, default=8000)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--save_to", type=str, default="artifacts/tiny10.pt")
    return ap.parse_args()

if __name__ == "__main__":
    a = parse_args()
    cfg = TrainConfig(mode=a.mode, max_items=a.max_items, vocab_size=a.vocab_size,
                      steps=a.steps, batch=a.batch, ctx=a.ctx, seed=a.seed,
                      resume=(a.resume or None), save_to=a.save_to)
    train_and_save(cfg)
