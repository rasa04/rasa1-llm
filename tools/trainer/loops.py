# tools/train/loops.py
import torch

def evaluate_avg_loss(
    model: torch.nn.Module,
    batcher,
    num_batches: int,
    loss_fn: torch.nn.Module,
) -> float:
    if batcher is None or num_batches <= 0:
        return float("inf")
    total = 0.0
    count = 0
    for _ in range(num_batches):
        xb, yb = batcher.sample_batch()
        logits = model(xb)
        loss = loss_fn(logits, yb)
        total += float(loss.detach().item())
        count += 1
    return total / max(1, count)
