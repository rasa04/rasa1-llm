# tools/train/schedule.py
import math

class WarmupCosine:
    """
    Scale(step) \in [min_lr_ratio .. 1], линейный warmup, затем косинус к min_lr_ratio.
    """
    def __init__(self, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.1):
        self.total = max(1, int(total_steps))
        self.warmup = max(1, int(warmup_steps))
        self.min_ratio = float(min_lr_ratio)

    def scale(self, step: int) -> float:
        s = max(1, int(step))
        if s <= self.warmup:
            return s / self.warmup
        t = (s - self.warmup) / max(1, self.total - self.warmup)
        cos = 0.5 * (1.0 + math.cos(math.pi * t))
        return self.min_ratio + (1.0 - self.min_ratio) * cos
