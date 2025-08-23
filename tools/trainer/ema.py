# tools/train/ema.py
import copy
import torch

class EMA:
    """
    Экспоненциальное скользящее среднее по trainable параметрам.
    update():  shadow = decay * shadow + (1-decay) * param
    swap_to_eval()/swap_back(): временно подменяют веса модели EMA-значениями.
    """
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        assert 0.0 < decay < 1.0
        self.decay = decay
        self.shadow = {}
        self.backup = None

        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.detach().clone()

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        for name, p in model.named_parameters():
            if not p.requires_grad: 
                continue
            assert name in self.shadow
            self.shadow[name].mul_(self.decay).add_(p.detach(), alpha=(1.0 - self.decay))

    @torch.no_grad()
    def swap_to_eval(self, model: torch.nn.Module):
        self.backup = {}
        for name, p in model.named_parameters():
            if not p.requires_grad: 
                continue
            self.backup[name] = p.detach().clone()
            p.data.copy_(self.shadow[name].data)

    @torch.no_grad()
    def swap_back(self, model: torch.nn.Module):
        if self.backup is None:
            return
        for name, p in model.named_parameters():
            if not p.requires_grad: 
                continue
            p.data.copy_(self.backup[name].data)
        self.backup = None
