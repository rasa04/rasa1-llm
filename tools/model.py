import torch

class TinyGPT10(torch.nn.Module):
    """
    Ровно 2*C обучаемых параметров (a и b длины C). При ctx=5 → 10 параметров.
    Остальное (E, P, B) — заморожено.
    """
    def __init__(self, E: torch.Tensor, P: torch.Tensor, B: torch.Tensor, C: int):
        super().__init__()
        self.register_buffer("E", E)  # [V, 2]
        self.register_buffer("P", P)  # [2, V]
        self.register_buffer("B", B)  # [V]
        self.C = C
        self.a = torch.nn.Parameter(torch.zeros(C))  # [C]
        self.b = torch.nn.Parameter(torch.zeros(C))  # [C]

    def forward(self, ctx_idx: torch.Tensor) -> torch.Tensor:
        emb_ctx = self.E[ctx_idx]               # [B, C, 2]
        h0 = (emb_ctx[:, :, 0] * self.a).sum(dim=1)
        h1 = (emb_ctx[:, :, 1] * self.b).sum(dim=1)
        h  = torch.stack([h0, h1], dim=1)       # [B, 2]
        logits = h @ self.P + self.B            # [B, V]
        return logits
