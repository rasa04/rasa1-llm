# rasa1/model.py
import torch

class TinyAgg(torch.nn.Module):
    """
    Агрегатор: trainable A ∈ R^{C×D}, замороженные или обучаемые E∈R^{V×D}, P∈R^{D×V}, B∈R^{V}.
    Параметры:
      - trainable = C*D (+ опционально D*V + V при train_head, + V*D при train_embed)
    """
    def __init__(self, E, P, B, C: int, D: int, train_head: bool = False, train_embed: bool = False):
        super().__init__()
        self.C, self.D = C, D
        # Эмбеддинги
        if train_embed: self.E = torch.nn.Parameter(E.clone())     # [V,D]
        else:            self.register_buffer("E", E)
        # Проекция в логицы
        if train_head:
            self.P = torch.nn.Parameter(P.clone())                 # [D,V]
            self.B = torch.nn.Parameter(B.clone())                 # [V]
        else:
            self.register_buffer("P", P)
            self.register_buffer("B", B)
        # Контекстный миксер
        self.A = torch.nn.Parameter(torch.zeros(C, D))             # [C,D]

    def forward(self, ctx_idx: torch.Tensor) -> torch.Tensor:
        # ctx_idx: [B,C]
        emb_ctx = self.E[ctx_idx]                                  # [B,C,D]
        z = (emb_ctx * self.A.unsqueeze(0)).sum(dim=1)             # [B,D]  сумма по времени
        logits = z @ self.P + self.B                               # [B,V]
        return logits
