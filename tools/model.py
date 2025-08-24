# tools/model.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------
# СТАРЫЙ МОДУЛЬ — TinyAgg (оставляем для обратной совместимости)
# --------------------------------------------------------------------
class TinyAgg(nn.Module):
    """
    Линейный контекстный миксер A \in R^{C×D} + голова P/B.
    """
    def __init__(self, E: torch.Tensor, P: torch.Tensor, B: torch.Tensor,
                 C: int, D: int, train_head: bool = False, train_embed: bool = False):
        super().__init__()
        # E/P/B: как параметры или как буферы (заморозка)
        if train_embed:
            self.E = nn.Parameter(E.clone().detach())
        else:
            self.register_buffer("E", E.clone().detach(), persistent=True)

        if train_head:
            self.P = nn.Parameter(P.clone().detach())
            self.B = nn.Parameter(B.clone().detach())
        else:
            self.register_buffer("P", P.clone().detach(), persistent=True)
            self.register_buffer("B", B.clone().detach(), persistent=True)

        self.C = int(C)
        self.D = int(D)
        self.A = nn.Parameter(torch.zeros(self.C, self.D))

    def forward(self, ctx_idx: torch.Tensor) -> torch.Tensor:
        # ctx_idx: [B, C] long
        emb = self.E[ctx_idx]               # [B, C, D]
        h = (emb * self.A).sum(dim=1)       # [B, D]
        logits = h @ self.P + self.B        # [B, V]
        return logits

# --------------------------------------------------------------------
# НОВЫЙ МОДУЛЬ — TinyTX: 1-2 трансформер-блока поверх эмбеддингов
# --------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        # x: [..., D]
        norm_x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm_x * self.weight

class MLP(nn.Module):
    def __init__(self, dim: int, mult: float = 4.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(dim * mult)
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, dim, bias=True)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class SelfAttn(nn.Module):
    def __init__(self, dim: int, n_heads: int, attn_drop: float = 0.0, resid_drop: float = 0.0):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.resid_drop = nn.Dropout(resid_drop)

    def forward(self, x):
        # x: [B, T, D]
        B, T, D = x.shape
        qkv = self.qkv(x)                                # [B,T,3D]
        q, k, v = qkv.chunk(3, dim=-1)
        # [B, T, H, Dh] -> [B, H, T, Dh]
        def split_heads(t):
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k, v = map(split_heads, (q, k, v))
        # PyTorch 2.x SDPA, causal
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0, is_causal=True)
        # [B, H, T, Dh] -> [B, T, D]
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        y = self.resid_drop(self.proj(y))
        return y

class Block(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_mult: float, attn_drop: float, resid_drop: float, mlp_drop: float):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn  = SelfAttn(dim, n_heads, attn_drop, resid_drop)
        self.norm2 = RMSNorm(dim)
        self.mlp   = MLP(dim, mlp_mult, mlp_drop)
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class TinyTX(nn.Module):
    """
    Мини-трансформер поверх эмбеддингов E (V×D), с LM-головой P/B.
    Пренорм, causal SDPA, GELU-MLP. Позиционка — синусоидальная (без параметров).
    """
    def __init__(self, E: torch.Tensor, P: torch.Tensor, B: torch.Tensor,
                 ctx: int, dim: int,
                 n_layers: int = 2, n_heads: int = 8,
                 mlp_mult: float = 4.0,
                 attn_drop: float = 0.0, resid_drop: float = 0.0, mlp_drop: float = 0.0,
                 train_head: bool = False, train_embed: bool = False):
        super().__init__()
        V = E.size(0); D = E.size(1)
        assert D == dim, "E.shape[1] must equal model dim"
        self.ctx = int(ctx)
        self.dim = int(dim)

        # E/P/B: параметрами или буферами
        if train_embed:
            self.E = nn.Parameter(E.clone().detach())
        else:
            self.register_buffer("E", E.clone().detach(), persistent=True)

        if train_head:
            self.P = nn.Parameter(P.clone().detach())
            self.B = nn.Parameter(B.clone().detach())
        else:
            self.register_buffer("P", P.clone().detach(), persistent=True)
            self.register_buffer("B", B.clone().detach(), persistent=True)

        # трансформер-стек
        self.blocks = nn.ModuleList([
            Block(dim, n_heads, mlp_mult, attn_drop, resid_drop, mlp_drop)
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(dim)

        # синусоидальные PE (без trainable параметров)
        pe = self._build_sinusoids(self.ctx, self.dim)   # [T,D]
        self.register_buffer("pe", pe, persistent=True)

    @staticmethod
    def _build_sinusoids(T, D):
        pe = torch.zeros(T, D)
        pos = torch.arange(0, T, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, D, 2, dtype=torch.float32) * (-math.log(10000.0) / D))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe  # [T,D]

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # idx: [B, T] long
        B, T = idx.shape
        x = self.E[idx] + self.pe[:T]      # [B,T,D]
        for blk in self.blocks:
            x = blk(x)
        x = self.norm_f(x)
        h = x[:, -1, :]                    # [B,D] — берём последнюю позицию
        logits = h @ self.P + self.B       # [B,V]
        return logits
