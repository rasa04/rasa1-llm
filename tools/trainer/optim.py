# tools/train/optim.py
import torch
from typing import Dict, Tuple, List

def _is_name(param_name: str, wanted: str) -> bool:
    # поддержка как "E" так и "module.E" и т.п.
    return (param_name == wanted) or param_name.endswith("." + wanted)

def build_optimizer_and_groups(
    model: torch.nn.Module,
    *,
    lr_body: float,
    lr_head: float,
    lr_embed: float,
    betas=(0.9, 0.99),
    weight_decay: float = 0.01,
) -> Tuple[torch.optim.Optimizer, Dict[str, float]]:
    head_names = {"P", "B"}
    embed_names = {"E"}

    body_params: List[torch.nn.Parameter] = []
    head_params: List[torch.nn.Parameter] = []
    embed_params: List[torch.nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        short = name.split(".")[-1]
        if short in head_names or any(_is_name(name, n) for n in head_names):
            head_params.append(p)
        elif short in embed_names or any(_is_name(name, n) for n in embed_names):
            embed_params.append(p)
        else:
            body_params.append(p)

    param_groups = []
    base_lrs = {"body": 0.0, "head": 0.0, "embed": 0.0}

    if body_params:
        param_groups.append({"params": body_params, "lr": lr_body, "weight_decay": weight_decay})
        base_lrs["body"] = lr_body
    if head_params:
        param_groups.append({"params": head_params, "lr": lr_head, "weight_decay": weight_decay})
        base_lrs["head"] = lr_head
    if embed_params:
        param_groups.append({"params": embed_params, "lr": lr_embed, "weight_decay": weight_decay})
        base_lrs["embed"] = lr_embed

    opt = torch.optim.AdamW(param_groups, betas=betas)
    # запоминаем base_lr внутри групп — удобно для шедулера
    for pg in opt.param_groups:
        if "_base_lr" not in pg:
            pg["_base_lr"] = pg["lr"]
    return opt, base_lrs
