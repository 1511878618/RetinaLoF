from __future__ import annotations

from typing import Dict, List, Any
import torch.nn as nn


def build_optimizer_param_groups(
    named_param_groups: Dict[str, List[nn.Parameter]],
    default_lr: float,
    default_weight_decay: float,
    group_lr: Dict[str, float] | None = None,
    group_weight_decay: Dict[str, float] | None = None,
):
    """
    把模型返回的“命名参数组”转成 optimizer 真正可用的 param_groups

    例如:
    named_param_groups = {
        "backbone": [...],
        "head": [...],
    }

    group_lr = {
        "head": 1e-4,
        "backbone": 1e-5,
    }
    """
    if group_lr is None:
        group_lr = {}
    if group_weight_decay is None:
        group_weight_decay = {}

    param_groups = []

    for group_name, params in named_param_groups.items():
        params = [p for p in params if p.requires_grad]
        if len(params) == 0:
            continue

        group = {
            "params": params,
            "lr": group_lr.get(group_name, default_lr),
            "weight_decay": group_weight_decay.get(group_name, default_weight_decay),
            "name": group_name,
        }
        param_groups.append(group)

    return param_groups
