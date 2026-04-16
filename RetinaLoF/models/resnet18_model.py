from __future__ import annotations

from pathlib import Path
from typing import Optional, Dict, Any, List

import torch
import torch.nn as nn
import torchvision.models as tvm


class ResNet18Model:
    """
    benchmark 用的 ResNet18 模型定义类

    只统一最基本参数：
      - problem_type
      - num_outputs
    """

    def __init__(
        self,
        problem_type: str,
        num_outputs: int,
        pretrained: bool = False,
        checkpoint_path: Optional[str] = None,
        head_type: str = "linear",
        hidden_dim: int = 512,
        dropout: float = 0.0,
        finetune_mode: str = "scratch",   # scratch / full / linear_probe / partial
        unfreeze_last_n: int = 0,         # partial finetune only
        **kwargs,
    ):
        self.problem_type = problem_type
        self.num_outputs = num_outputs

        self.pretrained = pretrained
        self.checkpoint_path = checkpoint_path

        self.head_type = head_type
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        self.finetune_mode = finetune_mode
        self.unfreeze_last_n = unfreeze_last_n

        self.extra_kwargs = kwargs
        self.model: Optional[nn.Module] = None

    # -------------------------
    # public API
    # -------------------------
    def create(self) -> nn.Module:
        model = self._build_backbone()
        self._replace_head(model)
        self._load_checkpoint_if_needed(model)
        self._apply_finetune(model)

        self.model = model
        return model

    def get_named_param_groups(self) -> Dict[str, List[nn.Parameter]]:
        """
        返回命名参数组，不绑定 lr / weight_decay
        """
        if self.model is None:
            raise RuntimeError("Call create() before get_named_param_groups().")

        head_params = [p for p in self.model.fc.parameters() if p.requires_grad]
        head_param_ids = {id(p) for p in head_params}

        backbone_params = [
            p for p in self.model.parameters()
            if p.requires_grad and id(p) not in head_param_ids
        ]

        return {
            "backbone": backbone_params,
            "head": head_params,
        }

    def summary(self) -> Dict[str, Any]:
        if self.model is None:
            raise RuntimeError("Call create() before summary().")

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        return {
            "model_name": "resnet18",
            "problem_type": self.problem_type,
            "num_outputs": self.num_outputs,
            "pretrained": self.pretrained,
            "checkpoint_path": self.checkpoint_path,
            "head_type": self.head_type,
            "finetune_mode": self.finetune_mode,
            "unfreeze_last_n": self.unfreeze_last_n,
            "total_params": total_params,
            "trainable_params": trainable_params,
        }

    # -------------------------
    # internal methods
    # -------------------------
    def _build_backbone(self) -> nn.Module:
        weights = tvm.ResNet18_Weights.DEFAULT if self.pretrained else None
        model = tvm.resnet18(weights=weights)
        return model

    def _replace_head(self, model: nn.Module):
        in_dim = model.fc.in_features

        if self.head_type == "linear":
            model.fc = nn.Linear(in_dim, self.num_outputs)

        elif self.head_type == "mlp":
            model.fc = nn.Sequential(
                nn.Linear(in_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_dim, self.num_outputs),
            )
        else:
            raise ValueError(f"Unsupported head_type: {self.head_type}")

    def _load_checkpoint_if_needed(self, model: nn.Module):
        if self.checkpoint_path is None:
            return

        ckpt_path = Path(self.checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)

        cleaned_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("net."):
                cleaned_state_dict[k[len("net."):]] = v
            elif k.startswith("model."):
                cleaned_state_dict[k[len("model."):]] = v
            else:
                cleaned_state_dict[k] = v

        missing, unexpected = model.load_state_dict(cleaned_state_dict, strict=False)
        print(f"[ResNet18Model] loaded checkpoint from {ckpt_path}")
        print(f"[ResNet18Model] missing keys: {len(missing)}")
        print(f"[ResNet18Model] unexpected keys: {len(unexpected)}")

    def _apply_finetune(self, model: nn.Module):
        # 默认全部可训练
        for p in model.parameters():
            p.requires_grad = True

        if self.finetune_mode == "scratch":
            return

        if self.finetune_mode == "full":
            return

        if self.finetune_mode == "linear_probe":
            for p in model.parameters():
                p.requires_grad = False
            for p in model.fc.parameters():
                p.requires_grad = True
            return

        if self.finetune_mode == "partial":
            for p in model.parameters():
                p.requires_grad = False

            for p in model.fc.parameters():
                p.requires_grad = True

            stages = [model.layer1, model.layer2, model.layer3, model.layer4]
            n = min(int(self.unfreeze_last_n), len(stages))

            if n > 0:
                for stage in stages[-n:]:
                    for p in stage.parameters():
                        p.requires_grad = True
            return

        raise ValueError(f"Unsupported finetune_mode: {self.finetune_mode}")
