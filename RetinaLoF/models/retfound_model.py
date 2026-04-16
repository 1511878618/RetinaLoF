from __future__ import annotations

from pathlib import Path
from functools import partial
from typing import Optional, Dict, Any, List

import torch
import torch.nn as nn
from timm import create_model


class RETFoundModel:
    """
    RETFound / ViT-Large 模型定义类

    当前基于:
      - timm.create_model("vit_large_patch16_224", ...)
      - 可选加载 RETFound 预训练权重
      - 支持 scratch / full / linear_probe / partial
    """

    def __init__(
        self,
        problem_type: str,
        num_outputs: int,
        pretrained: bool = False,
        checkpoint_path: Optional[str] = None,
        input_size: int = 224,
        head_type: str = "linear",
        hidden_dim: int = 512,
        dropout: float = 0.1,
        drop_path_rate: float = 0.05,
        global_pool: str = "avg",
        finetune_mode: str = "scratch",   # scratch / full / linear_probe / partial
        unfreeze_last_n: int = 0,         # partial finetune only
        **kwargs,
    ):
        self.problem_type = problem_type
        self.num_outputs = num_outputs

        self.pretrained = pretrained
        self.checkpoint_path = checkpoint_path

        self.input_size = input_size
        self.head_type = head_type
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.drop_path_rate = drop_path_rate
        self.global_pool = global_pool

        self.finetune_mode = finetune_mode
        self.unfreeze_last_n = unfreeze_last_n

        self.extra_kwargs = kwargs
        self.model: Optional[nn.Module] = None

    # -------------------------
    # public API
    # -------------------------
    def create(self) -> nn.Module:
        model = self._build_backbone()
        self._load_checkpoint_if_needed(model)

        self._replace_head(model)
        self._apply_finetune(model)

        self.model = model
        return model

    def get_named_param_groups(self) -> Dict[str, List[nn.Parameter]]:
        """
        返回命名参数组，不绑定 lr / weight_decay
        """
        if self.model is None:
            raise RuntimeError("Call create() before get_named_param_groups().")

        head_module = self._get_head_module(self.model)
        head_params = [p for p in head_module.parameters() if p.requires_grad]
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
            "model_name": "RETFound",
            "backbone": "vit_large_patch16_224",
            "problem_type": self.problem_type,
            "num_outputs": self.num_outputs,
            "pretrained": self.pretrained,
            "checkpoint_path": self.checkpoint_path,
            "head_type": self.head_type,
            "input_size": self.input_size,
            "dropout": self.dropout,
            "drop_path_rate": self.drop_path_rate,
            "global_pool": self.global_pool,
            "finetune_mode": self.finetune_mode,
            "unfreeze_last_n": self.unfreeze_last_n,
            "total_params": total_params,
            "trainable_params": trainable_params,
        }

    # -------------------------
    # internal methods
    # -------------------------
    def _build_backbone(self) -> nn.Module:
        model = create_model(
            "vit_large_patch16_224",
            pretrained=self.pretrained,
            num_classes=self.num_outputs,
            drop_rate=self.dropout,
            drop_path_rate=self.drop_path_rate,
            drop_block_rate=None,
            img_size=self.input_size,
            global_pool=self.global_pool,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
        )
        return model

    def _replace_head(self, model: nn.Module):
        # timm vit large 常见 head
        if not hasattr(model, "head"):
            raise ValueError("Expected timm ViT model to have attribute 'head'.")

        in_dim = model.head.in_features

        if self.head_type == "linear":
            model.head = nn.Linear(in_dim, self.num_outputs)

        elif self.head_type == "mlp":
            model.head = nn.Sequential(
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

        print(f"[RETFoundModel] loading weights from {ckpt_path}")
        model_state = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        # 兼容旧 RETFound 权重格式
        if "model" in model_state:
            model_state = model_state["model"]

        msg = model.load_state_dict(model_state, strict=False)
        del model_state

        print(msg)

        # 允许 head / fc_norm 缺失
        allowed_missing = {
            "head.weight",
            "head.bias",
            "fc_norm.weight",
            "fc_norm.bias",
        }
        # unexpected = set(msg.unexpected_keys)
        missing = set(msg.missing_keys)

        # if len(unexpected) > 0:
        #     raise ValueError(f"[RETFoundModel] unexpected keys found: {unexpected}")

        if not missing.issubset(allowed_missing):
            raise ValueError(
                f"[RETFoundModel] missing keys beyond allowed set. "
                f"missing={missing}, allowed={allowed_missing}"
            )

    def _apply_finetune(self, model: nn.Module):
        # 先默认全部可训练
        for p in model.parameters():
            p.requires_grad = True

        if self.finetune_mode == "scratch":
            return

        if self.finetune_mode == "full":
            return

        if self.finetune_mode == "linear_probe":
            for p in model.parameters():
                p.requires_grad = False

            for p in self._get_head_module(model).parameters():
                p.requires_grad = True
            return

        if self.finetune_mode == "partial":
            # 先全部冻结
            for p in model.parameters():
                p.requires_grad = False

            # head 永远可训练
            for p in self._get_head_module(model).parameters():
                p.requires_grad = True

            # ViT block 通常在 model.blocks
            if not hasattr(model, "blocks"):
                raise ValueError("Expected ViT model to have attribute 'blocks' for partial finetune.")

            blocks = list(model.blocks)
            n = min(int(self.unfreeze_last_n), len(blocks))

            if n > 0:
                for blk in blocks[-n:]:
                    for p in blk.parameters():
                        p.requires_grad = True

            # 通常建议 norm 也解冻
            if hasattr(model, "norm"):
                for p in model.norm.parameters():
                    p.requires_grad = True

            if hasattr(model, "fc_norm"):
                for p in model.fc_norm.parameters():
                    p.requires_grad = True

            return

        raise ValueError(f"Unsupported finetune_mode: {self.finetune_mode}")

    def _get_head_module(self, model: nn.Module) -> nn.Module:
        return model.head
