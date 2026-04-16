from __future__ import annotations

from typing import Any, Optional, Dict, List

import torch
import torch.nn as nn
from lightning import LightningModule
from torch.optim import Adam, AdamW, NAdam, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from torchmetrics import MetricCollection
from torchmetrics.classification import (
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryAccuracy,
    BinaryF1Score,
    MulticlassAUROC,
    MulticlassAccuracy,
    MulticlassF1Score,
    MultilabelAUROC,
    MultilabelAveragePrecision,
    MultilabelF1Score,
)
from torchmetrics.regression import (
    MeanAbsoluteError,
    MeanSquaredError,
    R2Score,
    PearsonCorrCoef,
)


class ImageTaskLitModule(LightningModule):
    def __init__(
        self,
        net: nn.Module,
        problem_type: str,
        num_outputs: int,
        default_lr: float = 1e-3,
        weight_decay: float = 0.05,
        group_lrs: Optional[Dict[str, float]] = None,
        opt: str = "adamw",
        scheduler: str = "cosine",
        epochs: int = 100,
        warmup_epochs: int = 0,
        lr_min: float = 1e-6,
        loss: Optional[str] = None,
        pos_weight: Optional[list[float]] = None,
        named_param_groups: Optional[Dict[str, List[nn.Parameter]]] = None,
        monitor_metric: Optional[str] = None,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["net", "named_param_groups"])

        self.net = net
        self.problem_type = problem_type
        self.num_outputs = num_outputs
        self.named_param_groups = named_param_groups
        self.group_lrs = group_lrs or {}

        if self.problem_type not in {"binary", "multiclass", "multilabel", "regression"}:
            raise ValueError(f"Unsupported problem_type: {self.problem_type}")

        if pos_weight is None:
            init_pos_weight = torch.ones(
                self.num_outputs if self.problem_type in {"binary", "multilabel"} else 1
            )
        else:
            init_pos_weight = torch.tensor(pos_weight, dtype=torch.float32)
            if init_pos_weight.ndim == 0:
                init_pos_weight = init_pos_weight.unsqueeze(0)

        self.register_buffer("pos_weight_tensor", init_pos_weight.float())

        self.history = {}

        self._init_loss_fn()
        self._init_metrics()

    # -------------------------
    # lifecycle
    # -------------------------
    def on_fit_start(self):
        dm = self.trainer.datamodule

        if self.problem_type in {"binary", "multilabel"}:
            if hasattr(dm, "pos_weight") and dm.pos_weight is not None:
                pos_weight = dm.pos_weight.to(self.device)
                if pos_weight.ndim == 0:
                    pos_weight = pos_weight.unsqueeze(0)

                if pos_weight.numel() != self.pos_weight_tensor.numel():
                    raise ValueError(
                        f"datamodule.pos_weight shape mismatch: "
                        f"got {tuple(pos_weight.shape)}, expected {tuple(self.pos_weight_tensor.shape)}"
                    )
                self.pos_weight_tensor.data.copy_(pos_weight)

        self._init_loss_fn()

    # -------------------------
    # init helpers
    # -------------------------
    def _init_loss_fn(self):
        if self.problem_type == "binary":
            self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight_tensor)

        elif self.problem_type == "multilabel":
            self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight_tensor)

        elif self.problem_type == "multiclass":
            self.loss_fn = nn.CrossEntropyLoss()

        elif self.problem_type == "regression":
            if self.hparams.loss is None or str(self.hparams.loss).lower() == "mse":
                self.loss_fn = nn.MSELoss()
            elif str(self.hparams.loss).lower() == "mae":
                self.loss_fn = nn.L1Loss()
            elif str(self.hparams.loss).lower() == "huber":
                self.loss_fn = nn.HuberLoss()
            else:
                raise ValueError(f"Unsupported regression loss: {self.hparams.loss}")

    def _init_metrics(self):
        if self.problem_type == "binary":
            base = MetricCollection({
                "acc": BinaryAccuracy(),
                "f1": BinaryF1Score(),
                "auroc": BinaryAUROC(),
                "ap": BinaryAveragePrecision(),
            })
            self.train_metrics = base.clone(prefix="train_")
            self.val_metrics = base.clone(prefix="val_")
            self.test_metrics = base.clone(prefix="test_")

        elif self.problem_type == "multiclass":
            base = MetricCollection({
                "acc": MulticlassAccuracy(num_classes=self.num_outputs, average="macro"),
                "f1": MulticlassF1Score(num_classes=self.num_outputs, average="macro"),
                "auroc": MulticlassAUROC(num_classes=self.num_outputs, average="macro"),
            })
            self.train_metrics = base.clone(prefix="train_")
            self.val_metrics = base.clone(prefix="val_")
            self.test_metrics = base.clone(prefix="test_")

        elif self.problem_type == "multilabel":
            base = MetricCollection({
                "f1": MultilabelF1Score(num_labels=self.num_outputs, average="macro"),
                "auroc": MultilabelAUROC(num_labels=self.num_outputs, average="macro"),
                "ap": MultilabelAveragePrecision(num_labels=self.num_outputs, average="macro"),
            })
            self.train_metrics = base.clone(prefix="train_")
            self.val_metrics = base.clone(prefix="val_")
            self.test_metrics = base.clone(prefix="test_")

        elif self.problem_type == "regression":
            base = MetricCollection({
                "mae": MeanAbsoluteError(),
                "rmse": MeanSquaredError(squared=False),
                "r2": R2Score(),
                "pearson": PearsonCorrCoef(),
            })
            self.train_metrics = base.clone(prefix="train_")
            self.val_metrics = base.clone(prefix="val_")
            self.test_metrics = base.clone(prefix="test_")

    # -------------------------
    # forward
    # -------------------------
    def forward(self, x):
        out = self.net(x)
        if hasattr(out, "logits"):
            out = out.logits
        return out

    # -------------------------
    # target helpers
    # -------------------------
    def _prepare_targets(self, y: torch.Tensor) -> torch.Tensor:
        if self.problem_type == "binary":
            y = y.float()
            if y.ndim == 1:
                y = y.unsqueeze(1)
            return y

        if self.problem_type == "multiclass":
            if y.ndim > 1 and y.shape[-1] == 1:
                y = y.squeeze(-1)
            return y.long()

        if self.problem_type == "multilabel":
            return y.float()

        if self.problem_type == "regression":
            y = y.float()
            if self.num_outputs == 1 and y.ndim == 1:
                y = y.unsqueeze(1)
            return y

        raise ValueError(f"Unsupported problem_type: {self.problem_type}")

    def _compute_loss(
        self, logits: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.problem_type == "regression":
            mask = ~torch.isnan(y)
            if not mask.any():
                loss = logits.sum() * 0.0
                return loss, logits[:0], y[:0]

            logits = logits[mask]
            y = y[mask]
            loss = self.loss_fn(logits, y)
            return loss, logits, y

        loss = self.loss_fn(logits, y)
        return loss, logits, y

    def _metric_inputs(
        self, logits: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.problem_type == "binary":
            probs = torch.sigmoid(logits).squeeze(-1)
            target = y.squeeze(-1).long()
            return probs, target

        if self.problem_type == "multiclass":
            probs = torch.softmax(logits, dim=1)
            target = y.long()
            return probs, target

        if self.problem_type == "multilabel":
            probs = torch.sigmoid(logits)
            target = y.long()
            return probs, target

        if self.problem_type == "regression":
            preds = logits
            target = y

            if preds.ndim > 1 and preds.shape[-1] == 1:
                preds = preds.squeeze(-1)
            if target.ndim > 1 and target.shape[-1] == 1:
                target = target.squeeze(-1)

            return preds, target

        raise ValueError(f"Unsupported problem_type: {self.problem_type}")

    # -------------------------
    # optimizer param groups
    # -------------------------
    def _build_optimizer_param_groups(self):
        if self.named_param_groups is None or len(self.named_param_groups) == 0:
            return self.parameters()

        optimizer_groups = []

        for group_name, params in self.named_param_groups.items():
            params = [p for p in params if p.requires_grad]
            if len(params) == 0:
                continue

            group = {
                "params": params,
                "lr": self.group_lrs.get(group_name, self.hparams.default_lr),
                "weight_decay": self.hparams.weight_decay,
                "name": group_name,
            }
            optimizer_groups.append(group)

        return optimizer_groups

    # -------------------------
    # shared step
    # -------------------------
    def _shared_step(self, batch: Any, stage: str):
        if self.problem_type == "regression" and len(batch) == 3:
            x, y, _ = batch
        else:
            x, y = batch[:2]

        y = self._prepare_targets(y)
        logits = self(x)

        loss, logits, y = self._compute_loss(logits, y)

        batch_size = x.size(0)

        self.log(
            f"{stage}_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )

        metric_module = getattr(self, f"{stage}_metrics")
        preds_for_metric, target_for_metric = self._metric_inputs(logits, y)
        metric_values = metric_module(preds_for_metric, target_for_metric)

        self.log_dict(
            metric_values,
            on_step=False,
            on_epoch=True,
            prog_bar=(stage != "train"),
            batch_size=batch_size,
        )

        return loss

    # -------------------------
    # lightning steps
    # -------------------------
    def training_step(self, batch, batch_idx):
        loss = self._shared_step(batch, "train")

        opt = self.optimizers()
        if opt is not None:
            # 这里只显示第一组，真要看全组可后续再补
            self.log("lr", opt.param_groups[0]["lr"], on_step=True, on_epoch=False, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._shared_step(batch, "test")

    def predict_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0):
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        logits = self(x)

        if self.problem_type == "binary":
            return torch.sigmoid(logits)

        if self.problem_type == "multiclass":
            return torch.softmax(logits, dim=1)

        if self.problem_type == "multilabel":
            return torch.sigmoid(logits)

        return logits

    # -------------------------
    # optimizer / scheduler
    # -------------------------
    def configure_optimizers(self):
        params = self._build_optimizer_param_groups()
        opt_name = str(self.hparams.opt).lower()

        if opt_name == "adamw":
            optimizer = AdamW(params, lr=self.hparams.default_lr, weight_decay=self.hparams.weight_decay)
        elif opt_name == "adam":
            optimizer = Adam(params, lr=self.hparams.default_lr, weight_decay=self.hparams.weight_decay)
        elif opt_name == "nadam":
            optimizer = NAdam(params, lr=self.hparams.default_lr, weight_decay=self.hparams.weight_decay)
        elif opt_name == "sgd":
            optimizer = SGD(params, lr=self.hparams.default_lr, weight_decay=self.hparams.weight_decay, momentum=0.9)
        else:
            raise ValueError(f"Unsupported optimizer: {self.hparams.opt}")

        if self.hparams.scheduler == "none":
            return optimizer

        if self.hparams.scheduler == "cosine":
            total_epochs = int(self.hparams.epochs)
            warmup_epochs = int(self.hparams.warmup_epochs)

            if warmup_epochs > 0:
                warmup = LinearLR(
                    optimizer,
                    start_factor=1e-3,
                    end_factor=1.0,
                    total_iters=warmup_epochs,
                )
                cosine = CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, total_epochs - warmup_epochs),
                    eta_min=self.hparams.lr_min,
                )
                scheduler = SequentialLR(
                    optimizer,
                    schedulers=[warmup, cosine],
                    milestones=[warmup_epochs],
                )
            else:
                scheduler = CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, total_epochs),
                    eta_min=self.hparams.lr_min,
                )

            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1,
                },
            }

        raise ValueError(f"Unsupported scheduler: {self.hparams.scheduler}")
