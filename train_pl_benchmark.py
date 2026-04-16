#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
这个代码基于默认参数进行训练，只支持调整

ResNet18 binary
python train_main.py \
  --model-name resnet18 \
  --data-path /path/to/data \
  --class-map /path/to/labels.feather \
  --problem-type binary \
  --task CAD \
  --batch-size 16 \
  --epochs 10

RETFound binary
python train_main.py \
  --model-name retfound \
  --data-path /path/to/data \
  --class-map /path/to/labels.feather \
  --problem-type binary \
  --task CAD \
  --batch-size 8 \
  --epochs 10

multiclass
python train_main.py \
  --model-name resnet18 \
  --data-path /path/to/data \
  --class-map /path/to/labels.feather \
  --problem-type multiclass \
  --task disease_stage \
  --num-outputs 4

multilabel
python train_main.py \
  --model-name retfound \
  --data-path /path/to/data \
  --class-map /path/to/labels.feather \
  --problem-type multilabel \
  --task gene1 gene2 gene3

regression
python train_main.py \
  --model-name resnet18 \
  --data-path /path/to/data \
  --class-map /path/to/labels.feather \
  --problem-type regression \
  --task age bmi sbp \
  --num-outputs 3
"""
from __future__ import annotations

import argparse
import json
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Dict, Any, List

import pandas as pd
import torch
from lightning import Trainer, seed_everything
from lightning.pytorch import loggers as pl_loggers
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.callbacks.progress import TQDMProgressBar
from lightning.pytorch.loggers import CSVLogger
from tqdm import tqdm

from RetinaLoF.dataset import ImageTaskDataModule
from RetinaLoF.model.pl_model import ImageTaskLitModule

# ===== 你的模型类 =====
from RetinaLoF.models.resnet18_model import ResNet18Model
from RetinaLoF.models.retfound_model import RETFoundModel

seed_everything(42, workers=True)
warnings.filterwarnings("ignore")


# =========================================================
# Registry
# =========================================================
MODEL_REGISTRY = {
    "resnet18": {
        "class": ResNet18Model,
        "config": "RetinaLoF/configs/models/resnet18.json",
    },
    "retfound_full": {
        "class": RETFoundModel,
        "config": "RetinaLoF/configs/models/retfound_full.json",
    },
    "retfound_linear_prob": {
        "class": RETFoundModel,
        "config": "RetinaLoF/configs/models/retfound_linear_prob.json",
    },
    "retfound_mlp_prob": {
        "class": RETFoundModel,
        "config": "RetinaLoF/configs/models/retfound_mlp_prob.json",
    },
    "retfound_partial": {
        "class": RETFoundModel,
        "config": "RetinaLoF/configs/models/retfound_partial.json",
    },
}


# =========================================================
# Utils
# =========================================================
def load_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def infer_num_outputs(problem_type: str, task_columns: List[str], num_outputs_arg: int | None) -> int:
    if problem_type == "binary":
        return 1
    if problem_type == "multiclass":
        if num_outputs_arg is None:
            raise ValueError("multiclass task requires --num-outputs")
        return int(num_outputs_arg)
    if problem_type == "multilabel":
        return len(task_columns)
    if problem_type == "regression":
        return int(num_outputs_arg) if num_outputs_arg is not None else len(task_columns)
    raise ValueError(f"Unsupported problem_type: {problem_type}")


def build_model_and_litmodule(
    model_name: str,
    problem_type: str,
    num_outputs: int,
    model_cfg: Dict[str, Any],
    train_cfg: Dict[str, Any],
):
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_name: {model_name}")

    model_cls = MODEL_REGISTRY[model_name]["class"]

    # 1) 模型定义类
    model_def = model_cls(
        problem_type=problem_type,
        num_outputs=num_outputs,
        **model_cfg,
    )

    # 2) 创建网络
    net = model_def.create()
    named_param_groups = model_def.get_named_param_groups()

    # 3) LightningModule
    lit_model = ImageTaskLitModule(
        net=net,
        problem_type=problem_type,
        num_outputs=num_outputs,
        default_lr=train_cfg["default_lr"],
        weight_decay=train_cfg["weight_decay"],
        group_lrs=train_cfg.get("group_lrs", {}),
        opt=train_cfg["optimizer"],
        scheduler=train_cfg["scheduler"],
        epochs=train_cfg["epochs"],
        warmup_epochs=train_cfg["warmup_epochs"],
        lr_min=train_cfg["lr_min"],
        named_param_groups=named_param_groups,
    )

    return model_def, lit_model


def predict_outputs(
    model,
    predict_loader,
    device="cuda:0",
    problem_type="binary",
    target_columns=None,
):
    model.eval()
    model.to(device)

    if target_columns is None:
        target_columns = []

    preds = []
    with torch.no_grad():
        for batch in tqdm(predict_loader, desc="predicting", total=len(predict_loader)):
            x, y, meta_list = batch
            logits = model(x.to(device))

            if problem_type == "binary":
                y_hat = torch.sigmoid(logits).squeeze(-1).detach().cpu().numpy()
                y_true = y.squeeze(-1).detach().cpu().numpy()

                for i in range(len(meta_list)):
                    row = dict(meta_list[i])
                    row["y"] = y_true[i]
                    row["y_hat"] = y_hat[i]
                    preds.append(row)

            elif problem_type == "multiclass":
                probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
                y_true = y.detach().cpu().numpy()

                for i in range(len(meta_list)):
                    row = dict(meta_list[i])
                    row["y"] = y_true[i]
                    row["y_hat"] = int(probs[i].argmax())
                    for c in range(probs.shape[1]):
                        row[f"prob_{c}"] = probs[i, c]
                    preds.append(row)

            elif problem_type == "multilabel":
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                y_true = y.detach().cpu().numpy()

                for i in range(len(meta_list)):
                    row = dict(meta_list[i])
                    for c, col_name in enumerate(target_columns):
                        row[col_name] = y_true[i, c]
                        row[f"{col_name}_pred"] = probs[i, c]
                    preds.append(row)

            elif problem_type == "regression":
                y_hat = logits.detach().cpu().numpy()
                y_true = y.detach().cpu().numpy()

                if y_hat.ndim == 1:
                    y_hat = y_hat[:, None]
                if y_true.ndim == 1:
                    y_true = y_true[:, None]

                for i in range(len(meta_list)):
                    row = dict(meta_list[i])
                    if len(target_columns) == 1:
                        row[target_columns[0]] = y_true[i, 0]
                        row[f"{target_columns[0]}_pred"] = y_hat[i, 0]
                    else:
                        for c, col_name in enumerate(target_columns):
                            row[col_name] = y_true[i, c]
                            row[f"{col_name}_pred"] = y_hat[i, c]
                    preds.append(row)

            else:
                raise ValueError(f"Unsupported problem_type: {problem_type}")

    return preds


def get_parser():
    parser = argparse.ArgumentParser(description="ImageTask benchmark main script")

    # 基本
    parser.add_argument("--model-name", required=True, choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--output-dir", default="logs")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--fast-run", action="store_true")
    parser.add_argument("--precision", default="32-true")
    parser.add_argument("--devices", default=1, type=int)
    parser.add_argument("--num-workers", default=4, type=int)

    # 数据
    parser.add_argument("--data-path", dest="data_root", required=True)
    parser.add_argument("--class-map", dest="class_map_csv_path", required=True)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--test-batch-size", default=128, type=int)
    parser.add_argument("--input-size", default=224, type=int)
    parser.add_argument("--simple-run", dest="is_simple_run", action="store_true")

    # 任务
    parser.add_argument(
        "--problem-type",
        required=True,
        choices=["binary", "multiclass", "multilabel", "regression"],
    )
    parser.add_argument("--task", nargs="+", required=True, help="target column(s)")
    parser.add_argument("--num-outputs", default=None, type=int)

    # 主脚本可覆盖训练层常用参数（可选）
    parser.add_argument("--epochs", default=None, type=int)
    parser.add_argument("--optimizer", default='adamw')
    parser.add_argument("--default-lr", dest="default_lr", default=1e-3, type=float)
    parser.add_argument("--lr-backbone", dest="lr_backbone", default=1e-4, type=float)
    parser.add_argument("--lr-head", dest="lr_head", default=1e-3, type=float)
    parser.add_argument("--weight-decay", dest="weight_decay", default=1e-3, type=float)
    parser.add_argument("--scheduler", default='cosine')
    parser.add_argument("--warmup-epochs", dest="warmup_epochs", default=0, type=int)
    parser.add_argument("--lr-min", dest="lr_min", default='1e-6', type=float)

    # 早停
    parser.add_argument("--early-stop", action="store_true")
    parser.add_argument("--ckpt-path", default=None)

    return parser


def main():
    parser = get_parser()
    args = parser.parse_args()

    model_name = args.model_name
    registry_item = MODEL_REGISTRY[model_name]
    config_path = registry_item["config"]

    cfg = load_json(config_path)
    model_cfg = deepcopy(cfg["defaults"]["model"])
    train_cfg = deepcopy(cfg["defaults"]["train"])

    # -----------------------------------------------------
    # 任务参数
    # -----------------------------------------------------
    task_columns = args.task
    problem_type = args.problem_type
    num_outputs = infer_num_outputs(problem_type, task_columns, args.num_outputs)

    # -----------------------------------------------------
    # 允许 CLI 覆盖训练层默认参数
    # -----------------------------------------------------
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    else:
        train_cfg.setdefault("epochs", 20)

    if args.optimizer is not None:
        train_cfg["optimizer"] = args.optimizer
    if args.default_lr is not None:
        train_cfg["default_lr"] = args.default_lr
    if args.weight_decay is not None:
        train_cfg["weight_decay"] = args.weight_decay
    if args.scheduler is not None:
        train_cfg["scheduler"] = args.scheduler
    if args.warmup_epochs is not None:
        train_cfg["warmup_epochs"] = args.warmup_epochs
    if args.lr_min is not None:
        train_cfg["lr_min"] = args.lr_min

    # 组学习率覆盖
    train_cfg.setdefault("group_lrs", {})
    if args.lr_backbone is not None:
        train_cfg["group_lrs"]["backbone"] = args.lr_backbone
    if args.lr_head is not None:
        train_cfg["group_lrs"]["head"] = args.lr_head

    # -----------------------------------------------------
    # DataModule
    # -----------------------------------------------------
    data_module = ImageTaskDataModule(
        data_root=args.data_root,
        class_map_csv_path=args.class_map_csv_path,
        target_columns=task_columns,
        problem_type=problem_type,
        # num_outputs=num_outputs if problem_type == "regression" else None,
        # num_classes=num_outputs if problem_type in {"multiclass", "multilabel"} else None,
        batch_size=args.batch_size,
        test_batch_size=args.test_batch_size,
        num_workers=args.num_workers,
        input_size=args.input_size,
        is_simple_run=args.is_simple_run,
    )

    # -----------------------------------------------------
    # Model + LightningModule
    # -----------------------------------------------------
    model_def, lit_model = build_model_and_litmodule(
        model_name=model_name,
        problem_type=problem_type,
        num_outputs=num_outputs,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
    )

    print("[Model Summary]")
    print(model_def.summary())

    # -----------------------------------------------------
    # 输出目录
    # -----------------------------------------------------
    out_dir = Path(args.output_dir) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------
    # Trainer
    # -----------------------------------------------------
    csv_logger = CSVLogger(save_dir=out_dir, name=None, version=None)
    tb_logger = pl_loggers.TensorBoardLogger(save_dir=out_dir, name=None, version=None)

    checkpoint_callback = ModelCheckpoint(
        dirpath=out_dir,
        filename="best-{epoch:02d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=False,
        save_weights_only=True,
    )

    callbacks = [
        LearningRateMonitor(logging_interval="epoch"),
        TQDMProgressBar(refresh_rate=10),
        checkpoint_callback,
    ]

    if args.early_stop:
        callbacks.append(
            EarlyStopping(
                monitor="val_loss",
                patience=3,
                mode="min",
                verbose=True,
            )
        )

    trainer = Trainer(
        max_epochs=train_cfg["epochs"],
        accelerator="auto",
        devices=args.devices if torch.cuda.is_available() else "auto",
        precision=args.precision,
        fast_dev_run=1 if args.fast_run else False,
        logger=[csv_logger, tb_logger],
        callbacks=callbacks,
    )

    # -----------------------------------------------------
    # Train / Test
    # -----------------------------------------------------
    if not args.test:
        trainer.fit(
            lit_model,
            datamodule=data_module,
            ckpt_path=args.ckpt_path,
        )

        best_ckpt = checkpoint_callback.best_model_path
        if not best_ckpt:
            raise RuntimeError("No best checkpoint was saved.")

        print(f"[Best checkpoint] {best_ckpt}")

        trainer.test(
            model=lit_model,
            datamodule=data_module,
            ckpt_path=best_ckpt,
        )

        # 预测导出
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

        train_pred = pd.DataFrame(
            predict_outputs(
                lit_model,
                data_module.predict_dataloader(subset="train"),
                device=device,
                problem_type=problem_type,
                target_columns=task_columns,
            )
        )
        train_pred["subset"] = "train"
        train_pred.to_csv(out_dir / "train_pred.csv", index=False)

        val_pred = pd.DataFrame(
            predict_outputs(
                lit_model,
                data_module.predict_dataloader(subset="validation"),
                device=device,
                problem_type=problem_type,
                target_columns=task_columns,
            )
        )
        val_pred["subset"] = "validation"
        val_pred.to_csv(out_dir / "val_pred.csv", index=False)

        test_pred = pd.DataFrame(
            predict_outputs(
                lit_model,
                data_module.predict_dataloader(subset="test"),
                device=device,
                problem_type=problem_type,
                target_columns=task_columns,
            )
        )
        test_pred["subset"] = "test"
        test_pred.to_csv(out_dir / "test_pred.csv", index=False)

        all_pred = pd.concat([train_pred, val_pred, test_pred], ignore_index=True)
        all_pred.to_csv(out_dir / "all_pred.csv", index=False)
        all_pred.to_feather(out_dir / "all_pred.feather")

        print("Training / testing / prediction done.")

    else:
        if args.ckpt_path is None:
            raise ValueError("--test 模式下必须提供 --ckpt-path")

        trainer.test(
            model=lit_model,
            datamodule=data_module,
            ckpt_path=args.ckpt_path,
        )

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        test_pred = pd.DataFrame(
            predict_outputs(
                lit_model,
                data_module.predict_dataloader(subset="test"),
                device=device,
                problem_type=problem_type,
                target_columns=task_columns,
            )
        )
        test_pred["subset"] = "test"
        test_pred.to_csv(out_dir / "test_pred.csv", index=False)
        test_pred.to_feather(out_dir / "test_pred.feather")

        print("Test done.")


if __name__ == "__main__":
    main()
