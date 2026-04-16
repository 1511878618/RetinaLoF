from __future__ import annotations

from pathlib import Path
from typing import Optional, Union, List, Dict, Tuple, Callable, Any
from functools import partial
from collections import Counter, defaultdict
import io
import logging

import torch
import torch.nn.functional as F
from torch.utils.data import (
    DataLoader,
    SequentialSampler,
    RandomSampler,
    WeightedRandomSampler,
)
from lightning import LightningDataModule
from pytorch_lightning.utilities.types import TRAIN_DATALOADERS, EVAL_DATALOADERS

from PIL import Image
import torchvision.transforms.v2 as T
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
import timm
from timm.data.dataset import _ERROR_RETRY

from .reader import create_reader

_logger = logging.getLogger(__name__)


# ------------------------------------------------------
# Dataset
# ------------------------------------------------------
class ImageDataset(timm.data.dataset.ImageDataset):
    def __init__(
        self,
        root,
        reader=None,
        split="train",
        class_map=None,
        load_bytes=False,
        img_mode="RGB",
        transform=None,
        target_transform=None,
    ):
        self.load_bytes = load_bytes
        self.img_mode = img_mode
        super().__init__(
            root=root,
            reader=reader,
            split=split,
            class_map=class_map,
            # load_bytes=load_bytes,
            # img_mode=img_mode,
            transform=transform,
            target_transform=target_transform,
        )

    def __getitem__(self, index):
        img, target = self.reader[index]
        try:
            if not isinstance(img, Image.Image):
                img = img.read() if self.load_bytes else Image.open(img)
        except Exception as e:
            _logger.warning(
                f"Skipped sample (index {index}, file {self.reader.filename(index)}). {str(e)}"
            )
            self._consecutive_errors += 1
            if self._consecutive_errors < _ERROR_RETRY:
                return self.__getitem__((index + 1) % len(self.reader))
            raise e

        self._consecutive_errors = 0

        if self.img_mode and not self.load_bytes:
            img = img.convert(self.img_mode)

        if self.transform is not None:
            img = self.transform(img)

        if target is None:
            target = -1
        elif self.target_transform is not None:
            target = self.target_transform(target)

        return img, target


# ------------------------------------------------------
# Helpers
# ------------------------------------------------------
def _as_list(x: Union[str, List[str], Tuple[str, ...], None]) -> List[str]:
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    return list(x)


def _extract_target_from_label_dict(
    label_dict: Dict[str, Any],
    target_columns: List[str],
    problem_type: str,
):
    """
    从 reader 的 label dict 中抽取单个样本的目标。
    返回：
      - binary      -> int/float scalar
      - multiclass  -> int scalar
      - multilabel  -> List[float]
      - regression  -> float 或 List[float]
    """
    if problem_type == "binary":
        if len(target_columns) != 1:
            raise ValueError("binary task requires exactly 1 target column")
        return int(label_dict[target_columns[0]])

    if problem_type == "multiclass":
        if len(target_columns) != 1:
            raise ValueError("multiclass task requires exactly 1 target column")
        return int(label_dict[target_columns[0]])

    if problem_type == "multilabel":
        if len(target_columns) < 1:
            raise ValueError("multilabel task requires at least 1 target column")
        return [float(label_dict[col]) for col in target_columns]

    if problem_type == "regression":
        if len(target_columns) == 1:
            return float(label_dict[target_columns[0]])
        return [float(label_dict[col]) for col in target_columns]

    raise ValueError(f"Unsupported problem_type: {problem_type}")


def _reader_samples_to_targets(
    reader,
    target_columns: List[str],
    problem_type: str,
) -> torch.Tensor:
    """
    只从 reader.samples 中读取标签，不读图像。
    返回 shape:
      - binary      -> [N, 1]
      - multiclass  -> [N]
      - multilabel  -> [N, C]
      - regression  -> [N, 1] or [N, D]
    """
    targets = []
    for _, label_dict in reader.samples:
        targets.append(
            _extract_target_from_label_dict(
                label_dict=label_dict,
                target_columns=target_columns,
                problem_type=problem_type,
            )
        )

    if problem_type == "binary":
        return torch.tensor(targets, dtype=torch.float32).unsqueeze(1)

    if problem_type == "multiclass":
        return torch.tensor(targets, dtype=torch.long)

    if problem_type == "multilabel":
        return torch.tensor(targets, dtype=torch.float32)

    if problem_type == "regression":
        t = torch.tensor(targets, dtype=torch.float32)
        if t.ndim == 1:
            t = t.unsqueeze(1)
        return t

    raise ValueError(f"Unsupported problem_type: {problem_type}")


def create_random_sample(
    dataset: ImageDataset,
    by: Union[str, List[str]],
    problem_type: str,
) -> WeightedRandomSampler:
    """
    WeightedRandomSampler:
      - binary / multiclass: 按单列类别频次反比采样
      - multilabel: 默认只按第一列标签采样（必须显式知道这是近似策略）
      - regression: 不建议用这个接口
    """
    cols = _as_list(by)
    if len(cols) == 0:
        raise ValueError("weighted_sample_column must not be empty")

    if problem_type == "regression":
        raise ValueError("WeightedRandomSampler is not supported for regression here")

    if problem_type == "multilabel" and len(cols) > 1:
        _logger.warning(
            "multilabel weighted sampling only uses the first column: %s", cols[0]
        )

    col = cols[0]

    labels = [label_dict[col] for _, label_dict in dataset.reader.samples]
    counter = Counter(labels)
    inv_freq = {k: 1.0 / v for k, v in counter.items()}
    total = sum(inv_freq.values())
    class_weights = {k: v / total for k, v in inv_freq.items()}

    sample_weights = [class_weights[label] for label in labels]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
    return sampler


def build_collate_fn(
    target_columns: List[str],
    problem_type: str,
    include_weights: bool = False,
):
    """
    输出和新版 CAD_pl 对齐：
      - binary      -> y: [B, 1] float
      - multiclass  -> y: [B] long
      - multilabel  -> y: [B, C] float
      - regression  -> y: [B, 1] / [B, D] float
    """
    def collate_fn(batch):
        images = []
        labels = []
        weights_list = []

        for x, y in batch:
            images.append(x)

            if not isinstance(y, dict):
                raise TypeError(
                    "Expected dataset target to be dict-like before collate extraction"
                )

            target = _extract_target_from_label_dict(
                label_dict=y,
                target_columns=target_columns,
                problem_type=problem_type,
            )
            labels.append(target)

            if include_weights:
                weights_list.append(float(y["weights"]))

        x = torch.stack(images)

        if problem_type == "binary":
            y = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)

        elif problem_type == "multiclass":
            y = torch.tensor(labels, dtype=torch.long)

        elif problem_type == "multilabel":
            y = torch.tensor(labels, dtype=torch.float32)

        elif problem_type == "regression":
            y = torch.tensor(labels, dtype=torch.float32)
            if y.ndim == 1:
                y = y.unsqueeze(1)
        else:
            raise ValueError(f"Unsupported problem_type: {problem_type}")

        if include_weights:
            weights_tensor = torch.tensor(weights_list, dtype=torch.float32)
            return x, y, weights_tensor

        return x, y

    return collate_fn


def build_predict_collate_fn(
    target_columns: List[str],
    problem_type: str,
    meta_columns: Optional[List[str]] = None,
):
    """
    预测专用 collate_fn
    返回:
      x, y, meta

    其中:
      - x: tensor batch
      - y: 与训练一致格式的 target tensor
      - meta: List[dict]，保留 file_name / eid 等元信息
    """
    if meta_columns is None:
        meta_columns = ["file_name", "eid"]

    def collate_fn(batch):
        images = []
        labels = []
        meta_list = []

        for x, y in batch:
            images.append(x)

            if not isinstance(y, dict):
                raise TypeError(
                    "Expected dataset target to be dict-like for predict collate"
                )

            # 训练/评估用标签
            target = _extract_target_from_label_dict(
                label_dict=y,
                target_columns=target_columns,
                problem_type=problem_type,
            )
            labels.append(target)

            # 保留 metadata
            meta = {}
            for col in meta_columns:
                if col in y:
                    meta[col] = y[col]
            meta_list.append(meta)

        x = torch.stack(images)

        if problem_type == "binary":
            y = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)

        elif problem_type == "multiclass":
            y = torch.tensor(labels, dtype=torch.long)

        elif problem_type == "multilabel":
            y = torch.tensor(labels, dtype=torch.float32)

        elif problem_type == "regression":
            y = torch.tensor(labels, dtype=torch.float32)
            if y.ndim == 1:
                y = y.unsqueeze(1)

        else:
            raise ValueError(f"Unsupported problem_type: {problem_type}")

        return x, y, meta_list

    return collate_fn


# ------------------------------------------------------
# DataModule
# ------------------------------------------------------
class ImageTaskDataModule(LightningDataModule):
    """
    与新版 CAD_pl 对齐的 DataModule。

    支持：
      - problem_type = "binary"
      - problem_type = "multiclass"
      - problem_type = "multilabel"
      - problem_type = "regression"
    """

    def __init__(
        self,
        data_root: str,
        batch_size: int = 32,
        test_batch_size: Optional[int] = None,
        num_workers: int = 4,
        class_map_csv_path: Optional[str] = None,
        target_columns: Union[List[str], str, None] = None,
        problem_type: str = "binary",
        # num_classes: Optional[int] = None,   # multiclass / multilabel 可选校验用
        # num_outputs: Optional[int] = None,   # regression 可选校验用
        weighted_sample_column: Optional[Union[str, List[str]]] = None,
        input_size: int = 224,
        color_jitter: float = 0.05,
        vflip: float = 0.3,

        is_simple_run: bool = False,
        weighted_loss: bool = False,     # 仅 regression 时使用
        data_partition=None,
        in_memory: bool = True,
        pin_memory: bool = True,
        persistent_workers: Optional[bool] = None,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.data_path = Path(data_root)
        self.class_map_csv_path = (
            class_map_csv_path
            if class_map_csv_path is not None
            else str(self.data_path / "class_map.csv")
        )

        self.problem_type = problem_type
        if self.problem_type not in {"binary", "multiclass", "multilabel", "regression"}:
            raise ValueError(f"Unsupported problem_type: {self.problem_type}")

        self.target_columns = _as_list(target_columns)
        if len(self.target_columns) == 0:
            raise ValueError("target_columns must not be empty")

        self.test_batch_size = test_batch_size if test_batch_size is not None else batch_size
        self.pin_memory = pin_memory
        self._persistent_workers = (
            persistent_workers if persistent_workers is not None else (num_workers > 0)
        )

        self.train_transforms = self.build_transform(is_train=True)
        self.eval_transforms = self.build_transform(is_train=False)

        self.train_dataset: Optional[ImageDataset] = None
        self.val_dataset: Optional[ImageDataset] = None
        self.test_dataset: Optional[ImageDataset] = None

        self.pos_weight: Optional[torch.Tensor] = None

    # -------------------------
    # setup
    # -------------------------
    def setup(self, stage: Optional[str] = None):
        if stage in ("fit", None):
            self.train_dataset = self._build_dataset(split="train", transform=self.train_transforms)
            self.val_dataset = self._build_dataset(split="validation", transform=self.eval_transforms)



            # self._validate_target_shape(self.train_dataset)
            self._compute_pos_weight_if_needed(self.train_dataset)

            if self.hparams.weighted_loss and self.problem_type == "regression":
                self._attach_regression_weights(self.train_dataset)

        if stage in ("test", None):
            self.test_dataset = self._build_dataset(split="test", transform=self.eval_transforms)

            # self._validate_target_shape(self.test_dataset)

    # -------------------------
    # build dataset / transforms
    # -------------------------
    def _build_dataset(self, split: str, transform):
        reader = create_reader(
            "CSVReader",
            root=str(self.data_path),
            class_map=self.class_map_csv_path,
            split=split,
            target_column=self.target_columns,
            data_partition=self.hparams.data_partition if split == "train" else None,
            in_memory=self.hparams.in_memory,
            num_workers=self.hparams.num_workers,
        )

        dataset = ImageDataset(
            root=None,
            reader=reader,
            transform=transform,
        )
        return dataset


    def build_transform(self, is_train: bool = True):
        t = [
            T.ToTensor(),
            T.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
        ]

        resize_t = [T.Resize([self.hparams.input_size, self.hparams.input_size])]

        if is_train:
            aug_t = []
            if not self.hparams.is_simple_run:
                aug_t = [
                    T.AutoAugment(policy=T.AutoAugmentPolicy.IMAGENET),
                ]
            return T.Compose(resize_t + aug_t + t)

        return T.Compose(resize_t + t)

    # -------------------------
    # validation / stats
    # -------------------------
    # def _validate_target_shape(self, dataset: ImageDataset):
    #     targets = _reader_samples_to_targets(
    #         dataset.reader,
    #         target_columns=self.target_columns,
    #         problem_type=self.problem_type,
    #     )

    #     if self.problem_type == "binary":
    #         if targets.ndim != 2 or targets.shape[1] != 1:
    #             raise ValueError(f"binary targets must have shape [N,1], got {tuple(targets.shape)}")

    #     elif self.problem_type == "multiclass":
    #         if targets.ndim != 1:
    #             raise ValueError(f"multiclass targets must have shape [N], got {tuple(targets.shape)}")
    #         if self.hparams.num_classes is not None:
    #             max_label = int(targets.max().item())
    #             if max_label >= self.hparams.num_classes:
    #                 raise ValueError(
    #                     f"multiclass label max={max_label} exceeds num_classes={self.hparams.num_classes}"
    #                 )

    #     elif self.problem_type == "multilabel":
    #         if targets.ndim != 2:
    #             raise ValueError(f"multilabel targets must have shape [N,C], got {tuple(targets.shape)}")
    #         if self.hparams.num_classes is not None and targets.shape[1] != self.hparams.num_classes:
    #             raise ValueError(
    #                 f"multilabel target dim={targets.shape[1]} != num_classes={self.hparams.num_classes}"
    #             )

    #     elif self.problem_type == "regression":
    #         if targets.ndim != 2:
    #             raise ValueError(f"regression targets must have shape [N,1] or [N,D], got {tuple(targets.shape)}")
    #         if self.hparams.num_outputs is not None and targets.shape[1] != self.hparams.num_outputs:
    #             raise ValueError(
    #                 f"regression target dim={targets.shape[1]} != num_outputs={self.hparams.num_outputs}"
    #             )

    def _compute_pos_weight_if_needed(self, dataset: ImageDataset):
        if self.problem_type not in {"binary", "multilabel"}:
            self.pos_weight = None
            return

        train_targets = _reader_samples_to_targets(
            dataset.reader,
            target_columns=self.target_columns,
            problem_type=self.problem_type,
        )
        # binary -> [N,1], multilabel -> [N,C]
        pos = train_targets.sum(dim=0)
        neg = train_targets.shape[0] - pos
        self.pos_weight = neg / torch.clamp(pos, min=1.0)

        print(f"Computed pos_weight: {self.pos_weight} with columns {self.target_columns}")

    def _attach_regression_weights(self, dataset: ImageDataset):
        """
        保留你原来的 regression weighted_loss 逻辑。
        这里只在 regression 下生效。
        """
        from cadFace.loss.utils.LDS import LDSWeight

        if len(self.target_columns) != 1:
            raise ValueError("weighted regression currently expects exactly 1 target column")

        target_col = self.target_columns[0]
        ind_labels = [label_dict[target_col] for _, label_dict in dataset.reader.matched_class_to_idx.items()]
        ldsweight = LDSWeight(ind_labels, lds_kernel="gaussian", lds_ks=5, lds_sigma=2, bin_nums=100)

        new_reader_samples = []
        for p, label_dict in dataset.reader.samples:
            label_dict = dict(label_dict)
            label_dict["weights"] = ldsweight.transform([label_dict[target_col]])
            new_reader_samples.append((p, label_dict))

        dataset.reader.samples = new_reader_samples

    # -------------------------
    # dataloaders
    # -------------------------
    def train_dataloader(self) -> TRAIN_DATALOADERS:
        if self.train_dataset is None:
            self.setup("fit")

        train_dataset = self.train_dataset
        print(
            f"training dataset have images: {len(train_dataset)}, "
            f"and have ind: {len(train_dataset.reader.matched_class_to_idx)}"
        )
        print("train transform:", self.train_transforms)

        if self.hparams.weighted_sample_column:
            train_sampler = create_random_sample(
                train_dataset,
                by=self.hparams.weighted_sample_column,
                problem_type=self.problem_type,
            )
            print(f"will use {self.hparams.weighted_sample_column} to create random sample")
        else:
            train_sampler = RandomSampler(train_dataset)

        train_collate_fn = build_collate_fn(
            target_columns=self.target_columns,
            problem_type=self.problem_type,
            include_weights=(self.hparams.weighted_loss and self.problem_type == "regression"),
        )

        return DataLoader(
            train_dataset,
            sampler=train_sampler,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self._persistent_workers,
            drop_last=True,
            collate_fn=train_collate_fn,
        )

    def val_dataloader(self) -> EVAL_DATALOADERS:
        if self.val_dataset is None:
            self.setup("fit")

        val_dataset = self.val_dataset
        print(
            f"validation dataset have images: {len(val_dataset)}, "
            f"and have ind: {len(val_dataset.reader.matched_class_to_idx)}"
        )

        val_sampler = SequentialSampler(val_dataset)
        val_collate_fn = build_collate_fn(
            target_columns=self.target_columns,
            problem_type=self.problem_type,
            include_weights=False,
        )

        return DataLoader(
            val_dataset,
            sampler=val_sampler,
            batch_size=self.test_batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self._persistent_workers,
            drop_last=False,
            collate_fn=val_collate_fn,
        )

    def test_dataloader(self) -> EVAL_DATALOADERS:
        if self.test_dataset is None:
            self.setup("test")

        test_dataset = self.test_dataset
        print(
            f"test dataset have images: {len(test_dataset)}, "
            f"and have ind: {len(test_dataset.reader.matched_class_to_idx)}"
        )

        test_sampler = SequentialSampler(test_dataset)
        test_collate_fn = build_collate_fn(
            target_columns=self.target_columns,
            problem_type=self.problem_type,
            include_weights=False,
        )

        return DataLoader(
            test_dataset,
            sampler=test_sampler,
            batch_size=self.test_batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self._persistent_workers,
            drop_last=False,
            collate_fn=test_collate_fn,
        )

    def predict_dataloader(
        self,
        subset: str = "test",
        meta_columns: Optional[List[str]] = None,
    ) -> EVAL_DATALOADERS:
        predict_dataset = self._build_dataset(split=subset, transform=self.eval_transforms)
        print(f"shape of predict dataset is {len(predict_dataset)}")

        predict_sampler = SequentialSampler(predict_dataset)
        predict_collate_fn = build_predict_collate_fn(
            target_columns=self.target_columns,
            problem_type=self.problem_type,
            meta_columns=meta_columns if meta_columns is not None else ["file_name", "eid"],
        )

        return DataLoader(
            predict_dataset,
            sampler=predict_sampler,
            batch_size=self.test_batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self._persistent_workers,
            drop_last=False,
            collate_fn=predict_collate_fn,
        )
