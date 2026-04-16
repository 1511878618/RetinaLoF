from numpy import isin
from pytorch_lightning import LightningDataModule
from pathlib import Path
# from timm.data import ImageDataset, create_transform
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
import torchvision.transforms.v2 as transforms
from pytorch_lightning.utilities.types import TRAIN_DATALOADERS, EVAL_DATALOADERS
from torch.utils.data import (
    DataLoader,
    SequentialSampler,
    RandomSampler,
    WeightedRandomSampler,
)
import torch.nn.functional as F

from torchvision.transforms.v2.functional import InterpolationMode
import torch

from typing import Optional, Union, List, Dict, Tuple, Callable, Any, cast

# from pathlib import Path
# from timm.data.dataset import ImageDataset, _ERROR_RETRY
import timm
import logging

import pandas as pd
from .reader import create_reader
# from datasets.arrow_dataset import Dataset
import torchvision.transforms.v2 as T
from collections import defaultdict, Counter
from PIL import Image
import io

_logger = logging.getLogger(__name__)

from timm.data import dataset as timm_dataset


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
        # in_memory=True,
    ):

        super().__init__(
            root=root,
            reader=reader,
            split=split,
            class_map=class_map,
            load_bytes=load_bytes,
            img_mode=img_mode,
            transform=transform,
            target_transform=target_transform,
            # in_memory,
        )

    def __getitem__(self, index):

        img, target = self.reader[index]
        try:
            # check the img is a instance of open(xx)
            if not isinstance(img, Image.Image):
                img = img.read() if self.load_bytes else Image.open(img)
        except Exception as e:
            _logger.warning(
                f"Skipped sample (index {index}, file {self.reader.filename(index)}). {str(e)}"
            )
            self._consecutive_errors += 1
            if self._consecutive_errors < _ERROR_RETRY:
                return self.__getitem__((index + 1) % len(self.reader))
            else:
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


def cal_group_weight(c:Counter, start_level:int=0, end_level:int=-1, total_p:int=1.0): 
    """
    计算分组权重的函数。

    Args:
    c (Counter): 包含分组计数的Counter对象。
    start_level (int): 开始计算权重的层级，默认为0。
    end_level (int): 结束计算权重的层级，默认为-1，表示计算到最后一层。
    total_p (float): 总权重，默认为1.0。

    Returns:
    dict: 分组权重的结果字典。
    """

    total_level = len(list(c.keys())[0])
    if end_level == -1:
        end_level = total_level - 1

    if start_level == end_level:
        # 计算当前层级的权重
        current_c = {k: 1.0 / v for k, v in c.items()}
        total = sum(current_c.values())
        return {k: (v / total) * total_p for k, v in current_c.items()}
    else:
        current_level_group_dict = defaultdict(dict)

        # 按当前层级分组
        for k, v in c.items():
            current_level_group_dict[k[start_level]].update({k: v})

        # 计算每个分组的权重 TODO:可能存在一定的问题！！
        # each_p = {k: 1 / sum(v.values()) for k, v in current_level_group_dict.items()}
        # total = sum(each_p.values())
        # each_p = {k: (v / total) * total_p for k, v in each_p.items()}
        each_p = {k : total_p / len(current_level_group_dict) for k in current_level_group_dict.keys()}

        start_level = start_level + 1

        # 递归调用并合并结果
        result = {}
        for level_name, send_to_next_dict in current_level_group_dict.items():
            sub_result = cal_group_weight(send_to_next_dict, start_level, end_level, total_p=each_p[level_name])
            result.update(sub_result)
        return result


def create_random_sample(dataset: ImageDataset, by: Union[str, List[str]], is_qt=False) -> WeightedRandomSampler:
    """
    Create a weighted random sampler for a given dataset based on specified labels.

    Args:
        dataset (Union[ImageDataset, Dataset]): The dataset to create the random sampler for.
        by (Union[str, List[str]]): The label(s) to use for creating the random sample. Can be a single label or a list of labels.

    Returns:
        WeightedRandomSampler: The weighted random sampler for the dataset.

    Raises:
        TypeError: If the 'by' argument is not a string or a list of strings.
    """
    if isinstance(by, list):
        by = by[0]
        print(f"only use {by} to create random sample, even with many columns") 



    if is_qt:
        from cadFace.loss.utils.LDS import LDSWeight
        import numpy as np 

        ind_labels = np.array([l[by] for p, l in dataset.reader.matched_class_to_idx.items()]) # this is used for 
        labels = np.array([l[by] for p, l in dataset.reader.samples])

        ldsweight = LDSWeight(ind_labels, lds_kernel="gaussian", lds_ks=5, lds_sigma=2, bin_nums=100)

        sample_weights = ldsweight.transform(labels)  

    else:
        if isinstance(by, list):
            by = by[0]
            print(f"only use {by} to create random sample, even with many columns") 
        from collections import Counter
        counter = Counter()
        ind_labels = [l[by] for p, l in dataset.reader.matched_class_to_idx.items()] # this is used for
        ind_weights = counter.update(ind_labels)
        ind_weights = {k: 1.0 / v for k, v in counter.items()}
        sums = sum(ind_weights.values())
        ind_weights = {k: v / sums for k, v in ind_weights.items()}
        print(f"ind_weights: {ind_weights}")
        labels = [l[by] for p, l in dataset.reader.samples]

        sample_weights = [ind_weights[l] for l in labels]


    sampler = WeightedRandomSampler(sample_weights, len(dataset), replacement=True)

    return sampler


from functools import partial

def collate_fn(batch, target_columns:Union[str, None]=None, weights=False):
    images = []
    labels = []
    weights_list = [] # only for qt task and weigtts is True
    for x, y in batch:
        images.append((x))
        if target_columns:
            if isinstance(target_columns, list):
                labels.append([y[col] for col in target_columns])
            else:
                labels.append(y[target_columns])
        else:
            labels.append(y)
        
        if weights:
            weights_list.append(y["weights"])


    x = torch.stack(images)

    y = torch.tensor(labels) if target_columns else labels 
    if weights and target_columns:

        weights_array = torch.tensor(weights_list).flatten()
        return x, y , weights_array 
    else:
        return x, y 


def build_collate_fn(target_columns:Union[str, None]=None, weights=False):

    return partial(collate_fn, target_columns=target_columns, weights=weights)


class CadDatasetModule(LightningDataModule):
    """
    dataset/
        train/
            ind1/
                xxxx_abc.jpg
            ind2/
                xxxx_abc.jpg
                xxxx_abcd.jpg
        validation/
            ind1/
        test/
            ind1/
        score.csv  # id corresponding to each folder of train, validation, test should as the first columns and labels as the left columns


    """

    def __init__(
        self,
        data_root: str,
        batch_size: int = 32,
        num_workers: int = 4,
        class_map_csv_path: str = None,
        target_columns: Union[list[str], str] = None,
        weighted_sample_column: str = None,  # this only for bt and should be contained in target_columns
        input_size: int = 224,
        color_jitter: float = 0.05,
        vflip: float = 0.3,
        drop_center: list[str] = None,
        is_simple_run=False,
        task_type="qt",
        weighted_loss=False,
        data_partition=None,
        in_memory=True,
        **kwargs,
    ):
        super().__init__()

        self.save_hyperparameters()
        self.data_path = Path(self.hparams.data_root)
        self.train_transforms = self.build_transform(is_train=True)
        self.eval_transforms = self.build_transform(is_train=False)
        self.class_map_csv_path = (
            class_map_csv_path
            if class_map_csv_path is not None
            else f"{self.data_path}/class_map.csv"
        )
        self.is_qt = True if task_type == "qt" else False
        self.weighted_loss = weighted_loss 
        print(self.class_map_csv_path)
        self.target_columns = target_columns
        self.data_partition = data_partition
        self.input_size = input_size

        self.train_dataset = ImageDataset(
            # root=str(self.data_path / "train"),
            root=None,
            reader=create_reader(
                "CSVReader",
                root=str(self.data_path),
                class_map=self.class_map_csv_path,
                split="train",
                target_column=self.target_columns,
                data_partition=self.data_partition,
                in_memory=in_memory,
                num_workers=num_workers,
            ),
            transform=self.train_transforms,
        )
        self.val_dataset =  ImageDataset(
            # root=str(self.data_path / "validation"),
            root = None, 
            reader=create_reader(
                "CSVReader",
                root=str(self.data_path),
                class_map=self.class_map_csv_path,
                target_column=self.target_columns,
                split = "validation",
            ),
            transform=self.eval_transforms,
        )
        self.test_dataset = ImageDataset(
            # str(self.data_path / "test"),
            root = None, 
            reader=create_reader(
                "CSVReader",
                root=str(self.data_path),
                class_map=self.class_map_csv_path,
                target_column=self.target_columns,
                split = "test",
            ),
            transform=self.eval_transforms,
        )

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            by = self.hparams["task"]
            # import pdb;pdb.set_trace()
            ind_labels = [[l[each] for each in by] for p, l in self.train_dataset.reader.matched_class_to_idx.items()] # this is used for
            
            train_targets = torch.Tensor(ind_labels)


            # 避免除 0
            # if self.hparams['num_classes'] ==2:
            if len(self.hparams['task']) == 1:
                # do one hot 
                train_targets =  F.one_hot(torch.as_tensor(train_targets.squeeze(1), dtype=torch.long), num_classes=2)

            pos = train_targets.sum(dim=0)   # 每个标签的正样本数
            neg = train_targets.shape[0] - pos
            self.pos_weight = neg / torch.clamp(pos, min=1.0)

            print("Computed pos_weight:", self.pos_weight,"with ", by)
    def build_transform(self, is_train: bool = True):
        t = [
            T.ToTensor(),
            T.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),

            # T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            ]

        if is_train:
            base_t = [T.Resize([self.hparams.input_size,self.hparams.input_size])] 

            enhance_T = [
                # T.RandomHorizontalFlip(0.5),
                # T.RandomVerticalFlip(0.5),
                # T.RandomRotation(90),
                # T.ColorJitter(0.2, 0.2, 0.2, 0.2),
                # T.ColorJitter(brightness=self.hparams.color_jitter, contrast=self.hparams.color_jitter, saturation=self.hparams.color_jitter),
                T.AutoAugment(policy=T.AutoAugmentPolicy.IMAGENET)
            ]
            train_t = base_t + enhance_T if not self.hparams.is_simple_run else base_t 

            return T.Compose(train_t + t )

        # return transforms.Compose([T.Resize([224,224])] + t )
        return T.Compose(
            [T.Resize([self.hparams.input_size, self.hparams.input_size])] + t
        )

    def train_dataloader(self) -> TRAIN_DATALOADERS:  # TODO: reader is ok
        train_dataset = self.train_dataset
        print(f"training dataset have images: {len(train_dataset)}, and have ind : {len(train_dataset.reader.matched_class_to_idx)}", )
        print("train transform: ", self.train_transforms)
        if self.hparams.drop_center:
            print(f"will drop center {self.hparams.drop_center}")
            train_dataset.reader.filter(lambda x: x["center"] not in self.hparams.drop_center)

        if self.hparams.weighted_sample_column:
            train_sampler = create_random_sample(
                train_dataset,
                 by=self.hparams.weighted_sample_column,
                is_qt =self.is_qt ,
            )
            print(f"is_qt : {self.is_qt}")
            print(f"will use {self.hparams.weighted_sample_column} to create random sample")

        else:
            train_sampler = RandomSampler(train_dataset)

        if self.weighted_loss and self.is_qt:
            print("will use weighted loss to train qt task")
            from cadFace.loss.utils.LDS import LDSWeight
            ind_labels = [l[self.hparams.target_columns] for p, l in train_dataset.reader.matched_class_to_idx.items()] # this is used for
            ldsweight = LDSWeight(ind_labels, lds_kernel="gaussian", lds_ks=5, lds_sigma=2, bin_nums=100)

            new_reader_sample = []
            for p, l in train_dataset.reader.samples:
                l["weights"] = ldsweight.transform([l[self.hparams.target_columns]])
                new_reader_sample.append((p,l))
            train_dataset.reader.samples = new_reader_sample

        train_collate_fn = build_collate_fn(target_columns=self.target_columns, weights=self.weighted_loss and self.is_qt)

        return DataLoader(
            train_dataset,
            sampler=train_sampler,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=True,
            persistent_workers=True,
            drop_last=True,
            collate_fn=train_collate_fn,
            
            
        )

    def val_dataloader(self) -> EVAL_DATALOADERS:
        print(self.target_columns)
        val_dataset = self.val_dataset

        print(f"validation dataset have images: {len(val_dataset)}, and have ind : {len(val_dataset.reader.matched_class_to_idx)}")

        if self.hparams.drop_center:
            print(f"will drop center {self.hparams.drop_center}")
            val_dataset.reader.filter(lambda x: x["center"] not in self.hparams.drop_center)

        val_sampler = SequentialSampler(val_dataset)
        val_collate_fn = build_collate_fn(target_columns=self.target_columns)
        return DataLoader(
            val_dataset,
            sampler=val_sampler,
            batch_size=self.hparams.test_batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=True,
            persistent_workers=True,
            drop_last=False,
            collate_fn=val_collate_fn,
        )

    def test_dataloader(self) -> EVAL_DATALOADERS:
        test_dataset = self.test_dataset
        print(f"test dataset have images: {len(test_dataset)}, and have ind : {len(test_dataset.reader.matched_class_to_idx)}")
        if self.hparams.drop_center:
            print(f"will drop center {self.hparams.drop_center}")
            test_dataset.reader.filter(lambda x: x["center"] not in self.hparams.drop_center)

        test_sampler = SequentialSampler(test_dataset)
        test_collate_fn = build_collate_fn(target_columns=self.target_columns)
        return DataLoader(
            test_dataset,
            sampler=test_sampler,
            batch_size=self.hparams.test_batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=True,
            persistent_workers=True,
            drop_last=False,
            collate_fn=test_collate_fn,
        )

    def predict_dataloader(self, subset="test",drop_center=None) -> EVAL_DATALOADERS:

        test_dataset = ImageDataset(
            # str(self.data_path / subset),
            root = None, 
            reader=create_reader(
                "CSVReader",
                root=str(self.data_path),
                class_map=self.class_map_csv_path,
                split = subset,
            ),
            transform=self.eval_transforms,
        )
        # if drop_center:
        #     print(f"will drop center {drop_center}")
        #     test_dataset.reader.filter(lambda x: x["center"] not in drop_center)
        print(f"shape of test dataset is {len(test_dataset)}")
        test_sampler = SequentialSampler(test_dataset)
        test_collate_fn = build_collate_fn()
        return DataLoader(
            test_dataset,
            sampler=test_sampler,
            batch_size=self.hparams.test_batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=True,
            persistent_workers=True,
            drop_last=False,
            collate_fn=test_collate_fn,
        )

