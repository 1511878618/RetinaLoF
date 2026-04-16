from torchvision.io import read_image
import torch
import pandas as pd
from typing import Union, List, Dict, Tuple, Optional
from sklearn.model_selection import train_test_split
import numpy as np
from pandas import DataFrame
import os.path as osp


def getFileName(path):
    return osp.splitext(osp.split(path)[1])[0]


def load_image(filename):
    return read_image(filename) / 255.0


def randomSelect(main_list: List, alt_list: Union[List, None] = None, num=1, seed=None):
    """
    TODO:only support num at 1, may support for other num in the future
    prob 表示，直接返回空的概率
    """
    if seed is not None:
        np.random.seed(seed)
    if len(main_list) > 1:
        selected_list = main_list
    elif len(main_list) == 1:
        selected_list = main_list if alt_list is None else main_list + alt_list
    else:
        if alt_list is not None:
            selected_list = alt_list
        else:
            raise ValueError(
                "main_list and alt_list should not be None at the same time"
            )
    selected = np.random.choice(selected_list, num).tolist()

    return selected


def train_test_val_split(data, stratify=None, train_ratio=0.7, validation_ratio=0.2):
    """
    data: pd.DataFrame
    """
    # train_ratio, validation_ratio, test_ratio = 0.7, 0.2, 0.1  # 7:2:1
    test_ratio = 1 - train_ratio - validation_ratio

    train_data, test_data = train_test_split(
        data,
        test_size=test_ratio,
        random_state=42,
        stratify=data[stratify],
    )  # stratify按照标签分层采样
    train_data, validation_data = train_test_split(
        train_data,
        test_size=validation_ratio / (train_ratio + validation_ratio),
        random_state=42,
        stratify=train_data[stratify],
    )
    return train_data, validation_data, test_data


class RandomSetWhite(torch.nn.Module):
    """Rotate by one of the given angles."""

    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, img):
        """
        Args:
            img (PIL Image or Tensor): Image to be flipped.

        Returns:
            PIL Image or Tensor: Randomly flipped image.
        """
        if torch.rand(1) < self.p:
            return torch.zeros_like(img)
        return img

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(p={self.p})"


def filter_cadFaceDataset(dataset_csv: Union[str, pd.DataFrame], check_head_pos=True):
    """
    keep all head pose
    """
    if isinstance(dataset_csv, str):
        data = pd.read_csv(dataset_csv)
    elif isinstance(dataset_csv, pd.DataFrame):
        data = dataset_csv
    else:
        raise TypeError("dataset_csv should be a str or a pd.DataFrame")

    # step1 status is clear
    if "eid_status" in data.columns:
        data = data[data["eid_status"] == "clear"]
    if "is_profile" in data.columns:
        data = data[data["is_profile"] == False]  # filter profile

    # step2 去掉缺失姿态太多的
    if "head_pos_label" in data.columns and check_head_pos:

        def tmpFunc(x):
            notIn = []
            # if "lower_head" not in x:
            #     notIn.append("lower_head")
            if "Frontal" not in x:
                notIn.append("Frontal")
            if "Right Profile" not in x:
                notIn.append("Right Profile")
            if "Left Profile" not in x:
                notIn.append("Left Profile")
            return len(notIn)

        data_count = (
            data.groupby("eid")
            .apply(
                lambda x: pd.Series(
                    {"type": tmpFunc(sorted(x["head_pos_label"].unique()))}
                )
            )
            .sort_values("type", ascending=False)
        )
        print(f"before filter, data shape is {len(data_count)}")
        keep_eid = data_count[data_count["type"] < 1].index.tolist()
        data = data[data["eid"].isin(keep_eid)]
        print(f"after filter, data shape is {len(keep_eid)}")

    return data


