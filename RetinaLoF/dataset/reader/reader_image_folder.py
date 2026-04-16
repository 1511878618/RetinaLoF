from timm.data.readers.reader import Reader
from timm.data.readers.img_extensions import get_img_extensions
from typing import Dict, List, Optional, Set, Tuple, Union
import os
from timm.utils.misc import natural_key
from .class_map import load_class_map
import numpy as np
import pandas as pd 
from PIL import Image
from pathlib import Path

def find_images_and_targets(
    folder: str,
    types: Optional[Union[List, Tuple, Set]] = None,
    class_to_idx: Optional[Dict] = None,
    leaf_name_only: bool = True,
    sort: bool = True,
):
    """Walk folder recursively to discover images and map them to classes by folder names.

    Args:
        folder: root of folder to recrusively search
        types: types (file extensions) to search for in path
        class_to_idx: specify mapping for class (folder name) to class index if set
        leaf_name_only: use only leaf-name of folder walk for class names
        sort: re-sort found images by name (for consistent ordering)

    Returns:
        A list of image and target tuples, class_to_idx mapping
    """
    types = get_img_extensions(as_set=True) if not types else set(types)
    labels = []
    filenames = []
    # for root, subdirs, files in os.walk(folder, topdown=False, followlinks=True):
    #     rel_path = os.path.relpath(root, folder) if (root != folder) else ""
    #     label = (
    #         os.path.basename(rel_path)
    #         if leaf_name_only
    #         else rel_path.replace(os.path.sep, "_")
    #     )
    #     for f in files:
    #         base, ext = os.path.splitext(f)
    #         if ext.lower() in types:
    #             filenames.append(os.path.join(root, f))
    #             labels.append(label)
    for file in Path(folder).rglob("*"):
        base = file.stem
        ext = file.suffix
        if ext.lower() in types:
            filenames.append(str(file))
            labels.append(str(file.parent.name))

    if class_to_idx is None:
        # building class index
        unique_labels = set(labels)
        sorted_labels = list(sorted(unique_labels, key=natural_key))
        class_to_idx = {c: idx for idx, c in enumerate(sorted_labels)}

    # match each others
    images_and_targets = []
    matched_class_to_idx ={} # for debug
    for f, l in zip(filenames, labels):
        if l in class_to_idx:
            images_and_targets.append((f, {"file_name":f,"eid":l, **class_to_idx[l]}))
            # matched_class_to_idx.append(class_to_idx[l])
            matched_class_to_idx[l] = class_to_idx[l]

    # images_and_targets = [
    #     (f, {"file_name":f, **class_to_idx[l]}) for f, l in zip(filenames, labels) if l in class_to_idx
    # ]  # add file_name to dict

    if sort:
        images_and_targets = sorted(images_and_targets, key=lambda k: natural_key(k[0]))
    return images_and_targets, class_to_idx, matched_class_to_idx

import io


def load_image_to_memory(image_path):
    with open(image_path, "rb") as f:  # 以二进制模式读取文件
        img_bytes = f.read()
    return Image.open(io.BytesIO(img_bytes))  # 加载为 PIL 图像对象


def load_all(samples, num_workers=4):
    # Load all images into memory (multi-threaded)
    if num_workers == 0:

        res = [(load_image_to_memory(path), target) for path, target in samples]

    else:
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as e:

            def load_samples(x):
                # print(x)
                try:
                    return load_image_to_memory(x[0]), x[1]
                except Exception as e:
                    print(f"error in load_samples {x} with error {e}")
                    # return None
                    raise e

            # sample is (path, target)
            res = list(e.map(load_samples, samples))

    return res


class ReaderImageFolderWithCSV(Reader):
    """
    train/
        xxxx_abc.jpg
        xxxx_dad.png
        ....
    test/
        xxxx_abc.jpg
        xxxx_dad.png
        ....
    target.csv

    1. will read all the files in train and test folder
    2. drop any file that is not in target.csv with specific columns (e.g. Age columns)

    """

    def __init__(
        self,
        root,
        class_map="",
        target_column=None,
        split="train",
        data_partition=None,
        in_memory: bool = False,
        num_workers: int = 4,
        #  allocat_dict=True
    ):
        """
        allocat_dict: will concat all the values of the dict
        """
        super().__init__()
        # self.allocat_dict = (
        #     allocat_dict  # if true, will concat all the values of the dict
        # )
        self.root = root
        class_to_idx = None
        self.in_memory = False
        self.split = split
        if class_map:
            class_to_idx = load_class_map(class_map, root, target_column=target_column, split=self.split)
        else:
            raise ValueError("class_map must be specified")
        self.samples, self.class_to_idx, self.matched_class_to_idx = find_images_and_targets(
            root, class_to_idx=class_to_idx
        )
        self.matched_class_map = pd.DataFrame(self.matched_class_to_idx).T.reset_index(drop=False, names=["eid"])

        self.data_partition = data_partition
        # import pdb ;pdb.set_trace()
        if self.data_partition is not None and self.data_partition <= 1.0:
            print(f"data_partition is {self.data_partition} and will be used to sample the eid of data")

            raw_eid_nums = len(self.matched_class_map)
            self.matched_class_map = self.matched_class_map.sample(frac=self.data_partition, random_state=42, replace=False)
            self.samples = [i for i in self.samples if i[1]["eid"] in self.matched_class_map["eid"].values]
            print(f"sampled {len(self.samples)} pictures from {len(self.matched_class_map)} eid with data_partition {self.data_partition} from raw eid num: {raw_eid_nums}")

        # if len(self.samples) == 0:
        #     raise RuntimeError(
        #         f"Found 0 images in subfolders of {root}. "
        #         f'Supported image extensions are {", ".join(get_img_extensions())}'
        #     )
        # check wheater matched is equal to passed class_map.csv
        if len(self.matched_class_to_idx) != len(class_to_idx):
            print(f"Warning: matched_class_to_idx is not equal to passed class_map.csv, will drop the unmatched: {class_map} have {len(class_to_idx)} individuals while matched_class_to_idx have {len(self.matched_class_to_idx)} individuals")
            # self.class_to_idx = self.matched_class_to_idx

        if isinstance(target_column, str):
            self.dist = self.matched_class_map[target_column].value_counts()


        if in_memory:
            self.in_memory = True
            print(f"load all images into memory with num_workers {num_workers}")
            import time

            start = time.time()
            self.samples = load_all(self.samples, num_workers=num_workers)

            print(
                f"load all images into memory with num_workers {num_workers} cost {time.time()-start}"
            )

    def __getitem__(self, index):
        path, target = self.samples[index]
        # if self.allocat_dict:
        #     target = np.array([v for k, v in target.items()])
        if self.in_memory:
            return path, target
        else:
            return open(path, "rb"), target
        # return {"image": open(path, "rb"), **target}

    def __len__(self):
        return len(self.samples)

    def _filename(self, index, basename=False, absolute=False):
        filename = self.samples[index][0]
        if basename:
            filename = os.path.basename(filename)
        elif not absolute:
            filename = os.path.relpath(filename, self.root)
        return filename
    def filter(self, func):
        print(f"before filter, the num is {len(self.samples)}")
        self.samples = [sample for sample in self.samples if func(sample[1])]
        print(f"after filter, the num is {len(self.samples)}")
    # def _prepare_weights(self):


# class ReaderImageFolderWithCSVStriced(ReaderImageFolderWithCSV):
#     def __init__(self, root, class_map="", target_column=None, stricted_column=None,allocat_dict=True):
#         self.stricted_column = stricted_column

#         if stricted_column is not None:
#             if target_column is None:
#                 target_column = []
#             target_column += stricted_column

#         super().__init__(class_map=class_map, target_column=target_column, stricted_column=stricted_column,allocat_dict=allocat_dict)
