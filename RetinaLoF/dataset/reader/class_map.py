import os
import pickle
import pandas as pd


def load_class_map(map_or_filename, root="", target_column=None, split="train"):
    """
    copy from timm.data.readers

    add a new feature for csv files and target column;
    first column will be used as key of class_map while target_column will be used as value of class_map

    """

    if isinstance(map_or_filename, dict):
        assert dict, "class_map dict must be non-empty"
        return map_or_filename
    class_map_path = map_or_filename
    if not os.path.exists(class_map_path):
        class_map_path = os.path.join(root, class_map_path)
        assert os.path.exists(class_map_path), (
            "Cannot locate specified class map file (%s)" % map_or_filename
        )
    class_map_ext = os.path.splitext(map_or_filename)[-1].lower()
    if class_map_ext == ".txt":
        with open(class_map_path) as f:
            class_to_idx = {v.strip(): k for k, v in enumerate(f)}
    elif class_map_ext == ".pkl":
        with open(class_map_path, "rb") as f:
            class_to_idx = pickle.load(f)
    elif class_map_ext == ".csv" or class_map_ext == ".feather":
        if class_map_ext == ".feather":
            df = pd.read_feather(class_map_path)
            # set index to first column
            df = df.set_index(df.columns[0])
        elif class_map_ext == ".csv":
            df = pd.read_csv(class_map_path, index_col=0)

        if split:
            df = df[df['type'] == split]

        if target_column and isinstance(target_column, (list, str)):
            if isinstance(target_column, str):
                target_column = [target_column]

            print(f"before drop NA, the num is {len(df)}")
            if len(target_column) < 2:
                df = df.dropna(subset=target_column[0])  # 使用特定列，去除空值
                print(f"will drop NA by {target_column} and now the num is {len(df)}")
            else:
                print("Won't drop NA by target_column with more than 1 columns")
        else: 
            target_column = df.columns
        for col in target_column:
            assert col in df.columns, f"target_column {col} not in csv file"

        class_to_idx = df.to_dict(orient="index")
    else:
        assert False, f"Unsupported class map file extension ({class_map_ext})."
    return class_to_idx


