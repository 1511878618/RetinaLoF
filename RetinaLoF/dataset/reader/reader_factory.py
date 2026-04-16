import os

from.reader_image_folder import ReaderImageFolderWithCSV  # supported for classmap with csv 
from timm.data.readers.reader_image_in_tar import ReaderImageInTar
def create_reader(name, root, split="train", **kwargs):
    """
    copy from timm.data.readers.reader_factory.py
    """
    name = name.lower()
    name = name.split("/", 1)
    prefix = ""
    if len(name) > 1:
        prefix = name[0]
    name = name[-1]

    # FIXME improve the selection right now just tfds prefix or fallback path, will need options to
    # explicitly select other options shortly
    if prefix == "hfds":
        from timm.data.readers.reader_hfds import ReaderHfds  # defer tensorflow import

        reader = ReaderHfds(root, name, split=split, **kwargs)
    elif prefix == "tfds":
        from timm.data.readers.reader_tfds import ReaderTfds  # defer tensorflow import

        reader = ReaderTfds(root, name, split=split, **kwargs)
    elif prefix == "wds":
        from timm.data.readers.reader_wds import ReaderWds

        kwargs.pop("download", False)
        reader = ReaderWds(root, name, split=split, **kwargs)
    else:
        assert os.path.exists(root)
        # default fallback path (backwards compat), use image tar if root is a .tar file, otherwise image folder
        # FIXME support split here or in reader?
        if os.path.isfile(root) and os.path.splitext(root)[1] == ".tar":
            reader = ReaderImageInTar(root, **kwargs)
        else:
            # reader = ReaderImageFolder(root, **kwargs)
            reader = ReaderImageFolderWithCSV(root, split=split,**kwargs) # supported for classmap with csv
    return reader
