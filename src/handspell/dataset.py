"""Merge raw datasets into one training dataset with a folder per letter.

Images are copied to ``<datasets_folder>/<dataset label>/<LETTER>/`` and renamed
``<original dataset>[__<user>]__<LETTER>__<file name>``, so the source dataset
and person of each image can be read back from its name (see
``model_landmarks_training.get_features_df``). Only the 24 supported letters
are kept.

Running this module builds ``data/dataset/D01_megadataset`` from the A03, A04,
B01 and B02 raw datasets. Paths are relative, so run it from the repository
root::

    python -m handspell.dataset
"""

from enum import Enum
import os
from shutil import copyfile
import re


class LabelMode(Enum):
    """Where to read an image's label from in a raw dataset."""

    #: The label is the name of the folder containing the image (``A/img.jpg``).
    FROM_SUBFOLDER = 1
    #: The label is the first character of the file name (``A123.jpg``).
    FROM_FILE_FIRST_LETTER = 2


LETTERS = list("ABCDEFGHIKLMNOPQRSTUVWXY")  # A–Y without J and Z
IMG_EXT = (".jpg", ".jpeg", ".png")


def add_image_to_dataset(image_path_src, letter, prefix, image_path_out):
    """Copy one image to ``<image_path_out>/<LETTER>/<prefix>__<LETTER>__<file name>``.

    Spaces in the file name become underscores. Nothing is copied if the
    letter is not supported (J, Z, digits...), the file is empty, or the
    destination already exists.

    Args:
        image_path_src: Path to the source image.
        letter: Label of the image, in upper or lower case.
        prefix: Source dataset (and user) prefix of the new file name.
        image_path_out: Root folder of the merged dataset.
    """
    letter = letter.upper()
    if letter not in LETTERS:
        return
    # Skip empty/corrupt files
    if os.path.getsize(image_path_src) == 0:
        return
    # Replace spaces with underscores
    image_name_clean = os.path.basename(image_path_src).replace(" ", "_")
    name = f"{prefix}__{letter}__{image_name_clean}"
    letter_folder_out = os.path.join(image_path_out, letter)
    dst = os.path.join(letter_folder_out, name)
    if not os.path.exists(dst):
        os.makedirs(letter_folder_out, exist_ok=True)
        os.symlink(os.path.abspath(image_path_src), dst)


def crawl_letter_dirs(root_path, prefix, out_path):
    """Copy the images of a folder whose subfolders are single letters (A, b, ...).

    Subfolders whose name is longer than one character are skipped.

    Args:
        root_path: Folder with one subfolder per letter.
        prefix: Prefix of the new file names, see ``add_image_to_dataset``.
        out_path: Root folder of the merged dataset.

    Returns:
        ``{prefix: number of images found}``. Images skipped by
        ``add_image_to_dataset`` are counted too.
    """

    counts = {}
    for d in sorted(os.listdir(root_path)):
        path = os.path.join(root_path, d)
        if os.path.isdir(path) and len(d) == 1:
            letter = d
            letter_folder = path
            print(f"Letter Folder: {letter_folder}")
            for f in os.listdir(path):
                if f.lower().endswith(IMG_EXT):
                    image_path = os.path.join(letter_folder, f)
                    add_image_to_dataset(image_path, letter, prefix, out_path)
                    counts[prefix] = counts.get(prefix, 0) + 1

    return counts


def crawl_flat_folder(in_path, prefix, out_path):
    """Copy the images of a flat folder whose file names are a letter then digits.

    For example ``A123.jpg``; other files are skipped.

    Args:
        in_path: Folder containing the images.
        prefix: Prefix of the new file names, see ``add_image_to_dataset``.
        out_path: Root folder of the merged dataset.

    Returns:
        ``{prefix: number of images found}``.
    """
    counts = {}
    for f in os.listdir(in_path):
        m = re.match(r"([A-Za-z])\d+", f)
        if m and f.lower().endswith(IMG_EXT):
            letter = m.group(1)
            image_path = os.path.join(in_path, f)
            add_image_to_dataset(image_path, letter, prefix, out_path)
            counts[prefix] = counts.get(prefix, 0) + 1
    return counts


def iter_user_folders(raw_data_folder_path: str):
    """Yield ``(user, folder path)`` for each subfolder, sorted by name.

    Used for raw datasets that hold one subfolder per person.
    """
    for user in sorted(os.listdir(raw_data_folder_path)):
        user_folder = os.path.join(raw_data_folder_path, user)
        if os.path.isdir(user_folder):
            print(f"User Folder: {user_folder}")
            yield user, user_folder


def create_or_add_to_dataset(
    original_data_label: str,
    dataset_label: str,
    raw_data_folder_path: str,
    *,
    datasets_folder="data/dataset",
    user_folders=False,
    label_mode=LabelMode.FROM_SUBFOLDER,
):
    """Copy the images of one raw dataset into a merged dataset.

    Args:
        original_data_label: Name of the raw dataset, used as file name prefix
            (e.g. ``"A03_kaggle_asl"``).
        dataset_label: Name of the merged dataset (e.g. ``"D01_megadataset"``).
        raw_data_folder_path: Folder containing the raw images.
        datasets_folder: Folder where the merged datasets live.
        user_folders: If True, ``raw_data_folder_path`` holds one subfolder per
            person, and the person is added to the file name prefix.
        label_mode: Where to read the labels from, see ``LabelMode``.

    Returns:
        ``{prefix: number of images found}``, with one prefix per person when
        ``user_folders`` is True.
    """
    out_folder = os.path.join(datasets_folder, dataset_label)
    print(f"Dataset folder: {out_folder}")
    os.makedirs(out_folder, exist_ok=True)

    crawl_function = (
        crawl_letter_dirs if (label_mode == LabelMode.FROM_SUBFOLDER) else crawl_flat_folder
    )

    data_prefix = f"{original_data_label}"
    counts = {}
    if user_folders:
        for user, user_folder in iter_user_folders(raw_data_folder_path):
            prefix = f"{data_prefix}__{user}"
            user_counts = crawl_function(user_folder, prefix, out_folder)
            counts = {**counts, **user_counts}
    else:
        counts = crawl_function(raw_data_folder_path, data_prefix, out_folder)

    return counts


def main():
    """Build ``data/dataset/D01_megadataset`` from the A03, A04, B01 and B02 raw datasets."""
    dataset_label = "D01_megadataset"

    # 1.
    raw_dataset_label = "A03_kaggle_asl"
    raw_dataset_root_folder = os.path.join("data", "raw_data", raw_dataset_label, "American")
    print(raw_dataset_label)
    create_or_add_to_dataset(
        dataset_label=dataset_label,
        original_data_label=raw_dataset_label,
        raw_data_folder_path=raw_dataset_root_folder,
    )

    # 2.
    raw_dataset_label = "A04_mandalay_aslhg"
    raw_dataset_root_folder = os.path.join(
        "data", "raw_data", raw_dataset_label, "ASL_HG_36000", "asl_dataset"
    )
    print(raw_dataset_label)
    create_or_add_to_dataset(
        dataset_label=dataset_label,
        original_data_label=raw_dataset_label,
        raw_data_folder_path=raw_dataset_root_folder,
    )

    # 3.
    raw_dataset_label = "B01_original_aslmnist"
    raw_dataset_root_folder = os.path.join("data", "raw_data", raw_dataset_label, "Dataset")
    print(raw_dataset_label)
    c = create_or_add_to_dataset(
        dataset_label=dataset_label,
        original_data_label=raw_dataset_label,
        raw_data_folder_path=raw_dataset_root_folder,
        user_folders=True,
        label_mode=LabelMode.FROM_FILE_FIRST_LETTER,
    )
    print(c)

    # 4.
    raw_dataset_label = "B02_aslyset"
    raw_dataset_root_folder = os.path.join(
        "data", "raw_data", raw_dataset_label, "ASLYset", "images"
    )
    print(raw_dataset_label)
    c = create_or_add_to_dataset(
        dataset_label=dataset_label,
        original_data_label=raw_dataset_label,
        raw_data_folder_path=raw_dataset_root_folder,
        user_folders=True,
    )
    print(c)
    print()


if __name__ == "__main__":
    main()
