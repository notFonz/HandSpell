"""Explore the raw datasets and save their properties.

For each raw dataset in ``data/raw_data/<dataset label>/``, the ``*_data_infos``
functions list every image with its label, size, number of channels and, when
known, the person who signed it. The result is saved as ``dataset_infos.csv``
next to the dataset, and ``print_dataset_infos`` summarises it for the dataset
README.

Paths are relative, so run this from the repository root::

    python -m handspell.data_exploration
"""

import os
from typing import Dict
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# tensorflow.keras is a lazy alias that works at runtime but pylint cannot resolve.
from tensorflow.keras.utils import save_img  # pylint: disable=import-error,no-name-in-module

from handspell.utils import INDEX_TO_LETTER_MNIST
from handspell.dataset import IMG_EXT, LabelMode
from handspell.image_handling import open_image_from_path


def get_image_size_and_channels(image_path: str) -> Dict:
    """Get the size and number of channels of an image.

    Args:
        image_path: Path to the image.

    Returns:
        A dict with the keys ``height``, ``width`` and ``channels``.
    """
    _, _, image_props = open_image_from_path(image_path)
    return image_props


def print_dataset_infos(infos_df: pd.DataFrame):
    """Print a summary of a dataset, to paste in the dataset README.

    Prints the number of images, labels and people, and the range of image
    sizes and channels.

    Args:
        infos_df: Image infos of one dataset, as built by ``crawl_dataset``.
            Needs the columns ``dataset``, ``label``, ``width``, ``height`` and
            ``channels``; ``user`` is optional.
    """
    n_images = infos_df.shape[0]
    if "user" in infos_df.columns and (~infos_df["user"].isna()).sum() > 0:
        n_people = infos_df["user"].nunique()
    else:
        n_people = None
    min_width = infos_df["width"].min()
    max_width = infos_df["width"].max()
    min_height = infos_df["height"].min()
    max_height = infos_df["height"].max()
    min_channels = infos_df["channels"].min()
    max_channels = infos_df["channels"].min()

    labels = list(infos_df["label"].unique())
    n_labels = len(labels)

    print(f"Dataset: {infos_df["dataset"].values[0]}")
    print(f"- {n_images} images")
    print(f"- {n_labels} labels ({sorted(labels)})")
    if n_people is not None:
        print(f"- {n_people} different people")
    if (min_width == max_width) and (min_height == max_height):
        print(f"- images {min_width}x{min_height} pixels")
    else:
        print(f"- images ranging from {min_width} to {max_width} in pixel width")
        print(f"- images from {min_height} to {max_height} in pixel height")
    if min_channels == max_channels:
        if min_channels > 1:
            print(f"- All color images ({min_channels} channels)")
        else:
            print(f"- All greyscale images ({min_channels} channel)")
    else:
        print(f"- Images ranging from {min_channels} to {max_channels} channels")


########################################
#                                      #
#      A01 DATASET FUNCTIONS           #
#                                      #
########################################

# A01 (Kaggle Sign Language MNIST) stores images as CSV rows of 784 pixel
# values, so its images are first written to files, one folder per letter.

A01_LABEL = "A01_kaggle_aslmnist"
A01_IMAGE_PATH = "data/raw_data/{dataset_label}/images/{letter}/"
A01_IMAGE_NAME = "{train_or_test}__{letter}__{number}.jpg"


def get_image_from_row_a01(row: pd.Series, plot: bool = True):
    """Rebuild a 28x28 greyscale image from one row of the A01 CSV files.

    Args:
        row: A row of ``sign_mnist_train.csv`` or ``sign_mnist_test.csv``.
        plot: If True, also show the image with matplotlib.

    Returns:
        An int array of shape ``(28, 28, 1)``.
    """
    letter = row["label"]
    img_2828 = np.array(row.values, dtype=int).reshape((28, 28, 1))
    if plot:
        plt.imshow(img_2828, cmap="gray")
        plt.title(letter)
    return img_2828


def save_as_images_a01(dataset_label: str = A01_LABEL):
    """Save every A01 sample as a ``.jpg`` in a folder per letter.

    Images are written to ``A01_IMAGE_PATH`` and named with ``A01_IMAGE_NAME``.

    Args:
        dataset_label: Folder name of the dataset in ``data/raw_data``.

    Returns:
        A tuple ``(train_samples, test_samples)``: two lists of dicts with the
        keys ``label``, ``image_name`` and ``image_path``.
    """
    train_df = pd.read_csv(f"data/raw_data/{dataset_label}/sign_mnist_train.csv")
    train_samples = []
    for i, r in train_df.iterrows():
        letter = INDEX_TO_LETTER_MNIST[r["label"]]
        img_2828 = get_image_from_row_a01(r, plot=False)

        letter_folder = A01_IMAGE_PATH.format(dataset_label=dataset_label, letter=letter)

        os.makedirs(letter_folder, exist_ok=True)
        image_name = A01_IMAGE_NAME.format(train_or_test="train", letter=letter, number=i)
        image_path = os.path.join(letter_folder, image_name)
        save_img(image_path, img_2828, quality=100)

        train_samples += [{"label": letter, "image_name": image_name, "image_path": image_path}]

    test_df = pd.read_csv(f"data/raw_data/{dataset_label}/sign_mnist_test.csv")
    test_samples = []
    for i, r in test_df.iterrows():
        letter = INDEX_TO_LETTER_MNIST[r["label"]]
        img_2828 = get_image_from_row_a01(r, plot=False)

        letter_folder = A01_IMAGE_PATH.format(
            dataset_label=dataset_label, label=r["label"], letter=letter
        )

        os.makedirs(letter_folder, exist_ok=True)
        image_name = A01_IMAGE_NAME.format(train_or_test="test", letter=letter, number=i)
        image_path = os.path.join(letter_folder, image_name)
        save_img(image_path, img_2828, quality=100)

        test_samples += [{"label": letter, "image_name": image_name, "image_path": image_path}]

    return train_samples, test_samples


def get_a01_dataset_infos(dataset_label: str = A01_LABEL, save: bool = True):
    """Save the A01 images to files and list their properties.

    Args:
        dataset_label: Folder name of the dataset in ``data/raw_data``.
        save: If True, save the infos to ``<dataset path>/dataset_infos.csv``.

    Returns:
        A tuple ``(infos_df, dataset_path)``. ``infos_df`` has one row per
        image with the columns ``label``, ``image_name``, ``image_path``,
        ``test`` (True for the test split), ``dataset``, ``width``, ``height``,
        ``channels``, ``hand_cropped`` and ``preprocessed``.
    """
    dataset_path = "data/raw_data/" + dataset_label

    train_samples, test_samples = save_as_images_a01()

    train_infos_df = pd.DataFrame(train_samples)
    train_infos_df["test"] = False

    test_infos_df = pd.DataFrame(test_samples)
    test_infos_df["test"] = True

    dataset_infos_df = pd.concat([train_infos_df, test_infos_df])
    dataset_infos_df["dataset"] = A01_LABEL
    dataset_infos_df["width"] = 28
    dataset_infos_df["height"] = 28
    dataset_infos_df["channels"] = 1
    dataset_infos_df["hand_cropped"] = True
    dataset_infos_df["preprocessed"] = True

    if save is True:
        dataset_infos_df.to_csv(f"{dataset_path}/dataset_infos.csv")

    return dataset_infos_df, dataset_path


########################################
#                                      #
#      OTHER DATASET FUNCTIONS         #
#                                      #
########################################


def crawl_letter_dirs(root_path: str, add_infos: dict = None):
    """List the images of a folder whose subfolders are labels (A, b, ...).

    Args:
        root_path: Folder with one subfolder per label.
        add_infos: Extra columns added to every image, e.g. the dataset name.

    Returns:
        A list of dicts, one per image, with the ``add_infos`` keys plus
        ``label`` (upper case), ``image_name``, ``height``, ``width``,
        ``channels`` and ``image_path``.
    """

    if add_infos is None:
        add_infos = {}

    infos = []
    for d in sorted(os.listdir(root_path)):
        path = os.path.join(root_path, d)

        if os.path.isdir(path):
            label = d
            label_folder = path
            print(f"Sub-Folder: {label_folder}")
            for f in os.listdir(path):
                if f.lower().endswith(IMG_EXT):
                    image_path = os.path.join(label_folder, f)

                    # Get and save image information
                    img_props = get_image_size_and_channels(image_path)

                    image_infos = {
                        **add_infos,
                        "label": label.upper(),
                        "image_name": f,
                        **img_props,
                        "image_path": image_path,
                    }

                    infos += [image_infos]

    return infos


def crawl_flat_folder(root_path: str, add_infos: dict = None):
    """List the images of a flat folder, where a file's first character is its label.

    For example ``A_948.png`` or ``b_copy1.jpg``. Hidden files are skipped.

    Args:
        root_path: Folder containing the images.
        add_infos: Extra columns added to every image, e.g. the dataset name.

    Returns:
        A list of dicts, one per image, with the same keys as
        ``crawl_letter_dirs``.
    """

    if add_infos is None:
        add_infos = {}

    # Label is first character of the file name
    infos = []
    for f in os.listdir(root_path):

        if f.lower().endswith(IMG_EXT) and f[0] != ".":
            label = f[0]
            image_path = os.path.join(root_path, f)

            # Get and save image information
            img_props = get_image_size_and_channels(image_path)

            image_infos = {
                **add_infos,
                "label": label.upper(),
                "image_name": f,
                **img_props,
                "image_path": image_path,
            }

            infos += [image_infos]

    return infos


def crawl_dataset(
    original_data_label: str,
    raw_data_folder_path: str,
    user_folders: bool = False,
    *,
    label_mode: LabelMode = LabelMode.FROM_SUBFOLDER,
    save_path: str = "",
    add_infos: dict = None,
) -> pd.DataFrame:
    """List every image of a raw dataset with its label and properties.

    Args:
        original_data_label: Name of the dataset, saved in the ``dataset``
            column (e.g. ``"A02_kaggle_ahmedkhanak"``).
        raw_data_folder_path: Folder containing the images.
        user_folders: If True, ``raw_data_folder_path`` holds one subfolder per
            person, and the subfolder name is saved in the ``user`` column.
        label_mode: Where the label comes from: the name of the image's folder
            (``FROM_SUBFOLDER``) or the first character of the file name
            (``FROM_FILE_FIRST_LETTER``).
        save_path: If not empty, save the result to
            ``<save_path>/dataset_infos.csv``.
        add_infos: Extra columns added to every image, e.g.
            ``{"hand_cropped": True}``.

    Returns:
        A DataFrame with one row per image; see ``crawl_letter_dirs`` for the
        columns.
    """
    if add_infos is None:
        add_infos = {}

    print(f"Dataset folder: {raw_data_folder_path}")

    crawl_function = (
        crawl_letter_dirs if (label_mode == LabelMode.FROM_SUBFOLDER) else crawl_flat_folder
    )

    base_infos = {"dataset": original_data_label, **add_infos}

    infos = []
    if user_folders:
        for user in sorted(os.listdir(raw_data_folder_path)):
            path = os.path.join(raw_data_folder_path, user)
            if os.path.isdir(path):
                user_folder = path
                print(f"User Folder: {user_folder}")
                user_infos = {**base_infos, "user": user}
                image_infos = crawl_function(root_path=user_folder, add_infos=user_infos)

                infos += image_infos
    else:
        infos += crawl_function(root_path=raw_data_folder_path, add_infos=base_infos)

    infos = pd.DataFrame(infos)

    if save_path:
        save_path = os.path.join(save_path, "dataset_infos.csv")
        print(f"Dataset {original_data_label} infos saved to {save_path}")
        infos.to_csv(save_path)

    return infos


# One function per raw dataset: each knows its folder layout and saves
# data/raw_data/<dataset label>/dataset_infos.csv.


def a01_data_infos() -> pd.DataFrame:
    """A01 Kaggle Sign Language MNIST: 28x28 greyscale images stored in CSV files.

    Returns:
        The ``(infos_df, dataset_path)`` tuple of ``get_a01_dataset_infos``.
    """
    raw_dataset_label = "A01_kaggle_aslmnist"
    print(raw_dataset_label)
    infos_df = get_a01_dataset_infos(dataset_label=raw_dataset_label, save=True)
    return infos_df


def a02_data_infos() -> pd.DataFrame:
    """A02 Kaggle (ahmedkhanak): cropped hands, one subfolder per label."""
    raw_dataset_label = "A02_kaggle_ahmedkhanak"
    raw_dataset_root_folder = os.path.join(
        "data", "raw_data", raw_dataset_label, "Gesture Image Data"
    )
    dataset_infos_path = os.path.join("data", "raw_data", raw_dataset_label)
    print(raw_dataset_label)
    infos_df = crawl_dataset(
        original_data_label=raw_dataset_label,
        raw_data_folder_path=raw_dataset_root_folder,
        user_folders=False,
        label_mode=LabelMode.FROM_SUBFOLDER,
        save_path=dataset_infos_path,
        add_infos={"hand_cropped": True, "preprocessed": False},
    )
    return infos_df


def a03_data_infos() -> pd.DataFrame:
    """A03 Kaggle ASL: one subfolder per label in ``American/``."""
    raw_dataset_label = "A03_kaggle_asl"
    raw_dataset_root_folder = os.path.join("data", "raw_data", raw_dataset_label, "American")
    dataset_infos_path = os.path.join("data", "raw_data", raw_dataset_label)
    print(raw_dataset_label)
    infos_df = crawl_dataset(
        original_data_label=raw_dataset_label,
        raw_data_folder_path=raw_dataset_root_folder,
        user_folders=False,
        label_mode=LabelMode.FROM_SUBFOLDER,
        save_path=dataset_infos_path,
    )
    return infos_df


def a04_data_infos() -> pd.DataFrame:
    """A04 Mandalay ASL-HG: cropped hands, one subfolder per label.

    The person is the part of the file name before the first ``_``.
    """
    raw_dataset_label = "A04_mandalay_aslhg"
    raw_dataset_root_folder = os.path.join(
        "data", "raw_data", raw_dataset_label, "ASL_HG_36000", "asl_dataset"
    )
    dataset_infos_path = os.path.join("data", "raw_data", raw_dataset_label)
    print(raw_dataset_label)
    infos_df = crawl_dataset(
        original_data_label=raw_dataset_label,
        raw_data_folder_path=raw_dataset_root_folder,
        user_folders=False,
        label_mode=LabelMode.FROM_SUBFOLDER,
        save_path=dataset_infos_path,
        add_infos={"hand_cropped": True, "preprocessed": False},
    )
    # Add user infos from image name
    infos_df["user"] = infos_df["image_name"].apply(lambda x: x.split("_")[0])
    infos_df.to_csv(os.path.join(dataset_infos_path, "dataset_infos.csv"))
    return infos_df


def b01_data_infos() -> pd.DataFrame:
    """B01 original ASL MNIST: one folder per person, label is the file's first letter."""
    raw_dataset_label = "B01_original_aslmnist"
    raw_dataset_root_folder = os.path.join("data", "raw_data", raw_dataset_label, "Dataset")
    print(raw_dataset_label)
    infos_df = crawl_dataset(
        original_data_label=raw_dataset_label,
        raw_data_folder_path=raw_dataset_root_folder,
        user_folders=True,
        label_mode=LabelMode.FROM_FILE_FIRST_LETTER,
        save_path=os.path.join("data", "raw_data", raw_dataset_label),
    )
    return infos_df


def b02_data_infos() -> pd.DataFrame:
    """B02 ASLYset: one folder per person, then one subfolder per label."""
    raw_dataset_label = "B02_aslyset"
    raw_dataset_root_folder = os.path.join(
        "data", "raw_data", raw_dataset_label, "ASLYset", "images"
    )
    print(raw_dataset_label)
    infos_df = crawl_dataset(
        original_data_label=raw_dataset_label,
        raw_data_folder_path=raw_dataset_root_folder,
        user_folders=True,
        label_mode=LabelMode.FROM_SUBFOLDER,
        save_path=os.path.join("data", "raw_data", raw_dataset_label),
    )
    return infos_df


if __name__ == "__main__":

    a01_data_infos()

    a02_data_infos()

    a03_data_infos()

    a04_data_infos()

    b01_data_infos()

    b02_data_infos()
