"""Letter/index mappings of the first dataset we used (A01), and label helpers.

May be outdated. ``LETTER_TO_INDEX`` covers all 26 letters (A=0 ... Z=25), as in
Sign Language MNIST, while the landmarks model uses the 24-letter
``model_landmarks.LETTERS`` instead (no J or Z, so K is 9, not 10).

The other functions list labelled images from folders and drop the labels we
do not classify.
"""

import os
import pandas as pd

LETTER_TO_INDEX_MNIST = {
    "A": 0,
    "B": 1,
    "C": 2,
    "D": 3,
    "E": 4,
    "F": 5,
    "G": 6,
    "H": 7,
    "I": 8,
    "J": 9,
    "K": 10,
    "L": 11,
    "M": 12,
    "N": 13,
    "O": 14,
    "P": 15,
    "Q": 16,
    "R": 17,
    "S": 18,
    "T": 19,
    "U": 20,
    "V": 21,
    "W": 22,
    "X": 23,
    "Y": 24,
    "Z": 25,
}

INDEX_TO_LETTER_MNIST = {v: k for k, v in LETTER_TO_INDEX_MNIST.items()}


def get_labels_images(path: str):
    """List the images of a folder whose subfolders are labels.

    Files that are not in a subfolder, and images whose name starts with
    ``depth`` (depth maps), are skipped.

    Args:
        path: Folder with one subfolder per label (a, b, c, ...).

    Returns:
        A DataFrame with the columns ``labels`` (upper case) and ``images``
        (image paths).
    """

    # Assign empty lists to variables, labels (a to x) and images
    labels = []
    images = []

    # For each label in the path, folders are named a,b,c,...etc so they have
    #   the same names as our labels
    for label in os.listdir(path):

        # Skip everything that is not a directory, otherwise crash, s/o description.md :D
        if not os.path.isdir(os.path.join(path, label)):

            pass

        else:

            # For each image in each label folder
            for image in os.listdir(path + "/" + label):

                # Ignore depth images
                if image.startswith("depth"):

                    pass

                # Append labels and images to the empty variables, also transform
                #   label into uppercase
                # Note: need path of label on image
                else:
                    labels.append(label.upper())
                    images.append(path + "/" + label + "/" + image)

    return pd.DataFrame({"labels": labels, "images": images})


def sort_values_df(list_of_dfs: list):
    """Sort each DataFrame by its ``labels`` column, in place, and reset its index.

    Args:
        list_of_dfs: DataFrames from ``get_labels_images``.

    Returns:
        The same list, whose DataFrames are now sorted.
    """

    for df in list_of_dfs:

        df.sort_values("labels", inplace=True)
        df.reset_index(drop=True, inplace=True)

    return list_of_dfs


def drop_unwanted_df(df: pd.DataFrame):
    """Drop the rows whose label we do not classify: J, Z, ``_`` and digits.

    Args:
        df: DataFrame with a ``labels`` column, from ``get_labels_images``.

    Returns:
        A new DataFrame without those rows, with a fresh index.
    """

    numbers = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]

    df_cleaned = df[~(df.labels.isin(["J", "Z", "_"] + numbers))].reset_index(drop=True)

    return df_cleaned
