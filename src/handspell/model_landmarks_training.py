"""Extract landmark features for a whole dataset, to train the letter classifier.

``find_images`` lists the images of a dataset with a folder per letter,
``extract_features`` runs MediaPipe on each, and ``get_features_df`` builds a
DataFrame with the features and the image metadata, ready for training.

Running this module saves the features of ``data/dataset/D01_megadataset`` to
``data/preprocessed/``. Paths are relative, so run it from the repository root::

    python -m handspell.model_landmarks_training
"""

from pathlib import Path
import numpy as np
from mediapipe import Image as mpImage
import pandas as pd
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score

from handspell.model_landmarks import (
    HAND_MODEL,
    create_landmarker,
    get_features,
    LABEL_MAP,
    INV_LABEL_MAP,
)

DATA_DIR = "../data/dataset/D01_megadataset"


def find_images(root: str = DATA_DIR):
    """List the images of a dataset and their labels.

    Searches ``root`` recursively for jpg, jpeg and png files. An image's label
    is the name of its folder, if that is one of the 24 supported letters;
    other images are skipped.

    Args:
        root: Dataset folder, with one subfolder per letter.

    Returns:
        A tuple ``(paths, labels)``: a sorted list of ``Path`` and an int64
        array of label indices (see ``LABEL_MAP``).

    Raises:
        FileNotFoundError: If ``root`` is not a folder.
        ValueError: If no image was found in a letter folder.
    """
    root = Path(root)

    if not root.is_dir():
        raise FileNotFoundError(root)

    paths, labels = [], []

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue

        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        letter = path.parent.name.upper()

        if letter in LABEL_MAP:
            paths.append(path)
            labels.append(LABEL_MAP[letter])

    if not paths:
        raise ValueError(f"No images in supported letter folders: {root}")

    return paths, np.array(labels, dtype=np.int64)


def extract_features(paths, hand_model_path=HAND_MODEL):
    """Compute the 63 landmark features of each image, with a progress bar.

    Args:
        paths: Image paths, e.g. from ``find_images``.
        hand_model_path: Path to the MediaPipe ``.task`` model.

    Returns:
        A tuple ``(features, failures)``:

        - ``features``: float32 array of shape ``(len(paths), 63)``, in the
          same order as ``paths``. Rows of images without a usable hand are
          NaN.
        - ``failures``: list of ``(path, reason)`` for those images.
    """
    # NaN rows preserve failures in their original positions.
    features = np.full((len(paths), 63), np.nan, dtype=np.float32)
    failures = []

    with create_landmarker(hand_model_path=hand_model_path) as landmarker:
        for index, path in enumerate(tqdm(paths)):
            try:
                vector, _, _ = get_features(str(path), landmarker)

                if vector is None:
                    failures.append((str(path), "No usable hand landmarks"))
                else:
                    features[index] = vector

            except (OSError, ValueError, RuntimeError) as error:
                failures.append((str(path), str(error)))

    return features, failures


def get_features_df(features, labels, paths):
    """Combine features, labels and image metadata in one DataFrame.

    The source dataset and person are read from the file names written by
    ``dataset.add_image_to_dataset``
    (``<dataset>[__<user>]__<LETTER>__<file name>``).

    Args:
        features: Array of shape ``(n, 63)``, from ``extract_features``.
        labels: Array of ``n`` label indices, from ``find_images``.
        paths: The ``n`` image paths, from ``find_images``.

    Returns:
        A DataFrame with one row per image: the 63 feature columns, then
        ``letter_index``, ``dataset``, ``user`` (empty if unknown),
        ``image_path``, ``no_hand``, ``letter``, ``had_user``,
        ``image_shape``, ``image_width`` and ``image_height``.
    """
    features_df = pd.DataFrame(features)

    dataset_labels = []
    users = []
    for p in paths:
        splits = p.name.split("__")
        dataset_labels += [splits[0]]
        if len(splits) > 2:
            users += [splits[1]]
        else:
            users += [""]

    # Add label
    features_df["letter_index"] = labels

    # Add Dataset label
    features_df["dataset"] = dataset_labels

    # Add User/Person
    features_df["user"] = users

    # Add image path
    features_df["image_path"] = [str(p) for p in paths]

    # No hand detected
    features_df["no_hand"] = features_df.iloc[:, 0].isna()

    # Letter
    features_df["letter"] = features_df["letter_index"].replace(INV_LABEL_MAP)

    # Dataset had users
    features_df["had_user"] = ~features_df["user"].isna()

    # Image size
    features_df["image_shape"] = features_df["image_path"].apply(
        lambda x: mpImage.create_from_file(x).numpy_view().shape
    )
    features_df["image_width"] = features_df["image_shape"].apply(lambda x: x[0])
    features_df["image_height"] = features_df["image_shape"].apply(lambda x: x[1])

    return features_df


def evaluate_pipeline(classifier, features, labels, name):
    """Predict the letters of a set of images and print the accuracy.

    Images without a usable hand get the prediction -1, which always counts as
    wrong in the overall accuracy.

    Args:
        classifier: Trained classifier with a ``predict`` method.
        features: Array of shape ``(n, 63)``; NaN rows have no usable hand.
        labels: Array of ``n`` true label indices.
        name: Title printed above the results, e.g. ``"Test"``.

    Returns:
        Int64 array of ``n`` predicted label indices (-1 for no hand).
    """
    usable = np.isfinite(features).all(axis=1)

    # -1 means no prediction; always incorrect for our letter labels.
    predictions = np.full(len(labels), -1, dtype=np.int64)

    if usable.any():
        predictions[usable] = classifier.predict(features[usable]).astype(np.int64)

    print(f"\n{name}")
    print(f"Images: {len(labels)}")
    print(f"Usable hand detection: {usable.mean():.2%}")
    print(f"Overall accuracy: {(predictions == labels).mean():.2%}")

    if usable.any():
        accuracy = accuracy_score(labels[usable], predictions[usable])
        print(f"Accuracy on detected hands: {accuracy:.2%}")

    return predictions


def main():
    """Extract the D01 megadataset's features and save them as a CSV."""
    image_paths, image_labels = find_images("data/dataset/D01_megadataset")

    image_features, _ = extract_features(image_paths)

    df = get_features_df(image_features, image_labels, image_paths)

    df.to_csv("data/preprocessed/handlandmarks_d01megadataset.csv")


if __name__ == "__main__":
    # Extract the D01 megadataset's features and save them as a CSV.

    landmarker = create_landmarker(
        hand_model_path="models/hand_landmarker_latest.task",
        min_hand_detection_confidence=0.1,
        min_hand_presence_confidence=0.4,
    )

    paths, labels = find_images("data/dataset/D01_megadataset")

    features, failures = extract_features(paths)

    features_df = get_features_df(features, labels, paths)

    features_df.to_csv("data/preprocessed/handlandmarks_d01megadataset_01_04.csv")
