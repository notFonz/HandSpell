"""Turn a hand photo into 63 landmark features with MediaPipe.

MediaPipe's HandLandmarker finds 21 points on the hand (wrist, knuckles,
fingertips...). ``get_features`` makes their coordinates independent of where
the hand is in the image and how big it is, so a classifier (XGBoost in the
API) can predict the letter from them.

Constants:
    LETTERS: the 24 supported letters (A to Y, without J). A label is an index
        into this string.
    LABEL_MAP / INV_LABEL_MAP: letter to index, and index to letter.
    HAND_CONNECTIONS: pairs of landmark indices to draw the hand skeleton.

Environment variables:
    HAND_LANDMARKER_PATH: path to the MediaPipe ``hand_landmarker.task`` model.
        Read at import time, so it must be set before importing.
"""

import os
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
from mediapipe import Image as mpImage
from mediapipe import tasks
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarker as PythonHandLandmarker

(0.1, 0.4)

LETTERS = "ABCDEFGHIKLMNOPQRSTUVWXY"
LABEL_MAP = {letter: index for index, letter in enumerate(LETTERS)}
INV_LABEL_MAP = {index: letter for index, letter in enumerate(LETTERS)}

HAND_MODEL = os.environ["HAND_LANDMARKER_PATH"]

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/"
    "hand_landmarker.task"
)


HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),  # thumb
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),  # index
    (9, 10),
    (10, 11),
    (11, 12),  # middle
    (13, 14),
    (14, 15),
    (15, 16),  # ring
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),  # pinky
    (5, 9),
    (9, 13),
    (13, 17),  # palm
]


def create_landmarker(
    hand_model_path: str = HAND_MODEL,
    num_hands: int = 1,
    min_hand_detection_confidence: float = 0.5,
    min_hand_presence_confidence: float = 0.5,
    running_mode: tasks.vision.RunningMode = tasks.vision.RunningMode.IMAGE,
    download_if_needed: bool = True,
) -> PythonHandLandmarker:
    """Create a MediaPipe HandLandmarker.

    The landmarker first detects the palm and, if one is found, the
    coordinates of 21 hand landmarks. It can be used as a context manager.

    Args:
        hand_model_path: Path to the ``.task`` model. Defaults to
            ``HAND_LANDMARKER_PATH``.
        num_hands: Maximum number of hands to detect.
        min_hand_detection_confidence: Minimum palm detection score (0-1).
        min_hand_presence_confidence: Minimum hand presence score (0-1).
            Lower values find more hands, but also more false ones.
        running_mode: MediaPipe running mode; ``IMAGE`` for single photos.
        download_if_needed: If True and the model file is missing, download it
            from ``MODEL_URL``.

    Returns:
        The MediaPipe ``HandLandmarker``.
    """

    if download_if_needed:
        if not Path(hand_model_path).exists():
            urlretrieve(MODEL_URL, hand_model_path)

        print("MediaPipe model:", hand_model_path)

    # Configure MediaPipe HandLandmarker
    options = tasks.vision.HandLandmarkerOptions(
        base_options=tasks.BaseOptions(model_asset_path=hand_model_path),
        running_mode=running_mode,
        num_hands=num_hands,
        min_hand_detection_confidence=min_hand_detection_confidence,
        min_hand_presence_confidence=min_hand_presence_confidence,
    )

    return tasks.vision.HandLandmarker.create_from_options(options)


def get_features(image_path: str, landmarker: PythonHandLandmarker):
    """Detect the hand in an image and compute its 63 landmark features.

    The 21 landmarks of the first hand found are converted to pixels, moved
    so the wrist is at the origin, and divided by the distance between the
    wrist and the middle finger knuckle (landmark 9). The features therefore
    do not depend on the position or size of the hand in the image.

    Args:
        image_path: Path to the image.
        landmarker: MediaPipe hand landmarker, see ``create_landmarker``.

    Returns:
        A tuple ``(features, landmarks, rgb_image)``:

        - ``features``: float32 array of 63 values (21 points x (x, y, z)).
        - ``landmarks``: the raw MediaPipe landmarks, with x and y between 0
          and 1, e.g. for ``plot_landmarks``.
        - ``rgb_image``: the image as an array.

        ``(None, None, None)`` if no hand was found, or if the hand is too
        small to normalise.
    """

    image = mpImage.create_from_file(image_path)
    rgb_image = image.numpy_view()

    result = landmarker.detect(image)

    if not result.hand_landmarks:
        return None, None, None

    points = np.array(
        [[point.x, point.y, point.z] for point in result.hand_landmarks[0]],
        dtype=np.float32,
    )

    # Express coordinates in consistent units.
    height, width = rgb_image.shape[:2]
    points *= np.array([width, height, width], dtype=np.float32)

    # Wrist becomes the origin.
    relative = points - points[0]

    # Normalize by wrist-to-middle-finger-knuckle distance.
    scale = np.linalg.norm(relative[9])

    if scale < 1e-6:
        return None, None, None

    features = (relative / scale).reshape(-1)

    # 21 points × 3 coordinates = 63 features.
    return features, result.hand_landmarks[0], rgb_image


def plot_landmarks(rgb_image: np.array, landmarks: list) -> plt.figure:
    """Draw the hand skeleton over the image.

    Args:
        rgb_image: The image, as returned by ``get_features``.
        landmarks: The 21 MediaPipe landmarks, as returned by ``get_features``.

    Returns:
        The matplotlib figure.
    """
    img = rgb_image
    h, w = img.shape[:2]

    f, ax = plt.subplots()
    ax.imshow(img)
    hand = landmarks

    xs = [lm.x * w for lm in hand]
    ys = [lm.y * h for lm in hand]

    for a, b in HAND_CONNECTIONS:
        ax.plot([xs[a], xs[b]], [ys[a], ys[b]], color="white", linewidth=2)
    ax.scatter(xs, ys, s=20, c="cyan", zorder=3)

    ax.set_axis_off()
    return f
