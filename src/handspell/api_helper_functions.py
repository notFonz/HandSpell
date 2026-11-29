"""Functions used by the FastAPI app (``api/main.py``) to classify ASL letters.

The API answers the HandspellFE Streamlit frontend. Classification has two
steps: MediaPipe finds the 21 hand landmarks in the image, then an XGBoost
classifier predicts the letter from the normalised landmark coordinates.

Environment variables:
    ASL_MODEL_LANDMARKS_PATH: path to the trained letter classifier saved with
        joblib. Read at import time, so it must be set before importing.
"""

import os
import numpy as np
import joblib
from xgboost.sklearn import XGBClassifier as sklearnXGBClassifier

from handspell.model_landmarks import LETTERS, PythonHandLandmarker, get_features

ASL_MODEL = os.environ["ASL_MODEL_LANDMARKS_PATH"]


def load_asl_model(model_path: str = ASL_MODEL):
    """Load the trained ASL letter classifier saved with joblib.

    Args:
        model_path: Path to the joblib file. Defaults to
            ``ASL_MODEL_LANDMARKS_PATH``.

    Returns:
        The classifier (an XGBoost ``XGBClassifier``), ready for ``predict_proba``.
    """
    model = joblib.load(model_path)
    return model


def predict_letter(scores: np.ndarray) -> dict:
    """Turn the classifier's scores into a prediction.

    Args:
        scores: One probability per letter, in the order of ``LETTERS``.

    Returns:
        A dict with:

        - ``letter`` (str): the letter with the highest score.
        - ``confidence`` (float): the score of that letter.
        - ``scores`` (list[float]): all scores, as a JSON-serialisable list.
    """

    predicted_idx = int(np.argmax(scores))

    return {
        "letter": LETTERS[predicted_idx],
        "confidence": float(scores[predicted_idx]),
        "scores": scores.tolist(),
    }


def preprocess_and_predict_api(
    image_path: str,
    hand_landmarker_model: PythonHandLandmarker,
    letter_classification_model: sklearnXGBClassifier,
) -> dict:
    """Predict an ASL letter (not J or Z) from an image file.

    Accepts jpg, jpeg or png files of any size.

    Args:
        image_path: Path to the image.
        hand_landmarker_model: MediaPipe hand landmarker, see
            ``model_landmarks.create_landmarker``.
        letter_classification_model: Trained XGBoost classifier, see
            ``load_asl_model``.

    Returns:
        A dict with:

        - ``letter`` (str): the predicted letter, or ``"NO HAND/SIGN"`` when no
          usable hand was found.
        - ``confidence`` (float | None): probability of the predicted letter.
        - ``scores`` (list[float]): probability of each letter, in the order of
          ``letters``. Empty when no hand was found.
        - ``letters`` (list[str]): the 24 supported letters.
        - ``landmarks``: the 21 MediaPipe landmarks (normalised x, y, z), to
          draw the hand in the frontend. Empty when no hand was found.
    """
    default_result = {
        "letter": "NO HAND/SIGN",
        "confidence": None,
        "scores": [],
        "letters": list(LETTERS),
        "landmarks": [],
    }

    features, landmarks, _ = get_features(str(image_path), hand_landmarker_model)
    if features is None:
        return default_result

    reshaped_features = np.expand_dims(features, 0)
    usable = np.isfinite(reshaped_features).all()
    if not usable:
        return default_result

    probas = letter_classification_model.predict_proba(reshaped_features)[0]
    r = predict_letter(probas)

    return {**r, "letters": list(LETTERS), "landmarks": landmarks}
