"""Functions used by the FastAPI api/main.py to perform ASL classification and
support HandspellFE streamlit frontend.
"""

import os
import numpy as np
import joblib
from xgboost.sklearn import XGBClassifier as sklearnXGBClassifier

from handspell.model_landmarks import LETTERS, PythonHandLandmarker, get_features


ASL_MODEL = os.environ["ASL_MODEL_LANDMARKS_PATH"]


def load_asl_model(model_path: str = ASL_MODEL):
    """Load previously trained and saved ASL classification model using joblib."""
    model = joblib.load(model_path)
    return model


def predict_letter(scores: np.ndarray) -> dict:
    """Get ASL model scores for each of the labels as well as letter with
    highest score."""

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
    """Predicts an ASL letter (not J or Z) from an image filepath.
    Accepts jpg, png or jpeg files of any size.
    Expects 'keras' model.

    Returns:
     - Dictionary with the most probable letter and its probability
     - Array with the probabilities for each of the letters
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
