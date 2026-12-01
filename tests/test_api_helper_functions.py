"""Tests of ``handspell.api_helper_functions``, used by the ``/predict`` endpoints."""

import math
import os

import numpy as np
import pytest

from handspell.api_helper_functions import (
    load_asl_model,
    predict_letter,
    preprocess_and_predict_api,
)
from handspell.model_landmarks import LETTERS

from conftest import requires_models


class TestPredictLetter:
    """``predict_letter`` turns classifier scores into the API answer."""

    def test_picks_the_letter_with_the_highest_score(self):
        scores = np.full(len(LETTERS), 0.01)
        scores[LETTERS.index("K")] = 0.77

        result = predict_letter(scores)

        assert result["letter"] == "K"
        assert result["confidence"] == pytest.approx(0.77)

    @pytest.mark.parametrize("index", [0, len(LETTERS) - 1])
    def test_first_and_last_letters(self, index):
        scores = np.zeros(len(LETTERS))
        scores[index] = 1.0

        assert predict_letter(scores)["letter"] == LETTERS[index]

    def test_ties_go_to_the_first_letter(self):
        scores = np.full(len(LETTERS), 1 / len(LETTERS))

        assert predict_letter(scores)["letter"] == LETTERS[0]

    def test_result_is_json_serialisable(self):
        scores = np.linspace(0, 1, len(LETTERS), dtype=np.float32)

        result = predict_letter(scores)

        assert set(result) == {"letter", "confidence", "scores"}
        assert isinstance(result["letter"], str)
        assert type(result["confidence"]) is float  # not np.float32
        assert isinstance(result["scores"], list)
        assert result["scores"] == pytest.approx(scores.tolist())


@requires_models
class TestLoadAslModel:
    """``load_asl_model`` loads the classifier from ``ASL_MODEL_LANDMARKS_PATH``."""

    def test_default_path_is_the_environment_variable(self):
        model = load_asl_model()

        assert hasattr(model, "predict_proba")

    def test_predicts_one_probability_per_letter(self, asl_model):
        probas = asl_model.predict_proba(np.zeros((1, 63), dtype=np.float32))

        assert probas.shape == (1, len(LETTERS))
        assert probas.sum() == pytest.approx(1.0, abs=1e-5)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_asl_model(str(tmp_path / "missing.joblib"))

    def test_environment_variable_is_set(self):
        assert os.environ["ASL_MODEL_LANDMARKS_PATH"].endswith(".joblib")


@requires_models
class TestPreprocessAndPredictApi:
    """``preprocess_and_predict_api`` is what ``/predict`` returns."""

    def test_hand_image_gives_a_prediction(self, hand_image_path, hand_landmarker, asl_model):
        result = preprocess_and_predict_api(str(hand_image_path), hand_landmarker, asl_model)

        assert set(result) == {"letter", "confidence", "scores", "letters", "landmarks"}
        assert result["letter"] in LETTERS
        assert result["letters"] == list(LETTERS)
        assert len(result["scores"]) == len(LETTERS)
        assert math.fsum(result["scores"]) == pytest.approx(1.0, abs=1e-5)
        assert result["confidence"] == pytest.approx(max(result["scores"]))
        assert result["scores"][LETTERS.index(result["letter"])] == result["confidence"]

    def test_hand_image_returns_21_normalised_landmarks(
        self, hand_image_path, hand_landmarker, asl_model
    ):
        result = preprocess_and_predict_api(str(hand_image_path), hand_landmarker, asl_model)

        assert len(result["landmarks"]) == 21
        for landmark in result["landmarks"]:
            assert -0.1 <= landmark.x <= 1.1
            assert -0.1 <= landmark.y <= 1.1

    def test_accepts_a_path_object(self, hand_image_path, hand_landmarker, asl_model):
        result = preprocess_and_predict_api(hand_image_path, hand_landmarker, asl_model)

        assert result["letter"] in LETTERS

    def test_image_without_hand(self, blank_image_path, hand_landmarker, asl_model):
        result = preprocess_and_predict_api(str(blank_image_path), hand_landmarker, asl_model)

        assert result == {
            "letter": "NO HAND/SIGN",
            "confidence": None,
            "scores": [],
            "letters": list(LETTERS),
            "landmarks": [],
        }

    def test_non_finite_features_give_no_prediction(
        self, monkeypatch, hand_image_path, hand_landmarker, asl_model
    ):
        features = np.zeros(63, dtype=np.float32)
        features[5] = np.nan
        monkeypatch.setattr(
            "handspell.api_helper_functions.get_features",
            lambda *_: (features, ["landmarks"], None),
        )

        result = preprocess_and_predict_api(str(hand_image_path), hand_landmarker, asl_model)

        assert result["letter"] == "NO HAND/SIGN"
        assert result["landmarks"] == []
