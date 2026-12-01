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

from conftest import REFERENCE_IMAGES_DIR, requires_models

# Reference images the current model classifies wrongly: their tests are expected to fail.
# Update this list when the model changes (pytest reports XPASS for letters now correct).
MISCLASSIFIED_REFERENCE_LETTERS = set("ACDKLMNOPQTUVWY")


class TestPredictLetter:
    """``predict_letter`` turns classifier scores into the API answer."""

    def test_picks_the_letter_with_the_highest_score(self):
        """The letter returned is the one with the highest score, with that score."""
        scores = np.full(len(LETTERS), 0.01)
        scores[LETTERS.index("K")] = 0.77

        result = predict_letter(scores)

        assert result["letter"] == "K"
        assert result["confidence"] == pytest.approx(0.77)

    def test_first_letter(self, index=0):
        """Scores map to letters in ``LETTERS`` order, at both ends of the list.
        This one tests for the first label."""
        scores = np.zeros(len(LETTERS))
        scores[index] = 1.0

        assert predict_letter(scores)["letter"] == "A"

    def test_last_letter(self, index=-1):
        """Scores map to letters in ``LETTERS`` order, at both ends of the list.
        This one tests for the last label."""
        scores = np.zeros(len(LETTERS))
        scores[index] = 1.0

        assert predict_letter(scores)["letter"] == "Y"

    def test_ties_go_to_the_first_letter(self):
        """When all scores are equal, the first letter (A) wins, like ``np.argmax``."""
        scores = np.full(len(LETTERS), 1 / len(LETTERS))

        assert predict_letter(scores)["letter"] == LETTERS[0]

    def test_result_is_json_serialisable(self):
        """The result holds plain Python types, so FastAPI can return it as JSON."""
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

    def test_environment_variable_is_set(self):
        """``ASL_MODEL_LANDMARKS_PATH`` points to a joblib file."""
        assert os.environ["ASL_MODEL_LANDMARKS_PATH"].endswith(".joblib")

    def test_missing_file_raises(self, tmp_path):
        """A wrong model path fails loudly instead of returning nothing."""
        with pytest.raises(FileNotFoundError):
            load_asl_model(str(tmp_path / "missing.joblib"))

    def test_default_path_is_the_environment_variable(self):
        """Without arguments, the model at ``ASL_MODEL_LANDMARKS_PATH`` is loaded."""
        model = load_asl_model()

        assert hasattr(model, "predict_proba")

    def test_predicts_one_probability_per_letter(self, asl_model):
        """The model takes 63 features and returns 24 probabilities summing to 1."""
        probas = asl_model.predict_proba(np.zeros((1, 63), dtype=np.float32))

        assert probas.shape == (1, len(LETTERS))
        assert probas.sum() == pytest.approx(1.0, abs=1e-5)


@requires_models
class TestPreprocessAndPredictApi:
    """``preprocess_and_predict_api`` is what ``/predict`` returns."""

    def test_hand_image_gives_a_prediction(self, hand_image_path_model_is_right, hand_landmarker, asl_model):
        """A hand photo gives a supported letter, with consistent scores and confidence.

        The exact letter isn't checked: it depends on the model's accuracy.
        """
        result = preprocess_and_predict_api(str(hand_image_path_model_is_right), hand_landmarker, asl_model)

        assert set(result) == {"letter", "confidence", "scores", "letters", "landmarks"}
        assert result["letter"] in LETTERS
        assert result["letters"] == list(LETTERS)
        assert len(result["scores"]) == len(LETTERS)
        assert math.fsum(result["scores"]) == pytest.approx(1.0, abs=1e-5)
        assert result["confidence"] == pytest.approx(max(result["scores"]))
        assert result["scores"][LETTERS.index(result["letter"])] == result["confidence"]

    def test_reference_letter_is_correctly_classified(
        self, hand_image_path_model_is_right, hand_landmarker, asl_model
    ):
        """The reference image is classified as its letter, given by its file name."""
        result = preprocess_and_predict_api(str(hand_image_path_model_is_right), hand_landmarker, asl_model)

        assert result["letter"] == hand_image_path_model_is_right.stem

    @pytest.mark.xfail(reason="current model predicts wrong label")
    def test_reference_letter_is_incorrectly_classified(
        self, hand_image_path_model_is_wrong, hand_landmarker, asl_model
    ):
        """Current model limitations, reference image A is predicted to be S..."""
        # TODO: improve model so this test passes
        result = preprocess_and_predict_api(str(hand_image_path_model_is_wrong), hand_landmarker, asl_model)

        assert result["letter"] == hand_image_path_model_is_wrong.stem

    @pytest.mark.parametrize(
        "reference_image_path",
        [
            pytest.param(
                path,
                id=path.stem,
                marks=(
                    pytest.mark.xfail(reason="current model predicts wrong label")
                    if path.stem in MISCLASSIFIED_REFERENCE_LETTERS
                    else ()
                ),
            )
            for path in sorted(REFERENCE_IMAGES_DIR.glob("*.jpg"))
        ],
    )
    def test_each_reference_letter_is_correctly_classified(
        self, reference_image_path, hand_landmarker, asl_model
    ):
        """Each reference image is classified as its letter, given by its file name."""
        result = preprocess_and_predict_api(
            str(reference_image_path), hand_landmarker, asl_model
        )

        assert result["letter"] == reference_image_path.stem

    def test_hand_image_returns_21_normalised_landmarks(
        self, hand_image_path_model_is_right, hand_landmarker, asl_model
    ):
        """The 21 landmarks sent to the classifier have x and y between 0 and 1.
        With the wrist being the origin (0,0,0).
        """
        result = preprocess_and_predict_api(str(hand_image_path_model_is_right), hand_landmarker, asl_model)

        assert len(result["landmarks"]) == 21
        for landmark in result["landmarks"]:
            assert 0 <= landmark.x <= 1
            assert 0 <= landmark.y <= 1

    def test_accepts_a_path_object(self, hand_image_path_model_is_right, hand_landmarker, asl_model):
        """A ``pathlib.Path`` works as well as a string path."""
        result = preprocess_and_predict_api(hand_image_path_model_is_right, hand_landmarker, asl_model)

        assert result["letter"] in LETTERS

    def test_image_without_hand(self, blank_image_path, hand_landmarker, asl_model):
        """An image without a hand gives the "NO HAND/SIGN" default result."""
        result = preprocess_and_predict_api(str(blank_image_path), hand_landmarker, asl_model)

        assert result == {
            "letter": "NO HAND/SIGN",
            "confidence": None,
            "scores": [],
            "letters": list(LETTERS),
            "landmarks": [],
        }

    def test_non_finite_features_give_no_prediction(
        self, monkeypatch, hand_image_path_model_is_right, hand_landmarker, asl_model
    ):
        """Features containing NaN aren't sent to the classifier.

        ``get_features`` is replaced so it returns a NaN, which real images rarely produce.
        """
        features = np.zeros(63, dtype=np.float32)
        features[5] = np.nan
        monkeypatch.setattr(
            "handspell.api_helper_functions.get_features",
            lambda *_: (features, ["landmarks"], None),
        )

        result = preprocess_and_predict_api(str(hand_image_path_model_is_right), hand_landmarker, asl_model)

        assert result["letter"] == "NO HAND/SIGN"
        assert result["landmarks"] == []
