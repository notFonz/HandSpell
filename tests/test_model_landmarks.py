"""Tests of the ``handspell.model_landmarks`` parts used by the API."""

import numpy as np
import pytest

from handspell.model_landmarks import (
    INV_LABEL_MAP,
    LABEL_MAP,
    LETTERS,
    create_landmarker,
    get_features,
)

from conftest import requires_models


def test_letters_are_a_to_y_without_j():
    assert LETTERS == "ABCDEFGHIKLMNOPQRSTUVWXY"
    assert len(LETTERS) == 24
    assert "J" not in LETTERS and "Z" not in LETTERS


def test_label_maps_are_inverse():
    assert {letter: LABEL_MAP[letter] for letter in LETTERS} == LABEL_MAP
    assert all(INV_LABEL_MAP[index] == letter for letter, index in LABEL_MAP.items())


@requires_models
def test_create_landmarker_without_download(tmp_path):
    with pytest.raises(Exception):
        create_landmarker(str(tmp_path / "missing.task"), download_if_needed=False)


@requires_models
class TestGetFeatures:
    """``get_features`` makes the classifier's input from an image."""

    def test_hand_image_gives_63_features(self, hand_image_path, hand_landmarker):
        features, landmarks, rgb_image = get_features(str(hand_image_path), hand_landmarker)

        assert features.shape == (63,)
        assert features.dtype == np.float32
        assert np.isfinite(features).all()
        assert len(landmarks) == 21
        assert rgb_image.ndim == 3

    def test_features_are_relative_to_wrist_and_scaled(self, hand_image_path, hand_landmarker):
        features, _, _ = get_features(str(hand_image_path), hand_landmarker)
        points = features.reshape(21, 3)

        # The wrist is the origin and the middle finger knuckle is at distance 1.
        np.testing.assert_allclose(points[0], 0, atol=1e-6)
        assert np.linalg.norm(points[9]) == pytest.approx(1.0, abs=1e-5)

    def test_image_without_hand(self, blank_image_path, hand_landmarker):
        assert get_features(str(blank_image_path), hand_landmarker) == (None, None, None)
