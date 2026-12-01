"""Tests of the FastAPI endpoints in ``api/main.py``, with the real models."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from handspell.model_landmarks import LETTERS

from conftest import REFERENCE_IMAGES_DIR, requires_models

pytestmark = requires_models


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """A test client; entering it runs the lifespan, which loads the models.

    The API writes to the relative ``.temporary/`` folder, so it runs from a
    temporary directory to keep the repository clean.
    """
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.chdir(tmp_path_factory.mktemp("api"))
        from api.main import app  # pylint: disable=import-outside-toplevel

        with TestClient(app) as test_client:
            yield test_client


def _upload(path: Path, name: str | None = None) -> dict:
    """The ``files`` argument to upload ``path``, optionally under another file name."""
    return {"file": (name or path.name, path.read_bytes(), "image/jpeg")}


def test_root(client):
    """``/`` answers, showing the server is up."""
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"text": "Welcome to the HandSpell API"}


class TestPredict:
    """``POST /predict`` classifies an uploaded image."""

    def test_hand_image(self, client, hand_image_path_model_is_right):
        """A hand photo gives a letter, its scores and 21 landmarks as JSON."""
        response = client.post("/predict", files=_upload(hand_image_path_model_is_right))

        assert response.status_code == 200
        result = response.json()
        assert result["letter"] in LETTERS
        assert len(result["scores"]) == len(LETTERS)
        assert result["letters"] == list(LETTERS)
        assert len(result["landmarks"]) == 21
        assert set(result["landmarks"][0]) >= {"x", "y", "z"}

    def test_image_without_hand(self, client, blank_image_path):
        """An image without a hand still succeeds, with "NO HAND/SIGN"."""
        response = client.post("/predict", files=_upload(blank_image_path))

        assert response.status_code == 200
        assert response.json()["letter"] == "NO HAND/SIGN"

    def test_missing_file(self, client):
        """A request without a file is rejected by FastAPI's validation."""
        assert client.post("/predict").status_code == 422


class TestSign:
    """``GET /sign/{letter}`` returns the reference image of a letter."""

    @pytest.mark.parametrize("letter", ["A", "y"])
    def test_returns_the_reference_image(self, client, letter):
        """A supported letter, in any case, gives its JPEG reference image."""
        response = client.get(f"/sign/{letter}")

        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
        assert response.content == (REFERENCE_IMAGES_DIR / f"{letter.upper()}.jpg").read_bytes()

    @pytest.mark.parametrize("letter", ["J", "z", "AB", "7"])
    def test_unsupported_letter(self, client, letter):
        """J, Z, several letters or a digit give a 404 with Pumba's message."""
        response = client.get(f"/sign/{letter}")

        assert response.status_code == 404
        assert "Pumba" in response.json()["detail"]


class TestDevEndpoints:
    """Enabled in tests by ``ENABLE_DEV_ENDPOINTS=1`` (set in ``conftest.py``)."""

    def test_predict_and_save_temp_then_clear(self, client, hand_image_path_model_is_right):
        """The image is kept in ``.temporary/`` after predicting, until ``/clear_temp``."""
        temporary_folder = Path(".temporary")

        response = client.post("/predict_and_save_temp", files=_upload(hand_image_path_model_is_right))

        assert response.status_code == 200
        assert response.json()["letter"] in LETTERS
        assert len(list(temporary_folder.glob("*.jpg"))) == 1

        response = client.delete("/clear_temp")

        assert response.status_code == 200
        assert temporary_folder.is_dir()
        assert not any(temporary_folder.iterdir())

    def test_predict_and_save_temp_rejects_other_files(self, client, hand_image_path_model_is_right):
        """Only .jpg, .jpeg and .png uploads are accepted (400 otherwise)."""
        response = client.post(
            "/predict_and_save_temp", files=_upload(hand_image_path_model_is_right, name="hand.gif")
        )

        assert response.status_code == 400
