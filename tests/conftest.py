"""Shared pytest setup: load the model paths from ``.env`` and provide the real models.

``handspell.model_landmarks``, ``handspell.api_helper_functions`` and ``api.main``
read ``HAND_LANDMARKER_PATH`` and ``ASL_MODEL_LANDMARKS_PATH`` at import time, so
the ``.env`` file at the repository root is read here, before any test module
imports them. Variables already set in the environment take precedence.
Relative paths are resolved from the repository root, so the tests can be run
from any folder.

The model files are gitignored: tests that need them are skipped when the files
are missing.
"""

import os
from pathlib import Path

import pytest

ROOT_PATH = Path(__file__).resolve().parents[1]
MODEL_VARIABLES = ("HAND_LANDMARKER_PATH", "ASL_MODEL_LANDMARKS_PATH")


def _load_dotenv(dotenv_path: Path) -> None:
    """Set the ``KEY=value`` lines of ``dotenv_path`` that aren't already set."""
    if not dotenv_path.exists():
        return
    for line in dotenv_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_dotenv(ROOT_PATH / ".env")

for _variable in MODEL_VARIABLES:
    if _variable not in os.environ:
        pytest.exit(
            f"{_variable} is not set: add it to {ROOT_PATH / '.env'} (see .env_sample)",
            returncode=4,
        )
    _path = Path(os.environ[_variable])
    if not _path.is_absolute():
        os.environ[_variable] = str(ROOT_PATH / _path)

# api.main also reads this flag at import time: always enable the debugging
# endpoints in tests so they are tested too.
os.environ["ENABLE_DEV_ENDPOINTS"] = "1"

MISSING_MODELS = [
    os.environ[variable] for variable in MODEL_VARIABLES if not Path(os.environ[variable]).exists()
]
requires_models = pytest.mark.skipif(
    bool(MISSING_MODELS), reason=f"model files not found: {MISSING_MODELS}"
)

REFERENCE_IMAGES_DIR = ROOT_PATH / "data" / "mapping" / "ASL Letter Reference"


@pytest.fixture(scope="session")
def hand_image_path_model_is_right() -> Path:
    """A tracked photo of a hand signing a letter (the E reference image)."""
    return REFERENCE_IMAGES_DIR / "E.jpg"

@pytest.fixture(scope="session")
def hand_image_path_model_is_wrong() -> Path:
    """A tracked photo of a hand signing A."""
    return REFERENCE_IMAGES_DIR / "A.jpg"


@pytest.fixture(scope="session")
def hand_landmarker():
    """The current MediaPipe hand landmarker, loaded once for all tests."""
    if MISSING_MODELS:
        pytest.skip(f"model files not found: {MISSING_MODELS}")
    # pylint: disable-next=import-outside-toplevel
    from handspell.model_landmarks import create_landmarker

    landmarker = create_landmarker(os.environ["HAND_LANDMARKER_PATH"], download_if_needed=False)
    yield landmarker
    landmarker.close()


@pytest.fixture(scope="session")
def asl_model():
    """The current letter classifier, loaded once for all tests."""
    if MISSING_MODELS:
        pytest.skip(f"model files not found: {MISSING_MODELS}")
    # pylint: disable-next=import-outside-toplevel
    from handspell.api_helper_functions import load_asl_model

    return load_asl_model(os.environ["ASL_MODEL_LANDMARKS_PATH"])


@pytest.fixture(scope="session")
def blank_image_path(tmp_path_factory) -> Path:
    """A plain white PNG, which has no hand in it."""
    # pylint: disable-next=import-outside-toplevel
    import cv2
    import numpy as np  # pylint: disable=import-outside-toplevel

    path = tmp_path_factory.mktemp("images") / "blank.png"
    cv2.imwrite(str(path), np.full((256, 256, 3), 255, dtype=np.uint8))
    return path
