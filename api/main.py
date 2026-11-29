"""
HandSpell API main module
This module provides the main FastAPI application for the HandSpell API.
It includes the endpoint for predicting letters from uploaded images.
"""

from contextlib import asynccontextmanager
import os
from tempfile import TemporaryDirectory
from pathlib import Path
from shutil import rmtree, copyfileobj
import threading
from uuid import uuid4
import aiofiles
import joblib
from fastapi import FastAPI, Request, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool


from handspell.model_landmarks import create_landmarker
from handspell.api_helper_functions import preprocess_and_predict_api
from handspell.text_to_image import text_to_image_dict, text_to_image_path, IMAGES_DIR

HAND_LANDMARKER_PATH = os.environ["HAND_LANDMARKER_PATH"]
ASL_MODEL_LANDMARKS_PATH = os.environ["ASL_MODEL_LANDMARKS_PATH"]
TEMPORARY_FOLDER = ".temporary/"


def reset_temp_folder():
    """Delete then create again the temporary folder TEMPORARY_FOLDER."""
    temp_folder = Path(TEMPORARY_FOLDER)
    rmtree(temp_folder, ignore_errors=True)  # no error if it doesn't exist
    temp_folder.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(my_app: FastAPI):
    """Everything before `yield` runs once upon server creation, i.e. before
    the API accepts requests. Models are loaded and saved in the server state
    to avoid reloading upon each request.

    Everything after `yield` runs once upon stopping the server."""

    print(f"Loading model from: {HAND_LANDMARKER_PATH}")
    my_app.state.hand_model = create_landmarker(HAND_LANDMARKER_PATH, download_if_needed=False)

    print(f"Loading ASL model from: {ASL_MODEL_LANDMARKS_PATH}")
    my_app.state.asl_model = joblib.load(ASL_MODEL_LANDMARKS_PATH)

    print("Models loaded successfully.")

    reset_temp_folder()

    my_app.state.letter_dict = text_to_image_dict(IMAGES_DIR)

    yield  # The API serves requests during this period

    # Runs when the API shuts down
    del my_app.state.asl_model
    del my_app.state.hand_model
    print("Model reference released.")


app = FastAPI(lifespan=lifespan)


@app.get("/")
def root():
    """Dummy root endpoint. Enables checking that the server is on and ok."""
    return {"text": "Welcome to the HandSpell API"}


# Only one request at a time may use the MediaPipe HandLandmarker (it isn't thread-safe).
# FastAPI runs plain `def` endpoints in a threadpool, so a threading.Lock is needed here.
predict_lock = threading.Lock()


def _locked_predict(image_path, hand_model, asl_model):
    """Get ASL classification for image_path given models.
    Used to prevent multiple accessed to the same instance of the model.
    """
    with predict_lock:
        return preprocess_and_predict_api(
            image_path=image_path,
            hand_landmarker_model=hand_model,
            letter_classification_model=asl_model,
        )


@app.post("/predict")
def predict(request: Request, file: UploadFile):
    """Get ASL classification based on selected file or webcam upload.
    File is saved temporarily during request then deleted."""
    with TemporaryDirectory() as temporary_directory:
        image_path = Path(temporary_directory) / "handspell_uploaded_temporary_image.png"

        with open(image_path, "wb") as destination:
            copyfileobj(file.file, destination)

        # Only the landmarker and classifier call needs to be serialized.
        result = _locked_predict(
            image_path=str(image_path),
            hand_model=request.app.state.hand_model,
            asl_model=request.app.state.asl_model,
        )

    return result


@app.get("/sign/{letter}")
def letter_to_image(request: Request, letter: str) -> FileResponse:
    """Returns an fingerspelling image example for the specified letter."""
    if len(letter) > 1:

        raise HTTPException(
            status_code=404,
            detail=(
                "Pumba does not recognize J and Z since these letters "
                "require motion, multiple letters or numbers :D"
            ),
        )

    # Get the image path depending on the letter
    path_result = text_to_image_path(letter, mappingdict=request.app.state.letter_dict)

    # Handles the 500 error if path is none
    if path_result is None:

        raise HTTPException(
            status_code=404,
            detail=(
                "Pumba does not recognize J and Z since these letters"
                "require motion, multiple letters or numbers :D"
            ),
        )

    image = FileResponse(path_result)

    return image


if os.environ.get("ENABLE_DEV_ENDPOINTS") == "1":

    @app.post("/predict_and_save_temp")
    async def predict_and_save(request: Request, file: UploadFile = File(...)):
        """Get ASL classification based on selected file or webcam upload.
        File remains saved in TEMPORARY_FOLDER in the server until `/clear_temp`
        is called. Used for debugging."""
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png"}:
            raise HTTPException(
                status_code=400, detail="Only .jpg, .jpeg or .png files are accepted"
            )

        image_path = Path(TEMPORARY_FOLDER) / f"{uuid4().hex}{suffix}"

        contents = await file.read()
        async with aiofiles.open(image_path, "wb") as out_file:
            await out_file.write(contents)

        return await run_in_threadpool(
            _locked_predict,
            image_path,
            request.app.state.hand_model,
            request.app.state.asl_model,
        )

    @app.delete("/clear_temp")
    def clear_temp():
        """Empty TEMPORARY_FOLDER."""
        reset_temp_folder()
        return "Temporary files trashed 🗑️✅"
