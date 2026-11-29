"""Detect and preprocess hand images for the CNN letter classifier.

A YOLO hand segmentation model finds the hand. A square is cropped around it,
converted to greyscale, and resized to ``output_size`` x ``output_size`` pixels
(28x28 for the CNN in ``handspell.model``).

``preprocessing_dataset`` runs this over a whole dataset and saves the results
in ``<project>/data/preprocessed/<label>/``, together with a CSV listing them.

Environment variables:
    HAND_DETECTION_MODEL_PATH: path to the YOLO hand model (``.pt``). Read at
        import time, so it must be set before importing.
"""

import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

# skimage loads its submodules lazily: this works at runtime but pylint cannot resolve it.
from skimage.color import rgb2gray  # pylint: disable=no-name-in-module
from ultralytics import YOLO

MODEL_PATH = os.environ["HAND_DETECTION_MODEL_PATH"]


def load_model(model_path=None, download_if_needed=True):
    """Load the YOLO hand segmentation model, downloading it if missing.

    The model is ``YOLO26m-seg-hand`` from Hugging Face (NightingaleCen).

    Args:
        model_path: Where the ``.pt`` file is, or should be downloaded to.
            Defaults to ``HAND_DETECTION_MODEL_PATH``.
        download_if_needed: If True and the file is missing, download it with
            ``curl``. If False and the file is missing, return None.

    Returns:
        The ``ultralytics.YOLO`` model, or None if it is missing and was not
        downloaded.
    """
    if model_path is None:
        model_path = MODEL_PATH

    print("Hand detection: ", model_path, os.path.exists(model_path))

    if os.path.exists(model_path):
        print("Model already downloaded")

    elif download_if_needed:
        # Download model for hand detection
        subprocess.run(
            [
                "curl",
                "-L",
                "-o",
                model_path,
                "https://huggingface.co/NightingaleCen/YOLO26m-seg-hand/resolve/main/yolo26m-seg-hand.pt",
            ],
            check=True,
        )
    else:
        print("Hand detection model is missing: ", model_path)
        return

    model = YOLO(model_path)

    return model


def image_preprocessing(image_path, output_size=64, model=None, save_image=True):
    """Detect the hand in an image and return it as a small square greyscale image.

    Steps:

    1. Detect the hand with YOLO and take the first bounding box.
    2. Crop a square centred on the box, whose side is the box diagonal, so
       the whole hand fits whatever its orientation.
    3. Convert to greyscale (values between 0 and 1).
    4. Resize to ``output_size`` x ``output_size`` with Lanczos interpolation.

    Args:
        image_path: Path to a ``.png``, ``.jpg`` or ``.jpeg`` image (the
            extension check is case-sensitive).
        output_size: Side of the output image, in pixels.
        model: YOLO hand model from ``load_model``. Loaded if None; pass it in
            when processing many images to load it only once.
        save_image: If True, YOLO saves its annotated prediction and crop
            under ``runs/``.

    Returns:
        A float array of shape ``(output_size, output_size)`` with values
        between 0 and 1, or None if no hand was detected.
    """
    if model is None:
        model = load_model()

    if image_path.endswith(".png") or image_path.endswith(".jpg") or image_path.endswith(".jpeg"):

        # Prediction of hand segmentaion
        hand_prediction = model.predict(
            image_path, save=save_image, save_crop=save_image, verbose=False
        )

        # Output if hand could not detected
        if len(hand_prediction[0].boxes) == 0:
            print(f"No hand detected in {image_path}; skipping image.")
            return
        x1, y1, x2, y2 = [float(coordinate) for coordinate in hand_prediction[0].boxes.xyxy[0]]

        # Defining attributes of the predicted hand rectangle

        height = y2 - y1
        width = x2 - x1
        center_xy = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])

        # Square transformation
        diag = (height**2 + width**2) ** 0.5
        orig_square_xy = center_xy - diag / 2

        # Defining new X and Y Coordinates
        x_left = orig_square_xy[0]
        y_up = orig_square_xy[1]
        x_right = orig_square_xy[0] + diag
        y_low = orig_square_xy[1] + diag

        # Crop images
        img = Image.open(image_path, mode="r")
        cropped_image = img.crop([x_left, y_up, x_right, y_low])

        # Set image color to grey
        grey_image = rgb2gray(cropped_image)

        # Resize Image
        resized_img = cv2.resize(
            grey_image, (output_size, output_size), interpolation=cv2.INTER_LANCZOS4
        )

    return resized_img


def preprocessing_dataset(folder_path: str, project_path: str, model=None, output_size: int = 64):
    """Preprocess every image of a dataset whose subfolders are labels.

    For each image in ``folder_path/<label>/``, runs ``image_preprocessing``
    and writes the result as an 8-bit greyscale image to
    ``project_path/data/preprocessed/<label>/<label>/<image name>``. Only the
    first ``<label>`` folder is created, and ``cv2.imwrite`` does not raise
    when the folder is missing. Images without a detected hand are skipped.

    Args:
        folder_path: Dataset folder, with one subfolder per label.
        project_path: Repository root; outputs go to its ``data/preprocessed``.
        model: YOLO hand model from ``load_model``. Loaded once if None.
        output_size: Side of the output images, in pixels.

    Returns:
        A DataFrame indexed by upper-case ``label`` with an ``image_path``
        column, also saved as
        ``project_path/data/preprocessed/processed_training_data.csv``.
    """
    if model is None:
        # Load model once for the whole iteration
        model = load_model()

    project_path = Path(project_path)

    folder_path = Path(folder_path)

    rows = []

    # Iterate through all the subfolders
    for subfolder in folder_path.iterdir():

        # Checks if subfolder has the type directory, if not continue with the next file
        if not subfolder.is_dir():
            continue

        # Determine the name of the current folder
        folder_name = Path(subfolder).name

        # Define the folder path for the respective processed-folder and create that folder
        new_folder_path = project_path / "data" / "preprocessed" / folder_name
        new_folder_path.mkdir(parents=True, exist_ok=True)

        print(f"Processing Folder: {subfolder.name}")

        # Iterate through all files inside  the subfolder
        for image_path in subfolder.iterdir():

            # Checks if file is a file and not a folder
            if not image_path.is_file():
                continue

            # Checks if file is a image
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            images = Path(image_path).name

            # Call image_preprocessing for every image
            resized_img = image_preprocessing(str(image_path), output_size, model, save_image=False)

            if resized_img is None:

                continue

            # Extract letter from image name
            label = subfolder.name
            output_path = os.path.join(new_folder_path, os.path.join(label, images))

            # Convert and write image file
            grey_image_uint8 = (resized_img * 255).astype(np.uint8)
            cv2.imwrite(output_path, grey_image_uint8)

            # Extract letter from image name
            label = subfolder.name

            result = []

            pixel_values = grey_image_uint8.flatten()

            # result = {f'pixel{i+1}': pixel for i, pixel in enumerate(pixel_values)}

            result = {"image_path": output_path}

            new_row = dict(label=label.upper(), **result)
            rows += [new_row]

    df = pd.DataFrame(rows).set_index("label")
    df.to_csv(project_path / "data" / "preprocessed" / "processed_training_data.csv")
    print(f'Saved csv file in {project_path/ "data" / "preprocessed"}')
    return df
