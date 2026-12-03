"""CNN letter classifier trained on 28x28 greyscale hand images.

This was the first approach. The API now uses the landmarks-based classifier
(see ``model_landmarks`` and ``api_helper_functions``).

Pipeline: load the Sign Language MNIST CSVs (one row of 784 pixels per image),
normalise and reshape them, train a three-block CNN, and predict letters from
any photo by first cropping the hand with YOLO (``data_preprocessing``).

Environment variables:
    LETTER_CLASSIFICATION_MODEL_PATH: path to the trained ``.keras`` model.
        Read at import time, so it must be set before importing.
"""

import os

# Import order matters: torch (pulled in by ultralytics) must be loaded BEFORE
# tensorflow. In the Linux Docker image, loading TensorFlow first makes YOLO
# inference crash with "free(): invalid pointer" (both bundle native libraries
# that clash). Keep it before the other third-party imports and don't let an
# import sorter move it.
import torch  # noqa: F401  # isort: skip  # pylint: disable=unused-import

import numpy as np
import pandas as pd
from keras.models import load_model as keras_load_model

# tensorflow.keras is a lazy alias that works at runtime but pylint cannot resolve.
# pylint: disable=import-error,no-name-in-module
from tensorflow.keras import Sequential, Input, layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# pylint: enable=import-error,no-name-in-module
from sklearn.model_selection import train_test_split

from handspell.v0.data_preprocessing import (
    load_model as preprocessing_load_model,
    image_preprocessing,
)

MODEL_PATH = os.environ["LETTER_CLASSIFICATION_MODEL_PATH"]


def dataset_load(train_path: str, test_path: str):
    """Load the train and test CSV files.

    Args:
        train_path: Path to the train CSV (e.g. ``sign_mnist_train.csv``).
        test_path: Path to the test CSV.

    Returns:
        A tuple ``(train_df, test_df)``.
    """

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    return train, test


def target_separation(df, target_label):
    """Split a DataFrame into features and target.

    Args:
        df: The dataset. It is not modified.
        target_label: Name of the target column.

    Returns:
        A tuple ``(X, y)``: a DataFrame of all other columns, and a one-column
        DataFrame with the target.
    """

    df = df.copy()

    X = df.drop(columns=[target_label])
    y = df[[target_label]]

    return X, y


def feature_normalizing(X):
    """Turn rows of 784 pixel values (0-255) into normalised 28x28 images.

    Args:
        X: DataFrame with 784 pixel columns, one row per image.

    Returns:
        A float array of shape ``(n_samples, 28, 28, 1)`` with values
        between 0 and 1.
    """

    n_samples = X.shape[0]

    X_norm = X.values.reshape(n_samples, 28, 28, 1) / 255.0

    return X_norm


def validation_split(X, y, test_size: float = 0.2, random_state: int = 1):
    """Split data in two, e.g. to take a validation set out of the test set.

    Thin wrapper around scikit-learn's ``train_test_split``.

    Args:
        X: Features.
        y: Target.
        test_size: Fraction of the samples that go to the second set.
        random_state: Seed, so the split is reproducible.

    Returns:
        A tuple ``(X_first, X_second, y_first, y_second)``.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_train, y_test


def dataset_preprocessing(train, test):
    """Prepare the train and test sets for the CNN.

    Separates the ``label`` column and normalises the pixels with
    ``feature_normalizing``.

    Args:
        train: Train DataFrame, with a ``label`` column and 784 pixel columns.
        test: Test DataFrame, with the same columns.

    Returns:
        A tuple ``(X_train, y_train, X_test, y_test)`` of numpy arrays. The
        ``X`` arrays have shape ``(n, 28, 28, 1)``, the ``y`` arrays ``(n, 1)``.
    """

    target_label = "label"

    X_train, y_train = target_separation(train, target_label)
    X_test, y_test = target_separation(test, target_label)

    X_train = feature_normalizing(X_train)
    y_train = y_train.values
    X_test = feature_normalizing(X_test)
    y_test = y_test.values

    return X_train, y_train, X_test, y_test


def init_model(X_train):
    """Build and compile the baseline CNN.

    Three blocks of Conv2D (64 filters, 3x3) + BatchNormalization +
    MaxPool2D, then a 256-unit Dense layer with 40% dropout and a 25-class
    softmax. The 25 classes are the indices 0-24 (A to Y) of
    ``utils.LETTER_TO_INDEX``; index 9 (J) never appears in the data.

    Args:
        X_train: Training images; only their shape is used, to size the input.

    Returns:
        The compiled Keras ``Sequential`` model (Adam optimiser, sparse
        categorical cross-entropy loss, accuracy metric).
    """

    model = Sequential()

    model.add(Input(shape=X_train.shape[1:]))

    ### First Convolution & MaxPooling
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPool2D(pool_size=(2, 2)))

    ### Second Convolution & MaxPooling
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPool2D(pool_size=(2, 2)))

    ### Third Convolution & MaxPooling
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPool2D(pool_size=(2, 2)))

    ### Flattening
    model.add(layers.Flatten())

    ### One Fully Connected layer - "Fully Connected" is equivalent to saying "Dense"
    model.add(layers.Dense(256, activation="relu"))

    ### Dropout layer - rate = 0.4, fraction of units to drop
    model.add(layers.Dropout(0.4))

    ### Last layer - Classification Layer with 25 outputs, one per letter index (A to Y)
    model.add(layers.Dense(25, activation="softmax"))

    ### Model compilation
    model.compile(
        loss="sparse_categorical_crossentropy",  # sparse if not to_categorical
        optimizer="adam",
        metrics=["accuracy"],
    )

    return model


def train_model(X_train, y_train, X_val, y_val):
    """Build a new CNN with ``init_model`` and train it.

    Trains for 50 epochs with batches of 64, and divides the learning rate by
    2.5 when the validation loss stops improving for 3 epochs. An
    ``EarlyStopping`` callback is created but not passed to ``fit``, so all
    50 epochs always run.

    Args:
        X_train: Training images, shape ``(n, 28, 28, 1)``.
        y_train: Training labels.
        X_val: Validation images.
        y_val: Validation labels.

    Returns:
        A tuple ``(model, history)``: the trained model and the Keras
        ``History`` object.
    """

    es = EarlyStopping(patience=5, verbose=1, restore_best_weights=True)

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss", factor=0.4, patience=3, verbose=1, min_lr=0.00001
    )

    model = init_model(X_train)

    history = model.fit(
        X_train,
        y_train,
        batch_size=64,
        epochs=50,
        callbacks=[reduce_lr],
        validation_data=(X_val, y_val),
        verbose=1,
    )

    return model, history


def evaluate_model(X_test, y_test, model):
    """Evaluate a trained model on a test set.

    Returns:
        ``[loss, accuracy]``, as returned by Keras ``model.evaluate``.
    """

    return model.evaluate(X_test, y_test, verbose=1)


def save_model(model, model_file_name: str = "models/model_hand28x28_letter.keras"):
    """Save a Keras model to a ``.keras`` file.

    Args:
        model: The model to save.
        model_file_name: Destination path.
    """

    model.save(model_file_name)

    return


def load_model(path: str = None):
    """Load a saved Keras letter classifier.

    Args:
        path: Path to the ``.keras`` file. Defaults to
            ``LETTER_CLASSIFICATION_MODEL_PATH``.

    Returns:
        The loaded Keras model.
    """

    if path is None:
        path = MODEL_PATH

    print("ASL: ", path, os.path.exists(path))

    loaded_model = keras_load_model(path)

    return loaded_model


def predict_letter(scores: np.ndarray) -> dict:
    """Turn the CNN's 25 scores into a letter and its confidence.

    The index of the best score is converted with ``chr(index + ord("A"))``,
    which matches ``utils.LETTER_TO_INDEX`` (index 9 is J).

    Args:
        scores: The 25 softmax outputs for one image.

    Returns:
        A dict with ``letter`` (str) and ``confidence`` (float).
    """
    predicted_idx = int(np.argmax(scores))

    return {"letter": chr(predicted_idx + ord("A")), "confidence": float(scores[predicted_idx])}


def preprocess_from_image_path(image_path: str, model=None) -> np.array:
    """Preprocess an image file into the CNN's input format.

    Accepts jpg, png or jpeg files of any size. See
    ``data_preprocessing.image_preprocessing``:

    - Detects the hand with a YOLO model.
    - Crops a square around the detected hand.
    - Greyscales it (pixel values between 0 and 1).
    - Resizes it to 28x28 pixels.

    Args:
        image_path: Path to the image.
        model: YOLO hand model. Loaded if None.

    Returns:
        An array of shape ``(1, 28, 28, 1)``, a batch of one image.
    """

    preprocessed_img = image_preprocessing(image_path=image_path, output_size=28, model=model)

    # normalized_img = preprocessed_img.astype(np.float32) / 255.0

    reshape_img = preprocessed_img.reshape(1, 28, 28, 1)

    return reshape_img


def predict(image: np.array, model: Sequential):
    """Predict an ASL letter (not J or Z) from a preprocessed image.

    Args:
        image: A batch of greyscale images with values between 0 and 1,
            shape ``(n, 28, 28, 1)``. Only the first one is turned into a
            letter.
        model: The trained CNN.

    Returns:
        A tuple ``(prediction, scores)``:

        - ``prediction``: dict with the most probable letter and its
          probability, see ``predict_letter``.
        - ``scores``: array of shape ``(n, 25)`` with the probability of each
          letter index for each image.
    """

    predictions = model.predict(image)

    predicted_letter = predict_letter(predictions[0])

    return predicted_letter, predictions


def preprocess_and_predict(image_path: str, model_path: str, pixel_size: int = 28):
    """Predict an ASL letter (not J or Z) from an image file, loading the models.

    Loads both the YOLO hand model and the CNN on each call; for repeated
    predictions use ``preprocess_and_predict_api`` with models loaded once.

    Args:
        image_path: Path to a jpg, jpeg or png image of any size.
        model_path: Path to the ``.keras`` letter classifier.
        pixel_size: Side of the preprocessed image; must match the model input.

    Returns:
        The ``(prediction, scores)`` tuple of ``predict``.
    """
    preprocessed_img = image_preprocessing(image_path, output_size=pixel_size, save_image=False)

    model = load_model(model_path)

    reshaped_img = preprocessed_img.reshape(1, pixel_size, pixel_size, 1)

    predicted_letter, predictions = predict(reshaped_img, model)

    return predicted_letter, predictions


def preprocess_and_predict_api(
    image_path: str,
    hand_detection_model,
    letter_classification_model: Sequential,
    pixel_size: int = 28,
):
    """Predict an ASL letter (not J or Z) from an image file, with models already loaded.

    Args:
        image_path: Path to a jpg, jpeg or png image of any size.
        hand_detection_model: YOLO hand model, see
            ``data_preprocessing.load_model``.
        letter_classification_model: The trained Keras CNN, see ``load_model``.
        pixel_size: Side of the preprocessed image; must match the model input.

    Returns:
        A dict with the most probable ``letter`` and its ``confidence``, see
        ``predict_letter``.
    """
    preprocessed_img = image_preprocessing(
        image_path=image_path, model=hand_detection_model, output_size=pixel_size, save_image=False
    )

    reshaped_img = preprocessed_img.reshape(1, pixel_size, pixel_size, 1)

    predicted_letter, _ = predict(reshaped_img, letter_classification_model)

    return predicted_letter


if __name__ == "__main__":
    # print("Preprocess and predict:")
    # r = preprocess_and_predict(
    #        image_path="data/mapping/ASL Letter Reference/A.jpg",
    #     model_path=MODEL_PATH
    # )

    # print(r)

    print("Preprocess and predict API:")
    yolo_model = preprocessing_load_model(
        model_path=os.environ["HAND_DETECTION_MODEL_PATH"], download_if_needed=False
    )
    asl_model = load_model(path=os.environ["LETTER_CLASSIFICATION_MODEL_PATH"])

    r = preprocess_and_predict_api(
        image_path="data/mapping/ASL Letter Reference/A.jpg",
        hand_detection_model=yolo_model,
        letter_classification_model=asl_model,
        pixel_size=28,
    )

    print(r)
