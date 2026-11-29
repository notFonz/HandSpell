"""HandSpell: classify American Sign Language (ASL) fingerspelled letters from images.

The package covers the whole pipeline, from raw datasets to API predictions:

- ``dataset``: merge raw datasets into one dataset with a folder per letter.
- ``data_exploration``: describe raw datasets (size, channels, labels, users).
- ``image_handling``: open images and plot them.
- ``data_preprocessing``: detect and crop hands with YOLO, then resize to greyscale.
- ``model``: CNN letter classifier trained on 28x28 greyscale hand crops.
- ``model_landmarks``: MediaPipe hand landmarks turned into a 63-value feature vector.
- ``model_landmarks_training``: extract landmark features for a whole dataset.
- ``model_evaluation``: accuracy, classification reports and confusion matrices.
- ``api_helper_functions``: functions used by the FastAPI app in ``api/main.py``.
- ``text_to_image``: map each letter to its ASL reference image.
- ``utils``: letter/index mappings of the A01 (Sign Language MNIST) dataset.

Only 24 letters are supported: J and Z are left out because they need motion.
"""


def main() -> None:
    """Entry point of the ``handspell`` console script (placeholder)."""
    print("Hello from handspell!")
