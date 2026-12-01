"""Run ``preprocessing_dataset`` on a folder picked in a file dialog.

Needs a desktop session: it opens a Tkinter folder picker.
"""

from tkinter import filedialog
import tkinter as tk
import os
from pathlib import Path

from handspell.v0.data_preprocessing import preprocessing_dataset


def preprocessing_dataset_interactive(output_size=64):
    """Ask for a dataset folder, then preprocess it into ``data/preprocessed``.

    Args:
        output_size: Side of the output images, in pixels.

    Returns:
        The DataFrame returned by ``preprocessing_dataset``.
    """
    project_path = Path(__file__).resolve().parents[2]

    root = tk.Tk()
    root.withdraw()

    # Opens window and ask to select input folder
    folder_path = filedialog.askdirectory()

    print(os.listdir(folder_path))

    return preprocessing_dataset(folder_path, project_path, output_size)
