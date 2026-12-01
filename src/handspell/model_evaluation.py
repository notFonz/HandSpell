"""Evaluate the landmarks-based letter classifier on one data split.

Prints accuracy figures, and optionally classification reports and confusion
matrices, both over all images and over the images where a hand was detected.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from matplotlib.pyplot import subplots

from handspell.model_landmarks import LETTERS


def model_evaluation(
    features_df: pd.DataFrame,
    data_split: str = "test",
    include_reports: bool = False,
    include_confusion_matrix: bool = False,
):
    """Print evaluation metrics for one split and optionally plot confusion matrices.

    Metrics are computed twice: over every image of the split ("overall"), and
    only over the images where MediaPipe detected a hand ("detected hands").

    Args:
        features_df: One row per image. Must contain the columns:

            - ``<data_split>`` (bool): whether the row belongs to this split.
            - ``no_hand`` (bool): whether no hand was detected in the image.
            - ``letter_index`` (int): true label, an index into ``LETTERS``.
            - ``y_pred`` (int): predicted label. Index 24 stands for "NO HAND".
        data_split: Name of the boolean split column to evaluate, e.g.
            ``"train"``, ``"val"`` or ``"test"``.
        include_reports: If True, also print scikit-learn classification
            reports (precision, recall, F1 per letter).
        include_confusion_matrix: If True, also build the two confusion
            matrix figures.

    Returns:
        A tuple ``(overall_figure, detected_hands_figure)`` of matplotlib
        figures, or ``(None, None)`` if ``include_confusion_matrix`` is False.
    """
    name = data_split
    no_hand_bool = features_df.loc[features_df[name]]["no_hand"]
    y_true = features_df.loc[features_df[name], "letter_index"]
    y_pred = features_df.loc[features_df[name], "y_pred"]
    y_true_with_hands = features_df.loc[features_df[name] & (~no_hand_bool), "letter_index"]
    y_pred_with_hands = features_df.loc[features_df[name] & (~no_hand_bool), "y_pred"]
    print(f"\n{name}")
    print(f"Images: {features_df[name].sum()}")
    print(f"Usable hand detection: {(~no_hand_bool).mean():.2%}")
    print(f"Overall accuracy: {(y_true == y_pred).mean():.2%}")
    print(f"Accuracy on detected hands: {(y_true_with_hands == y_pred_with_hands).mean():.2%}")

    if include_reports:
        _print_report("Overall Classification report", y_true, y_pred, with_no_hand=True)
        _print_report(
            "ASL Classification Report (Detected Hands)",
            y_true_with_hands,
            y_pred_with_hands,
            with_no_hand=False,
        )

    f1, f2 = None, None
    if include_confusion_matrix:
        f1 = _plot_confusion_matrix(
            y_true, y_pred, with_no_hand=True, title="Overall Confusion Matrix"
        )
        f2 = _plot_confusion_matrix(y_true_with_hands, y_pred_with_hands, with_no_hand=False)

    return f1, f2


def _labels(with_no_hand: bool):
    """Return label indices and display names, with or without the "NO HAND" class."""
    if with_no_hand:
        return np.arange(25), list(LETTERS) + ["NO HAND"]
    return np.arange(24), list(LETTERS)


def _print_report(title: str, y_true, y_pred, with_no_hand: bool):
    """Print a titled scikit-learn classification report."""
    labels, names = _labels(with_no_hand)
    print()
    print(title)
    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=names,
            digits=3,
            zero_division=0,
        )
    )


def _plot_confusion_matrix(y_true, y_pred, with_no_hand: bool, title: str | None = None):
    """Build a confusion matrix figure with zero cells hidden, and return it."""
    labels, names = _labels(with_no_hand)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = subplots(figsize=(8, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=names)
    disp.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        xticks_rotation=90,
        colorbar=False,
    )
    # Hide the "0" labels
    for i, j in zip(*np.nonzero(matrix == 0)):
        disp.text_[i, j].set_visible(False)

    if title:
        ax.set_title(title)
    fig.set_tight_layout(True)
    return fig
