"""Tests of ``handspell.text_to_image``, used by the ``/sign/{letter}`` endpoint."""

from pathlib import Path

import pytest

from handspell.model_landmarks import LETTERS
from handspell.text_to_image import IMAGES_DIR, text_to_image_dict, text_to_image_path


@pytest.fixture(scope="module")
def letter_dict():
    """The letter to reference image mapping the API builds at start-up."""
    return text_to_image_dict(IMAGES_DIR)


def test_every_supported_letter_has_an_existing_image(letter_dict):
    """Each of the 24 letters maps to its ``<LETTER>.jpg`` file, which exists."""
    assert sorted(letter_dict) == sorted(LETTERS)
    for letter, path in letter_dict.items():
        assert Path(path).name == f"{letter}.jpg"
        assert Path(path).is_file()


def test_invalid_files_are_skipped(tmp_path, capsys):
    """Files for J, Z or anything but a supported letter are left out, with a warning."""
    for name in ("A.jpg", "J.jpg", "Z.jpg", "notes.txt"):
        (tmp_path / name).touch()

    mapping = text_to_image_dict(tmp_path)

    assert mapping == {"A": str(tmp_path / "A.jpg")}
    printed = capsys.readouterr().out
    assert "J.jpg" in printed and "Z.jpg" in printed and "notes.txt" in printed


@pytest.mark.parametrize("letter", ["K", "k"])
def test_path_is_case_insensitive(letter_dict, letter):
    """Upper and lower case letters give the same image."""
    assert text_to_image_path(letter, letter_dict) == letter_dict["K"]


@pytest.mark.parametrize("letter", ["J", "z", "1", "?", ""])
def test_unsupported_letter_gives_none(letter_dict, letter):
    """Unsupported letters, digits, symbols and empty strings give None."""
    assert text_to_image_path(letter, letter_dict) is None
