"""Per-case labels and HER2 scores, loaded from the files build_labels writes."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Case:
    """One slide's kept tiles. Map arrays are (n, 14, 14)."""

    slide: int
    split: str
    score: str
    dab: np.ndarray
    hema: np.ndarray
    tissue: np.ndarray
    name: np.ndarray


def read_scores(path):
    """Map slide number to HER2 score ("0", "1+", "2+" or "3+").

    The file is semicolon-delimited with a byte order mark.
    """
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {int(row["slide ID"]): row["HER score"].strip() for row in csv.DictReader(f, delimiter=";")}


def load_cases(labels_dir, scores_path):
    """Every slide's kept tiles, sorted by slide number."""
    scores = read_scores(scores_path)
    cases = []
    for path in sorted(Path(labels_dir).glob("wsi*.npz")):
        z = np.load(path)
        slide = int(path.stem[3:])
        keep = z["keep"]
        cases.append(
            Case(
                slide=slide,
                split=str(z["split"]),
                score=scores[slide],
                dab=z["dab"][keep],
                hema=z["hema"][keep],
                tissue=z["tissue"][keep],
                name=z["name"][keep],
            )
        )
    return cases
