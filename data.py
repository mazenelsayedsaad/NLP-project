"""Loading, cleaning and video-grouped splitting of the StereoQueerEval English data."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILE = ROOT / "data" / "StereoQueerEval_EN_training.tsv"
ID, TITLE, DESC, TEXT = "StereoQueerEval_id", "yt_title", "yt_description", "yt_comment"
SPLIT_SEED = 13
HATE_LABELS = {"no": 0, "yes_implicit": 1, "yes_explicit": 2}


def clean(text: str) -> str:
    text = re.sub(r"\[URL\]", " ", str(text))
    return re.sub(r"\s+", " ", text).strip()


def load(path: Path = TRAIN_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    for column in (TITLE, DESC, TEXT):
        df[column] = df[column].map(clean)
    return df


def context(df: pd.DataFrame) -> list[str]:
    return (df[TITLE] + " . " + df[DESC]).tolist()


def split(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """About 5/7 train, 1/7 dev, 1/7 test; all comments of a video stay together."""
    y = (df["stereotype"] == "yes").astype(int).to_numpy()
    groups = df.groupby([TITLE, DESC]).ngroup().to_numpy()
    folds = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SPLIT_SEED)
    parts = [held_out for _, held_out in folds.split(df, y, groups)]
    return {"test": parts[0], "dev": parts[1], "train": np.sort(np.concatenate(parts[2:]))}


def scores(y_true, y_pred) -> dict[str, float]:
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[1], average=None, zero_division=0)
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_yes": float(p[0]), "recall_yes": float(r[0]), "f1_yes": float(f[0]),
    }


def labels(df: pd.DataFrame) -> np.ndarray:
    return (df["stereotype"] == "yes").astype(int).to_numpy()
