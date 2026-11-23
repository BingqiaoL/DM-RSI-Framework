"""Run inputs: rows (schema format) and score files, and the rule that test scores are locked.

Score contract (same as crypto-fraud-detection `elephant/scripts/onejev_score.py` and the Decision Policy skill):
``<scores_dir>/<name>_<split>.parquet`` (or ``.csv``) with columns ``id, y (0/1), p`` and optionally ``step, post43``.
  * ``<model>_<pool_split>``: the model's scores on the diagnosis pool (labelled rows of the training period that the
    model did NOT train on). Or give ``data.pool_scores`` as a path.
  * ``<model>_<val_split>``: scores on val, used for the decision threshold of the diagnosis and for A/B comparisons.
  * ``*_<test_split>``: only read by ``dgen final-test --allow-test`` (one time per run).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ("id", "y", "p")


class DataError(ValueError):
    pass


class SplitLocked(PermissionError):
    pass


def _check(df: pd.DataFrame, path) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise DataError(f"{path}: missing columns {missing}")
    df = df.assign(id=df["id"].astype(str))
    if df["id"].duplicated().any():
        raise DataError(f"{path}: {int(df['id'].duplicated().sum())} duplicated ids")
    if df["y"].isna().any() or not set(np.unique(df["y"])).issubset({0, 1}):
        raise DataError(f"{path}: y must be 0/1 with no missing values")
    if df["p"].isna().any() or (df["p"] < 0).any() or (df["p"] > 1).any():
        raise DataError(f"{path}: p must be in [0, 1] with no missing values")
    return df


def read_scores(path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DataError(f"{path} not found")
    df = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
    return _check(df, path)


def score_path(scores_dir, name: str, split: str) -> Path:
    for ext in (".parquet", ".csv"):
        p = Path(scores_dir) / f"{name}_{split}{ext}"
        if p.exists():
            return p
    return Path(scores_dir) / f"{name}_{split}.parquet"


def load_scores(scores_dir, name: str, split: str, *, test_split: str = "test", allow_test: bool = False) -> pd.DataFrame:
    if split == test_split and not allow_test:
        raise SplitLocked(f"split '{split}' is locked: only `dgen final-test --allow-test` reads it")
    return read_scores(score_path(scores_dir, name, split))


def best_threshold(y, p) -> float:
    from sklearn.metrics import precision_recall_curve
    pr, rc, th = precision_recall_curve(y, p)
    return float(th[np.argmax(2 * pr[:-1] * rc[:-1] / (pr[:-1] + rc[:-1] + 1e-12))])
