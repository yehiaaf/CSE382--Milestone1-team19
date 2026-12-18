"""Task T5 — Locked Train/Test Split Strategy and CV Splitters (artifacts/splits.json)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from src.config import ROOT, load_config
from src.data.load import load_h2


def _resolve_splits_path(splits_path: str | Path | None = None) -> Path:
    if splits_path is not None:
        p = Path(splits_path)
        return p if p.is_absolute() else Path(ROOT) / p
    cfg = load_config()
    rel = cfg.get("paths", {}).get("splits", "artifacts/splits.json")
    return Path(ROOT) / rel


def create_and_save_splits(
    df: pd.DataFrame | None = None,
    *,
    splits_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate and lock the 80/20 train/test split indices once to ``artifacts/splits.json``.

    If ``artifacts/splits.json`` already exists and ``overwrite=False``, returns the existing
    locked split without modifying it so all 5 team members evaluate on the exact same test set.
    """
    target = _resolve_splits_path(splits_path)
    if target.exists() and not overwrite:
        return load_splits(target)

    cfg = load_config()
    seed = int(cfg.get("random_state", cfg.get("seed", 42)))
    split_cfg = cfg.get("split", {})
    test_size = float(split_cfg.get("test_size", 0.20))
    stratify_flag = bool(split_cfg.get("stratify_classification", True))
    stratify_col = str(split_cfg.get("stratify_column", "IsCanceled"))

    if df is None:
        df = load_h2()

    indices = np.arange(len(df), dtype=int)
    stratify_values = df[stratify_col].to_numpy() if (stratify_flag and stratify_col in df.columns) else None

    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        shuffle=True,
        stratify=stratify_values,
    )

    train_list = sorted(int(i) for i in train_idx)
    test_list = sorted(int(i) for i in test_idx)

    payload: dict[str, Any] = {
        "random_state": seed,
        "test_size": test_size,
        "stratified": bool(stratify_values is not None),
        "stratify_column": stratify_col if stratify_values is not None else None,
        "n_samples": int(len(df)),
        "n_train": len(train_list),
        "n_test": len(test_list),
        "train_indices": train_list,
        "test_indices": test_list,
    }

    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return payload


def load_splits(splits_path: str | Path | None = None) -> dict[str, Any]:
    """Load locked train/test split indices from ``artifacts/splits.json`` and verify integrity."""
    target = _resolve_splits_path(splits_path)
    if not target.exists():
        raise FileNotFoundError(
            f"Locked split file not found at {target}. Run `python -m src.data.split` first."
        )
    with open(target, "r", encoding="utf-8") as fh:
        payload: dict[str, Any] = json.load(fh)

    train_set = set(payload["train_indices"])
    test_set = set(payload["test_indices"])
    if train_set & test_set:
        raise ValueError("Corrupted splits.json: train_indices and test_indices overlap!")

    return payload


def get_train_test_split(
    df: pd.DataFrame,
    *,
    splits_path: str | Path | None = None,
    auto_create: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slice ``df`` into ``(train_df, test_df)`` using the locked indices in ``artifacts/splits.json``."""
    target = _resolve_splits_path(splits_path)
    if not target.exists():
        if not auto_create:
            raise FileNotFoundError(f"Splits file missing at {target}")
        payload = create_and_save_splits(df, splits_path=target, overwrite=False)
    else:
        payload = load_splits(target)

    if len(df) != payload["n_samples"]:
        raise ValueError(
            f"DataFrame length ({len(df)}) does not match locked split n_samples ({payload['n_samples']})."
        )

    train_df = df.iloc[payload["train_indices"]].copy()
    test_df = df.iloc[payload["test_indices"]].copy()
    return train_df, test_df


def get_cv_splitter(
    task: str,
    *,
    n_splits: int | None = None,
    random_state: int | None = None,
) -> StratifiedKFold | KFold:
    """Return a 5-fold CV splitter configured for the training split only.

    Uses ``StratifiedKFold`` for ``task='classification'`` (when ``stratify_classification`` is enabled)
    and ``KFold`` for ``task='regression'`` or ``'clustering'``.
    """
    cfg = load_config()
    seed = int(
        random_state
        if random_state is not None
        else cfg.get("random_state", cfg.get("seed", 42))
    )
    folds = int(
        n_splits
        if n_splits is not None
        else cfg.get("split", {}).get("cv_folds", cfg.get("cv_folds", 5))
    )
    stratify_cls = bool(cfg.get("split", {}).get("stratify_classification", True))

    if task == "classification" and stratify_cls:
        return StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    if task in {"classification", "regression", "clustering"}:
        return KFold(n_splits=folds, shuffle=True, random_state=seed)
    raise ValueError(f"Unknown task {task!r}. Expected 'regression', 'classification', or 'clustering'.")


if __name__ == "__main__":
    info = create_and_save_splits()
    print(
        f"Locked split ready at {_resolve_splits_path()}: "
        f"n_samples={info['n_samples']}, n_train={info['n_train']}, n_test={info['n_test']}, "
        f"stratified={info['stratified']}"
    )
