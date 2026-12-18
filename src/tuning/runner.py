"""Task T20 — Shared Hyperparameter Tuning Runner (RandomizedSearchCV, GridSearchCV, Optuna)."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone, is_classifier, is_regressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline

from src.config import ROOT, load_config

_CLASS_TO_CONFIG_KEY: dict[str, str] = {
    "RandomForestRegressor": "random_forest",
    "RandomForestClassifier": "random_forest",
    "XGBRegressor": "xgboost",
    "XGBClassifier": "xgboost",
    "LogisticRegression": "logistic_regression",
    "KMeans": "kmeans",
    "AgglomerativeClustering": "agglomerative",
    "DBSCAN": "dbscan",
}


def _guard_training_data_only(X: pd.DataFrame | np.ndarray) -> None:
    """Enforce training-data-only CV by blocking full unsplit datasets or locked test indices."""
    if X is None or len(X) == 0:
        raise ValueError("Training feature matrix X must be non-empty.")

    cfg = load_config()
    splits_rel = cfg.get("paths", {}).get("splits", "artifacts/splits.json")
    splits_file = Path(ROOT) / splits_rel
    if not splits_file.exists():
        return

    with open(splits_file, "r", encoding="utf-8") as fh:
        splits = json.load(fh)

    n_samples = int(splits.get("n_samples", -1))
    if len(X) == n_samples:
        raise ValueError(
            f"Test-set leakage blocked: X has {len(X)} rows matching the full dataset in "
            f"{splits_rel}. Pass the training split only to tune()."
        )

    if isinstance(X, pd.DataFrame) and X.index.dtype.kind in {"i", "u"}:
        is_reset_range = X.index.equals(pd.RangeIndex(start=0, stop=len(X), step=1))
        if not is_reset_range:
            overlap = set(int(i) for i in X.index) & set(splits.get("test_indices", []))
            if overlap:
                raise ValueError(
                    f"Test-set leakage blocked: X contains {len(overlap)} indices belonging to the "
                    f"locked test set in {splits_rel}!"
                )


def _resolve_search_space(
    pipeline: Pipeline | BaseEstimator,
    search_space: dict[str, Any] | str | None,
) -> dict[str, Any]:
    """Return explicit search space dict or resolve it from ``config.yaml``."""
    if isinstance(search_space, dict):
        if not search_space:
            raise ValueError("Provided search_space dictionary is empty.")
        return search_space

    cfg = load_config()
    all_spaces: dict[str, Any] = cfg.get("search_spaces", {})

    if isinstance(search_space, str):
        if "." in search_space:
            task_key, model_key = search_space.split(".", 1)
            space = all_spaces.get(task_key, {}).get(model_key)
            if space:
                return dict(space)
        for task_dict in all_spaces.values():
            if isinstance(task_dict, dict) and search_space in task_dict and task_dict[search_space]:
                return dict(task_dict[search_space])
        raise KeyError(f"Could not find search space key {search_space!r} in config.yaml.")

    # Infer task & model key from the final step of the pipeline/estimator
    final_est = pipeline.steps[-1][1] if isinstance(pipeline, Pipeline) else pipeline
    cls_name = type(final_est).__name__
    model_key = _CLASS_TO_CONFIG_KEY.get(cls_name, cls_name.lower())

    if is_regressor(final_est):
        task_candidates = ["regression"]
    elif is_classifier(final_est):
        task_candidates = ["classification"]
    else:
        task_candidates = ["clustering", "regression", "classification"]

    for task_key in task_candidates:
        space = all_spaces.get(task_key, {}).get(model_key)
        if isinstance(space, dict) and space:
            return dict(space)

    raise ValueError(
        f"No default search space found in config.yaml for estimator {cls_name!r}. "
        f"Pass `search_space` explicitly or define `search_spaces.<task>.{model_key}` in config.yaml."
    )


def _suggest_optuna_param(trial: Any, name: str, spec: Any) -> Any:
    """Translate a search-space entry into an Optuna trial suggestion."""
    if isinstance(spec, dict) and "type" in spec:
        ptype = spec["type"]
        if ptype == "float":
            return trial.suggest_float(name, float(spec["low"]), float(spec["high"]), log=bool(spec.get("log", False)))
        if ptype == "int":
            return trial.suggest_int(name, int(spec["low"]), int(spec["high"]), step=int(spec.get("step", 1)))
        if ptype == "categorical":
            return trial.suggest_categorical(name, list(spec["choices"]))
    if isinstance(spec, tuple) and len(spec) == 2 and all(isinstance(v, (int, float)) for v in spec):
        low, high = spec
        if isinstance(low, int) and isinstance(high, int):
            return trial.suggest_int(name, low, high)
        return trial.suggest_float(name, float(low), float(high))
    if isinstance(spec, (list, tuple)):
        return trial.suggest_categorical(name, list(spec))
    raise ValueError(f"Unsupported Optuna parameter specification for {name!r}: {spec!r}")


def _run_optuna_search(
    pipeline: Pipeline | BaseEstimator,
    space: dict[str, Any],
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray | None,
    metric: str | Callable[..., float],
    cv: Any,
    n_iter: int,
    seed: int,
) -> tuple[dict[str, Any], BaseEstimator, float, float]:
    try:
        import optuna
    except ImportError as exc:
        raise ImportError(
            "Optuna is required when method='optuna'. Install via `pip install optuna==5.1.0`."
        ) from exc

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    trial_stds: dict[int, float] = {}

    def objective(trial: Any) -> float:
        params = {name: _suggest_optuna_param(trial, name, spec) for name, spec in space.items()}
        candidate = clone(pipeline).set_params(**params)
        scores = cross_val_score(candidate, X, y, scoring=metric, cv=cv)
        trial_stds[trial.number] = float(np.std(scores, ddof=0))
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_iter)

    best_params = dict(study.best_trial.params)
    best_estimator = clone(pipeline).set_params(**best_params)
    if y is not None:
        best_estimator.fit(X, y)
    else:
        best_estimator.fit(X)

    cv_mean = float(study.best_value)
    cv_std = float(trial_stds.get(study.best_trial.number, 0.0))
    return best_params, best_estimator, cv_mean, cv_std


def tune(
    pipeline: Pipeline | BaseEstimator,
    search_space: dict[str, Any] | str | None,
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray | None,
    metric: str | Callable[..., float],
    cv: Any,
    method: str = "random",
    n_iter: int = 20,
    random_state: int | None = None,
) -> dict[str, Any]:
    """Run leak-free CV hyperparameter tuning on the training split only.

    Parameters
    ----------
    pipeline:
        Scikit-learn ``Pipeline`` (combining :func:`build_preprocessor` and an estimator) so every
        fold refits preprocessing strictly on its training subset.
    search_space:
        Parameter dictionary (e.g., ``{'model__max_depth': [3, 6, 9]}``), a ``config.yaml`` lookup
        key (e.g., ``'regression.random_forest'``), or ``None`` to auto-read from ``config.yaml``.
    X, y:
        **Training split only** feature matrix and target vector (``y`` may be ``None`` for unsupervised).
    metric:
        Scikit-learn scoring name (e.g. ``'neg_root_mean_squared_error'``, ``'roc_auc'``, ``'f1'``)
        or scorer callable.
    cv:
        Cross-validation splitter (from :func:`src.data.split.get_cv_splitter`) or fold count ``>= 2``.
    method:
        One of ``'random'`` (``RandomizedSearchCV``), ``'grid'`` (``GridSearchCV``), or ``'optuna'``.
    n_iter:
        Number of parameter settings sampled for ``'random'`` or trials for ``'optuna'``.
    random_state:
        Optional seed override; defaults to ``random_state`` in ``config.yaml``.

    Returns
    -------
    dict
        ``{"best_params", "best_estimator", "cv_mean", "cv_std", "search_time_sec"}``.
    """
    _guard_training_data_only(X)
    if isinstance(cv, int) and cv < 2:
        raise ValueError("cv must be an integer >= 2 or a cross-validation splitter object.")

    cfg = load_config()
    seed = int(
        random_state
        if random_state is not None
        else cfg.get("random_state", cfg.get("seed", 42))
    )
    resolved_space = _resolve_search_space(pipeline, search_space)
    method_norm = method.strip().lower()

    start_time = time.perf_counter()

    if method_norm == "random":
        searcher = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=resolved_space,
            n_iter=n_iter,
            scoring=metric,
            cv=cv,
            random_state=seed,
            refit=True,
        )
        searcher.fit(X, y)
        best_idx = int(searcher.best_index_)
        best_params = dict(searcher.best_params_)
        best_estimator = searcher.best_estimator_
        cv_mean = float(searcher.cv_results_["mean_test_score"][best_idx])
        cv_std = float(searcher.cv_results_["std_test_score"][best_idx])

    elif method_norm == "grid":
        searcher = GridSearchCV(
            estimator=pipeline,
            param_grid=resolved_space,
            scoring=metric,
            cv=cv,
            refit=True,
        )
        searcher.fit(X, y)
        best_idx = int(searcher.best_index_)
        best_params = dict(searcher.best_params_)
        best_estimator = searcher.best_estimator_
        cv_mean = float(searcher.cv_results_["mean_test_score"][best_idx])
        cv_std = float(searcher.cv_results_["std_test_score"][best_idx])

    elif method_norm == "optuna":
        best_params, best_estimator, cv_mean, cv_std = _run_optuna_search(
            pipeline=pipeline,
            space=resolved_space,
            X=X,
            y=y,
            metric=metric,
            cv=cv,
            n_iter=n_iter,
            seed=seed,
        )
    else:
        raise ValueError(f"Unsupported tuning method {method!r}. Expected 'random', 'grid', or 'optuna'.")

    elapsed = time.perf_counter() - start_time
    return {
        "best_params": best_params,
        "best_estimator": best_estimator,
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "search_time_sec": round(float(elapsed), 4),
    }
