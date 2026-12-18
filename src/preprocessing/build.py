"""Tasks T6 & T16 — Reusable Leak-Free Pipeline Builder with Optional PCA and LDA."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    TargetEncoder,
)

from src.config import load_config
from src.features.selection import validate_task_features
from src.preprocessing.clean import (
    DomainImputer,
    FeatureEngineer,
    FrequencyEncoder,
    RareCategoryGrouper,
)


def _safe_log1p(x: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Clip non-negative skewed features at 0 before applying log1p (picklable top-level helper)."""
    arr = np.asarray(x, dtype=float)
    return np.log1p(np.clip(arr, a_min=0.0, a_max=None))


class TaskFeatureSelector(BaseEstimator, TransformerMixin):
    """Select only the allowed task features from ``src/features/selection.py``.

    Automatically drops any target or status leakage columns if a full DataFrame is passed.
    """

    def __init__(self, allowed_features: tuple[str, ...], strict: bool = False) -> None:
        self.allowed_features = allowed_features
        self.strict = strict

    def fit(self, X: pd.DataFrame, y: Any = None) -> TaskFeatureSelector:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("build_preprocessor expects a pandas DataFrame input.")
        if self.strict:
            missing = [c for c in self.allowed_features if c not in X.columns]
            if missing:
                raise KeyError(f"Input DataFrame is missing required feature columns: {missing}")

        selected = [c for c in self.allowed_features if c in X.columns]
        if not selected:
            raise ValueError(
                f"Input DataFrame contains none of the configured task features: {list(self.allowed_features)}"
            )
        self.selected_columns_: list[str] = selected
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("build_preprocessor expects a pandas DataFrame input.")
        missing = [c for c in self.selected_columns_ if c not in X.columns]
        if missing:
            raise KeyError(f"Transform DataFrame is missing fitted feature columns: {missing}")
        return X[self.selected_columns_].copy()


class ColumnGroupSelector:
    """Picklable column selector partitioning DataFrame columns for ColumnTransformer."""

    def __init__(
        self,
        group: str,
        skewed_features: tuple[str, ...] = ("LeadTime", "ADR", "DaysInWaitingList"),
        high_card_features: tuple[str, ...] = ("Country", "Agent", "Company"),
        use_log_branch: bool = True,
    ) -> None:
        self.group = group
        self.skewed_features = skewed_features
        self.high_card_features = high_card_features
        self.use_log_branch = use_log_branch

    def __call__(self, df: pd.DataFrame) -> list[str]:
        skewed_set = set(self.skewed_features) if self.use_log_branch else set()
        high_card_set = set(self.high_card_features)

        skewed_num: list[str] = []
        regular_num: list[str] = []
        low_card_cat: list[str] = []
        high_card_cat: list[str] = []

        for col in df.columns:
            s = df[col]
            is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
            if is_num:
                if col in skewed_set:
                    skewed_num.append(col)
                else:
                    regular_num.append(col)
            else:
                if col in high_card_set:
                    high_card_cat.append(col)
                else:
                    low_card_cat.append(col)

        mapping = {
            "skewed_num": skewed_num,
            "regular_num": regular_num,
            "low_card_cat": low_card_cat,
            "high_card_cat": high_card_cat,
        }
        return mapping[self.group]


def _make_high_card_encoder(method: str, seed: int) -> BaseEstimator:
    if method == "frequency":
        return FrequencyEncoder(unseen_value=0.0)
    if method == "ordinal":
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if method == "target":
        return TargetEncoder(random_state=seed)
    if method == "onehot":
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    raise ValueError(
        f"Unknown high_card_encoding={method!r}. Choose 'frequency', 'ordinal', 'target', or 'onehot'."
    )


def build_preprocessor(
    task: str,
    pca: int | float | None = None,
    lda: bool = False,
    *,
    scale: bool = True,
    log_transform: bool = True,
    high_card_encoding: str = "frequency",
    include_engineered: bool = True,
    children_strategy: str | None = None,
    rare_min_freq: float | None = None,
    features: list[str] | None = None,
) -> Pipeline:
    """Build a leak-free preprocessing ``Pipeline`` (wrapping a ``ColumnTransformer``) for ``task``.

    Parameters
    ----------
    task:
        One of ``'regression'``, ``'classification'``, or ``'clustering'``. Reads the task's
        feature list from ``src/features/selection.py``.
    pca:
        Optional number of components (``int``) or explained-variance threshold (``float`` in ``(0, 1)``).
        Appends ``PCA(n_components=pca, random_state=seed)`` **after** scaling inside the Pipeline.
    lda:
        If ``True`` (classification only), appends ``LinearDiscriminantAnalysis()`` **after** scaling
        inside the Pipeline so LDA is strictly fitted on training folds only.
    scale:
        Apply ``StandardScaler`` to numerical and frequency/ordinal-encoded features. Set ``False``
        to skip scaling for tree-based pipelines (must remain ``True`` when ``pca`` or ``lda`` is used).
    log_transform:
        Apply ``log1p`` to skewed numerical features (``LeadTime``, ``ADR``, ``DaysInWaitingList``).
    high_card_encoding:
        Encoding strategy for high-cardinality categoricals (``Country``, ``Agent``, ``Company``):
        ``'frequency'`` (default, inside-CV), ``'ordinal'``, ``'target'``, or ``'onehot'``.
    include_engineered:
        Compute modular engineered features (``total_nights``, ``total_guests``, ``has_children``,
        ``arrival_month_num``, ``is_weekend_heavy``) inside the pipeline.
    children_strategy:
        ``'zero'`` or ``'mode'`` override for ``Children`` imputation (defaults to ``config.yaml``).
    rare_min_freq:
        Minimum training-fold relative frequency before grouping rare categories into ``'Other'``
        (defaults to ``0.01`` from ``config.yaml``).
    features:
        Optional explicit feature list override (still validated against leakage rules).
    """
    if pca is not None and lda:
        raise ValueError("Specify at most one dimensionality reduction step: either `pca` or `lda=True`.")
    if lda and task != "classification":
        raise ValueError("LDA requires class labels and is only supported for task='classification'.")
    if (pca is not None or lda) and not scale:
        raise ValueError("PCA and LDA must be placed after scaling (`scale=True` is required).")
    if task == "clustering" and high_card_encoding == "target":
        raise ValueError("TargetEncoder cannot be used for unsupervised task='clustering'.")

    cfg = load_config()
    seed = int(cfg.get("random_state", cfg.get("seed", 42)))
    clean_cfg = cfg.get("cleaning", {})

    resolved_children = children_strategy or str(clean_cfg.get("children_fill_strategy", "zero"))
    resolved_rare_freq = (
        float(clean_cfg.get("rare_category_min_freq", 0.01))
        if rare_min_freq is None
        else float(rare_min_freq)
    )
    skewed_cols = tuple(clean_cfg.get("skewed_features", ["LeadTime", "ADR", "DaysInWaitingList"]))
    high_card_cols = tuple(clean_cfg.get("high_cardinality_features", ["Country", "Agent", "Company"]))

    task_features = tuple(validate_task_features(task, features=features))

    # Numerical branches
    skewed_steps: list[tuple[str, BaseEstimator]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(_safe_log1p, feature_names_out="one-to-one")),
    ]
    if scale:
        skewed_steps.append(("scaler", StandardScaler()))

    regular_num_steps: list[tuple[str, BaseEstimator]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale:
        regular_num_steps.append(("scaler", StandardScaler()))

    # Categorical branches (rare-category grouping < 1% fitted strictly on training folds)
    low_card_steps: list[tuple[str, BaseEstimator]] = [
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("rare_grouper", RareCategoryGrouper(min_freq=resolved_rare_freq, replacement="Other")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    high_card_steps: list[tuple[str, BaseEstimator]] = [
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("rare_grouper", RareCategoryGrouper(min_freq=resolved_rare_freq, replacement="Other")),
        ("encoder", _make_high_card_encoder(high_card_encoding, seed)),
    ]
    if scale and high_card_encoding != "onehot":
        high_card_steps.append(("scaler", StandardScaler()))

    col_transformer = ColumnTransformer(
        transformers=[
            (
                "skewed_num",
                Pipeline(skewed_steps),
                ColumnGroupSelector("skewed_num", skewed_cols, high_card_cols, log_transform),
            ),
            (
                "regular_num",
                Pipeline(regular_num_steps),
                ColumnGroupSelector("regular_num", skewed_cols, high_card_cols, log_transform),
            ),
            (
                "low_card_cat",
                Pipeline(low_card_steps),
                ColumnGroupSelector("low_card_cat", skewed_cols, high_card_cols, log_transform),
            ),
            (
                "high_card_cat",
                Pipeline(high_card_steps),
                ColumnGroupSelector("high_card_cat", skewed_cols, high_card_cols, log_transform),
            ),
        ],
        remainder="drop",
    )

    pipeline_steps: list[tuple[str, BaseEstimator]] = [
        ("select_features", TaskFeatureSelector(allowed_features=task_features, strict=features is not None)),
        ("domain_imputer", DomainImputer(children_strategy=resolved_children, add_missing_flags=True)),
        ("feature_engineer", FeatureEngineer(enabled=include_engineered)),
        ("preprocessor", col_transformer),
    ]

    # Task T16 — Dimensionality reduction placed strictly AFTER scaling inside the Pipeline
    if pca is not None:
        pipeline_steps.append(("pca", PCA(n_components=pca, random_state=seed)))
    elif lda:
        pipeline_steps.append(("lda", LinearDiscriminantAnalysis()))

    return Pipeline(pipeline_steps)
