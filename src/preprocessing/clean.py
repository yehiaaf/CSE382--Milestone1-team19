"""Task T4 — Leak-Free Cleaning, Imputation, Rare-Category Grouping, and Feature Engineering.

Design Principle (Zero Data Leakage):
- Dataset-wide statistics (modes, medians, category frequencies, scaling parameters) are NEVER
  fitted on the full dataset here.
- Any transformation that depends on observed frequencies or central tendency (e.g., ``Children``
  mode imputation, ``RareCategoryGrouper`` < 1% threshold, ``FrequencyEncoder``) is implemented as
  a scikit-learn ``BaseEstimator, TransformerMixin`` so ``.fit()`` runs strictly on training folds.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import load_config

MONTH_TO_NUM: dict[str, int] = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}

DUPLICATE_HANDLING_REASONING: str = (
    "H2.csv lacks a unique booking identifier column. Exact duplicate rows across all 31 attributes "
    "frequently arise from multi-room group or corporate blocks booked simultaneously under identical "
    "terms, though some reflect repeated PMS exports. Retaining duplicates preserves true booking "
    "volume distribution, whereas dropping duplicates prevents identical rows from spanning both "
    "train and test splits. The behavior is controlled via `cleaning.drop_duplicates` in config.yaml."
)

ENGINEERED_FEATURE_NAMES: tuple[str, ...] = (
    "total_nights",
    "total_guests",
    "has_children",
    "arrival_month_num",
    "is_weekend_heavy",
)


def handle_duplicates(df: pd.DataFrame, *, drop: bool | None = None) -> pd.DataFrame:
    """Keep or drop exact duplicate rows according to ``cleaning.drop_duplicates`` in config.yaml."""
    if drop is None:
        cfg = load_config()
        drop = bool(cfg.get("cleaning", {}).get("drop_duplicates", False))
    out = df.copy()
    if drop:
        out = out.drop_duplicates().reset_index(drop=True)
    return out


def _is_missing_or_null(series: pd.Series) -> pd.Series:
    """Identify NaN, None, empty, or literal 'NULL' entries in a Series."""
    as_str = series.astype(object)
    null_tokens = {"NULL", "null", "None", "nan", "<NA>", ""}
    str_mask = as_str.map(lambda v: isinstance(v, str) and v.strip() in null_tokens)
    return series.isna() | str_mask


def engineer_features(
    df: pd.DataFrame,
    *,
    total_nights: bool | None = None,
    total_guests: bool | None = None,
    has_children: bool | None = None,
    arrival_month_num: bool | None = None,
    is_weekend_heavy: bool | None = None,
) -> pd.DataFrame:
    """Compute row-wise deterministic engineered features (stateless, zero cross-row leakage)."""
    cfg = load_config()
    eng_cfg = cfg.get("cleaning", {}).get("engineered_features", {})

    use_total_nights = eng_cfg.get("total_nights", True) if total_nights is None else total_nights
    use_total_guests = eng_cfg.get("total_guests", True) if total_guests is None else total_guests
    use_has_children = eng_cfg.get("has_children", True) if has_children is None else has_children
    use_arrival_month = (
        eng_cfg.get("arrival_month_num", True) if arrival_month_num is None else arrival_month_num
    )
    use_weekend_heavy = (
        eng_cfg.get("is_weekend_heavy", True) if is_weekend_heavy is None else is_weekend_heavy
    )

    out = df.copy()
    has_stays = {"StaysInWeekendNights", "StaysInWeekNights"}.issubset(out.columns)
    has_party = {"Adults", "Children", "Babies"}.issubset(out.columns)

    if use_total_nights and has_stays:
        out["total_nights"] = (
            pd.to_numeric(out["StaysInWeekendNights"], errors="coerce").fillna(0)
            + pd.to_numeric(out["StaysInWeekNights"], errors="coerce").fillna(0)
        )

    if use_total_guests and has_party:
        children_val = pd.to_numeric(out["Children"], errors="coerce").fillna(0)
        adults_val = pd.to_numeric(out["Adults"], errors="coerce").fillna(0)
        babies_val = pd.to_numeric(out["Babies"], errors="coerce").fillna(0)
        out["total_guests"] = adults_val + children_val + babies_val

    if use_has_children and {"Children", "Babies"}.issubset(out.columns):
        children_val = pd.to_numeric(out["Children"], errors="coerce").fillna(0)
        babies_val = pd.to_numeric(out["Babies"], errors="coerce").fillna(0)
        out["has_children"] = ((children_val + babies_val) > 0).astype(int)

    if use_arrival_month and "ArrivalDateMonth" in out.columns:
        mapped = out["ArrivalDateMonth"].astype(str).str.strip().map(MONTH_TO_NUM)
        out["arrival_month_num"] = mapped.fillna(0).astype(int)

    if use_weekend_heavy and has_stays:
        weekend = pd.to_numeric(out["StaysInWeekendNights"], errors="coerce").fillna(0)
        weekday = pd.to_numeric(out["StaysInWeekNights"], errors="coerce").fillna(0)
        out["is_weekend_heavy"] = (weekend > weekday).astype(int)

    return out


class DomainImputer(BaseEstimator, TransformerMixin):
    """Domain-specific leak-free imputer for H2 booking columns.

    - ``Children`` -> ``0`` (when ``children_strategy='zero'``) or training-fold mode
      (when ``children_strategy='mode'``).
    - ``Agent`` -> adds ``agent_is_missing`` binary flag and fills missing/'NULL' with ``'None'``.
    - ``Company`` -> adds ``company_is_missing`` binary flag and fills missing/'NULL' with ``'None'``.
    - ``Country`` -> fills missing/'NULL' with ``'Unknown'``.
    """

    def __init__(
        self,
        children_strategy: str = "zero",
        add_missing_flags: bool = True,
    ) -> None:
        self.children_strategy = children_strategy
        self.add_missing_flags = add_missing_flags

    def fit(self, X: pd.DataFrame, y: Any = None) -> DomainImputer:
        if self.children_strategy not in {"zero", "mode"}:
            raise ValueError("children_strategy must be 'zero' or 'mode'.")

        if isinstance(X, pd.DataFrame) and "Children" in X.columns and self.children_strategy == "mode":
            s = pd.to_numeric(X["Children"], errors="coerce").dropna()
            modes = s.mode()
            self.children_fill_value_: float = float(modes.iloc[0]) if len(modes) > 0 else 0.0
        else:
            self.children_fill_value_ = 0.0

        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()

        if "Children" in out.columns:
            out["Children"] = pd.to_numeric(out["Children"], errors="coerce").fillna(
                self.children_fill_value_
            )

        for col, flag_name in (("Agent", "agent_is_missing"), ("Company", "company_is_missing")):
            if col in out.columns:
                miss_mask = _is_missing_or_null(out[col])
                if self.add_missing_flags:
                    out[flag_name] = miss_mask.astype(int)
                cleaned = out[col].astype(object).where(~miss_mask, "None")
                out[col] = cleaned.astype(str).str.strip()

        if "Country" in out.columns:
            miss_mask = _is_missing_or_null(out["Country"])
            cleaned = out["Country"].astype(object).where(~miss_mask, "Unknown")
            out["Country"] = cleaned.astype(str).str.strip()

        # Convert any remaining pandas Categorical columns to plain object strings so downstream
        # scikit-learn SimpleImputer / rare-category transformers never fail on new category labels.
        for col in out.columns:
            if isinstance(out[col].dtype, pd.CategoricalDtype):
                s = out[col].astype(object)
                out[col] = s

        return out


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible wrapper around :func:`engineer_features`."""

    def __init__(
        self,
        enabled: bool = True,
        total_nights: bool | None = None,
        total_guests: bool | None = None,
        has_children: bool | None = None,
        arrival_month_num: bool | None = None,
        is_weekend_heavy: bool | None = None,
    ) -> None:
        self.enabled = enabled
        self.total_nights = total_nights
        self.total_guests = total_guests
        self.has_children = has_children
        self.arrival_month_num = arrival_month_num
        self.is_weekend_heavy = is_weekend_heavy

    def fit(self, X: pd.DataFrame, y: Any = None) -> FeatureEngineer:
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.enabled:
            return X.copy()
        return engineer_features(
            X,
            total_nights=self.total_nights,
            total_guests=self.total_guests,
            has_children=self.has_children,
            arrival_month_num=self.arrival_month_num,
            is_weekend_heavy=self.is_weekend_heavy,
        )


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Group categories with training-fold frequency < ``min_freq`` (default 1%) into ``'Other'``.

    Thresholds and frequent category sets are learned strictly on training data during ``fit()``.
    Unseen categories at ``transform()`` time are also mapped to ``replacement``.
    """

    def __init__(self, min_freq: float = 0.01, replacement: str = "Other") -> None:
        self.min_freq = min_freq
        self.replacement = replacement

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> RareCategoryGrouper:
        df = pd.DataFrame(X).copy()
        self.frequent_categories_: dict[Any, set[str]] = {}
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)

        for col in df.columns:
            s = df[col].astype(str)
            freqs = s.value_counts(normalize=True, dropna=False)
            kept = set(freqs[freqs >= self.min_freq].index.astype(str))
            self.frequent_categories_[col] = kept

        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
        is_df = isinstance(X, pd.DataFrame)
        df = X.copy() if is_df else pd.DataFrame(X, columns=self.feature_names_in_).copy()

        for col in df.columns:
            kept = self.frequent_categories_[col]
            s = df[col].astype(str)
            df[col] = s.where(s.isin(kept), self.replacement)

        return df if is_df else df.to_numpy(dtype=object)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Inside-CV frequency encoder mapping each category to its training-fold relative frequency."""

    def __init__(self, unseen_value: float = 0.0) -> None:
        self.unseen_value = unseen_value

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> FrequencyEncoder:
        df = pd.DataFrame(X).copy()
        self.freq_maps_: dict[Any, dict[str, float]] = {}
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)

        for col in df.columns:
            s = df[col].astype(str)
            freqs = s.value_counts(normalize=True, dropna=False)
            self.freq_maps_[col] = {str(k): float(v) for k, v in freqs.items()}

        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.feature_names_in_)
        encoded = np.zeros((len(df), len(df.columns)), dtype=float)

        for idx, col in enumerate(df.columns):
            fmap = self.freq_maps_[col]
            mapped = df[col].astype(str).map(fmap).fillna(self.unseen_value).to_numpy(dtype=float)
            encoded[:, idx] = mapped

        return encoded

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_
