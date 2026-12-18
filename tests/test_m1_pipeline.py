"""Unit tests for M1 deliverables (T2, T4, T5, T6, T16, T20) and leakage guarantees."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.data.load import COLUMN_MAPPING, SOURCE_COLUMNS, cast_h2_types, format_column_mapping
from src.data.split import create_and_save_splits, get_cv_splitter, get_train_test_split, load_splits
from src.features.selection import BANNED_ALL_TASKS, FEATURES, validate_task_features
from src.preprocessing.build import build_preprocessor
from src.tuning.runner import tune


def _make_synthetic_h2(n_rows: int = 250, seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic H2 DataFrame with all 31 source columns."""
    rng = np.random.default_rng(seed)
    months = ["January", "April", "July", "October"]
    countries = ["PRT"] * 120 + ["FRA"] * 70 + ["GBR"] * 55 + ["RARE_A", "RARE_B", "RARE_C", None, "PRT"]
    countries = (countries * ((n_rows // len(countries)) + 1))[:n_rows]

    agents = ["9"] * 140 + ["240"] * 80 + ["NULL"] * 25 + ["9999", "8888", "7777", "9", "NULL"]
    agents = (agents * ((n_rows // len(agents)) + 1))[:n_rows]

    df = pd.DataFrame({
        "IsCanceled": rng.integers(0, 2, size=n_rows),
        "LeadTime": rng.integers(0, 300, size=n_rows),
        "ArrivalDateYear": rng.choice([2015, 2016, 2017], size=n_rows),
        "ArrivalDateMonth": rng.choice(months, size=n_rows),
        "ArrivalDateWeekNumber": rng.integers(1, 53, size=n_rows),
        "ArrivalDateDayOfMonth": rng.integers(1, 29, size=n_rows),
        "StaysInWeekendNights": rng.integers(0, 4, size=n_rows),
        "StaysInWeekNights": rng.integers(1, 7, size=n_rows),
        "Adults": rng.integers(1, 4, size=n_rows),
        "Children": rng.choice([0.0, 1.0, 2.0, np.nan], p=[0.75, 0.15, 0.05, 0.05], size=n_rows),
        "Babies": rng.choice([0, 1], p=[0.95, 0.05], size=n_rows),
        "Meal": rng.choice(["BB", "HB", "SC"], size=n_rows),
        "Country": countries,
        "MarketSegment": rng.choice(["Online TA", "Offline TA/TO", "Direct", "Groups"], size=n_rows),
        "DistributionChannel": rng.choice(["TA/TO", "Direct", "Corporate"], size=n_rows),
        "IsRepeatedGuest": rng.choice([0, 1], p=[0.92, 0.08], size=n_rows),
        "PreviousCancellations": rng.integers(0, 3, size=n_rows),
        "PreviousBookingsNotCanceled": rng.integers(0, 4, size=n_rows),
        "ReservedRoomType": rng.choice(["A", "D", "E"], size=n_rows),
        "AssignedRoomType": rng.choice(["A", "D", "E"], size=n_rows),
        "BookingChanges": rng.integers(0, 3, size=n_rows),
        "DepositType": rng.choice(["No Deposit", "Non Refund", "Refundable"], p=[0.8, 0.18, 0.02], size=n_rows),
        "Agent": agents,
        "Company": rng.choice(["NULL", "40", "NULL", "NULL"], size=n_rows),
        "DaysInWaitingList": rng.choice([0, 0, 0, 15, 45], size=n_rows),
        "CustomerType": rng.choice(["Transient", "Transient-Party", "Contract"], size=n_rows),
        "ADR": np.round(rng.uniform(45.0, 240.0, size=n_rows), 2),
        "RequiredCarParkingSpaces": rng.choice([0, 1], p=[0.95, 0.05], size=n_rows),
        "TotalOfSpecialRequests": rng.integers(0, 4, size=n_rows),
        "ReservationStatus": rng.choice(["Check-Out", "Canceled", "No-Show"], size=n_rows),
        "ReservationStatusDate": ["2016-07-15"] * n_rows,
    })
    return cast_h2_types(df)


def test_column_mapping_and_features_leakage_rules() -> None:
    assert tuple(COLUMN_MAPPING.keys()) == SOURCE_COLUMNS
    assert "| `IsCanceled` | `is_canceled` |" in format_column_mapping()

    for task in ("regression", "classification", "clustering"):
        feats = validate_task_features(task)
        assert BANNED_ALL_TASKS.isdisjoint(feats)
        assert "IsCanceled" not in feats
    assert "ADR" not in FEATURES["regression"]

    with pytest.raises(ValueError, match="Leakage error"):
        validate_task_features("regression", ["LeadTime", "ReservationStatus"])
    with pytest.raises(ValueError, match="IsCanceled"):
        validate_task_features("clustering", ["LeadTime", "IsCanceled"])


def test_build_preprocessor_fits_train_only_and_transforms_test() -> None:
    df = _make_synthetic_h2(240)
    train_df = df.iloc[:192].copy()
    test_df = df.iloc[192:].copy()

    # Inject extreme values, missing values, and unseen categories ONLY into test_df
    test_df["Adults"] = 9999
    test_df["Children"] = np.nan
    test_df["Country"] = pd.Series(["UNSEEN_LAND"] * len(test_df), index=test_df.index)
    test_df["Meal"] = pd.Series(["UNSEEN_MEAL"] * len(test_df), index=test_df.index)
    test_df["Agent"] = pd.Series(["NULL"] * len(test_df), index=test_df.index)

    for task in ("regression", "classification", "clustering"):
        pipe = build_preprocessor(task)
        y_train = train_df["IsCanceled"] if task == "classification" else None

        X_train_out = pipe.fit_transform(train_df, y_train)
        X_test_out = pipe.transform(test_df)

        assert X_train_out.shape[0] == len(train_df)
        assert X_test_out.shape[0] == len(test_df)
        assert X_train_out.shape[1] == X_test_out.shape[1]
        assert not np.isnan(X_train_out).any()
        assert not np.isnan(X_test_out).any()

        # Verify StandardScaler learned statistics strictly from train_df (not polluted by test_df Adults=9999)
        ct = pipe.named_steps["preprocessor"]
        reg_num_pipe = ct.named_transformers_["regular_num"]
        reg_slice = ct.output_indices_["regular_num"]
        assert (reg_slice.stop - reg_slice.start) > 0
        scaler = reg_num_pipe.named_steps["scaler"]
        # Train mean of Adults is ~2.0, whereas full dataset mean would exceed 2000
        assert np.all(scaler.mean_ < 2020.0)
        adults_col_idx = list(reg_num_pipe[:-1].get_feature_names_out()).index("Adults")
        assert np.isclose(scaler.mean_[adults_col_idx], train_df["Adults"].mean())

    # Tree-based option: scale=False skips StandardScaler cleanly
    tree_pipe = build_preprocessor("regression", scale=False)
    tree_out = tree_pipe.fit_transform(train_df)
    assert tree_out.shape[0] == len(train_df)
    assert "scaler" not in tree_pipe.named_steps["preprocessor"].named_transformers_["regular_num"].named_steps


def test_pca_and_lda_fitted_strictly_on_training_folds_inside_pipeline() -> None:
    df = _make_synthetic_h2(220)
    train_df = df.iloc[:176].copy()
    test_df = df.iloc[176:].copy()
    y_train = train_df["IsCanceled"].to_numpy()

    # Corrupt test_df numeric distribution heavily to detect any leakage into PCA / LDA fit
    test_df_shifted = test_df.copy()
    test_df_shifted["LeadTime"] = 1_000_000
    test_df_shifted["Adults"] = 50_000

    # 1. PCA inside Pipeline (placed after scaling)
    pca_pipe_a = build_preprocessor("regression", pca=5)
    pca_pipe_b = build_preprocessor("regression", pca=5)
    assert list(pca_pipe_a.named_steps.keys())[-2:] == ["preprocessor", "pca"]

    pca_pipe_a.fit(train_df)
    pca_pipe_b.fit(train_df)  # Fit on train only; transforming clean vs shifted test must not alter PCA components
    _ = pca_pipe_a.transform(test_df)
    out_shifted = pca_pipe_b.transform(test_df_shifted)
    assert out_shifted.shape == (len(test_df), 5)
    assert np.allclose(
        pca_pipe_a.named_steps["pca"].components_,
        pca_pipe_b.named_steps["pca"].components_,
    )
    assert np.allclose(
        pca_pipe_a.named_steps["pca"].mean_,
        pca_pipe_b.named_steps["pca"].mean_,
    )

    # 2. LDA inside Pipeline (classification binary target -> 1 discriminant component, fitted per CV fold)
    lda_clf = Pipeline([
        ("prep", build_preprocessor("classification", lda=True)),
        ("model", LogisticRegression(random_state=42)),
    ])
    assert list(lda_clf.named_steps["prep"].named_steps.keys())[-2:] == ["preprocessor", "lda"]

    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    cv_res = cross_validate(
        lda_clf,
        train_df,
        y_train,
        cv=cv,
        scoring="roc_auc",
        return_estimator=True,
    )
    assert len(cv_res["estimator"]) == 4

    # Verify each fold's LDA and scaler were fitted ONLY on that fold's training subset
    for (fold_train_idx, _), fitted_est in zip(cv.split(train_df, y_train), cv_res["estimator"]):
        fold_train = train_df.iloc[fold_train_idx]
        ct = fitted_est.named_steps["prep"].named_steps["preprocessor"]
        reg_pipe = ct.named_transformers_["regular_num"]
        scaler = reg_pipe.named_steps["scaler"]
        adults_idx = list(reg_pipe[:-1].get_feature_names_out()).index("Adults")
        assert np.isclose(scaler.mean_[adults_idx], fold_train["Adults"].mean())

        lda_step = fitted_est.named_steps["prep"].named_steps["lda"]
        transformed_fold = fitted_est.named_steps["prep"].transform(fold_train)
        assert transformed_fold.shape == (len(fold_train), 1)
        assert lda_step.priors_.shape == (2,)


def test_splits_json_zero_overlap_and_tuning_guardrails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    df = _make_synthetic_h2(200)
    splits_file = tmp_path / "splits.json"

    payload = create_and_save_splits(df, splits_path=splits_file)
    loaded = load_splits(splits_file)
    assert payload == loaded

    train_idx = set(loaded["train_indices"])
    test_idx = set(loaded["test_indices"])
    assert len(train_idx & test_idx) == 0
    assert len(train_idx) + len(test_idx) == len(df)
    assert len(test_idx) == 40  # exact 20% of 200

    # Verify locked behavior: calling create_and_save_splits again with overwrite=False preserves exact indices
    again = create_and_save_splits(_make_synthetic_h2(200, seed=99), splits_path=splits_file, overwrite=False)
    assert again["test_indices"] == loaded["test_indices"]

    train_df, test_df = get_train_test_split(df, splits_path=splits_file)
    assert set(train_df.index).isdisjoint(set(test_df.index))

    # Point config paths.splits to tmp splits_file to verify tune() blocks test-set leakage
    import src.tuning.runner as runner_mod

    orig_load_cfg = runner_mod.load_config

    def _patched_cfg():
        c = orig_load_cfg()
        c.setdefault("paths", {})["splits"] = str(splits_file)
        return c

    monkeypatch.setattr(runner_mod, "load_config", _patched_cfg)

    clf_pipe = Pipeline([
        ("prep", build_preprocessor("classification")),
        ("model", LogisticRegression(max_iter=500, random_state=42)),
    ])
    cv = get_cv_splitter("classification", n_splits=3)

    # Passing locked test_df or full df to tune() must raise ValueError
    with pytest.raises(ValueError, match="Test-set leakage blocked"):
        tune(clf_pipe, None, test_df, test_df["IsCanceled"], "roc_auc", cv, method="grid")
    with pytest.raises(ValueError, match="Test-set leakage blocked"):
        tune(clf_pipe, None, df, df["IsCanceled"], "roc_auc", cv, method="grid")

    # Passing train_df only succeeds and reads logistic_regression search space from config.yaml
    res = tune(clf_pipe, None, train_df, train_df["IsCanceled"], "roc_auc", cv, method="grid")
    assert set(res.keys()) == {"best_params", "best_estimator", "cv_mean", "cv_std", "search_time_sec"}
    assert "model__C" in res["best_params"]
    assert 0.0 <= res["cv_mean"] <= 1.0


def test_eda_tables_and_figures_and_rare_category_grouper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.data.eda as eda_mod
    from src.preprocessing.clean import RareCategoryGrouper, engineer_features

    df = _make_synthetic_h2(150)

    # Verify T4 rare-category grouper (< 1% on train -> 'Other', unseen on test -> 'Other')
    train_cat = pd.DataFrame({"Country": ["PRT"] * 99 + ["TINY"]})
    test_cat = pd.DataFrame({"Country": ["PRT", "TINY", "BRAND_NEW"]})
    grouper = RareCategoryGrouper(min_freq=0.02).fit(train_cat)
    transformed = grouper.transform(test_cat)
    assert list(transformed["Country"]) == ["PRT", "Other", "Other"]

    # Verify T4 engineered features
    eng = engineer_features(df.head(5))
    for col in ("total_nights", "total_guests", "has_children", "arrival_month_num", "is_weekend_heavy"):
        assert col in eng.columns

    # Verify T3 EDA summary tables and figures in an isolated tmp directory
    tables_dir = tmp_path / "tables"
    figs_dir = tmp_path / "figures" / "eda"
    tables_dir.mkdir(parents=True)
    figs_dir.mkdir(parents=True)
    monkeypatch.setattr(eda_mod, "_resolve_output_dirs", lambda: (tables_dir, figs_dir))

    res = eda_mod.run_eda(raw=df)
    assert res["summary_table"].exists()
    assert res["invalid_values_table"].exists()
    assert res["skewness_table"].exists()
    assert len(res["figures"]) == 6
    assert all(p.exists() for p in res["figures"])
