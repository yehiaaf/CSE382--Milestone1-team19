"""Task T3 — Exploratory Data Analysis (Summary Tables & EDA Figures) for City Hotel (H2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import ROOT, load_config
from src.data.load import CATEGORICAL_COLUMNS, cast_h2_types, load_h2

MONTH_ORDER: list[str] = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

LOG_TRANSFORM_CANDIDATES: frozenset[str] = frozenset({
    "LeadTime",
    "ADR",
    "DaysInWaitingList",
})


def _resolve_output_dirs() -> tuple[Path, Path]:
    """Return (tables_dir, eda_figures_dir) from config.yaml and create them if missing."""
    cfg = load_config()
    paths_cfg = cfg.get("paths", {})
    tables_dir = Path(ROOT) / paths_cfg.get("tables_dir", "outputs/tables/")
    eda_fig_dir = Path(ROOT) / paths_cfg.get("eda_figures_dir", "outputs/figures/eda/")
    tables_dir.mkdir(parents=True, exist_ok=True)
    eda_fig_dir.mkdir(parents=True, exist_ok=True)
    return tables_dir, eda_fig_dir


def build_eda_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build per-column summary covering dtypes, missingness, duplicates, cardinality, and skew."""
    cfg = load_config()
    configured_skew = set(
        cfg.get("cleaning", {}).get("skewed_features", list(LOG_TRANSFORM_CANDIDATES))
    ) | set(LOG_TRANSFORM_CANDIDATES)

    dup_count = int(df.duplicated().sum())
    dup_pct = round(100.0 * dup_count / max(len(df), 1), 2)

    rows: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        is_cat = (
            isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or col in CATEGORICAL_COLUMNS
        )
        is_num = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)

        missing_count = int(series.isna().sum())
        missing_pct = round(100.0 * missing_count / max(len(df), 1), 4)
        cardinality = int(series.nunique(dropna=True))

        skew_val: float | None = None
        if is_num and col != "IsCanceled":
            skew_val = round(float(series.dropna().skew()), 4)

        rows.append({
            "column": col,
            "dtype": str(series.dtype),
            "is_categorical": bool(is_cat),
            "cardinality": cardinality if is_cat else int(series.nunique(dropna=True)),
            "categorical_cardinality": cardinality if is_cat else np.nan,
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "dataset_duplicate_rows": dup_count,
            "dataset_duplicate_pct": dup_pct,
            "skewness": skew_val if skew_val is not None else np.nan,
            "log_transform_candidate": bool(col in configured_skew),
        })

    return pd.DataFrame(rows)


def build_invalid_values_table(df: pd.DataFrame) -> pd.DataFrame:
    """Flag domain-invalid values, missing fields, and extreme ADR outliers."""
    cfg = load_config()
    adr_extreme_cutoff = float(cfg.get("data", {}).get("adr_max", 1000))

    children_filled = pd.to_numeric(df["Children"], errors="coerce").fillna(0)
    total_guests = df["Adults"] + children_filled + df["Babies"]
    total_nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]

    adr_pos = df.loc[df["ADR"] > 0, "ADR"]
    q1, q3 = float(adr_pos.quantile(0.25)), float(adr_pos.quantile(0.75))
    iqr_upper = q3 + 3.0 * (q3 - q1)

    meal_str = df["Meal"].astype(str).str.strip()
    dist_str = df["DistributionChannel"].astype(str).str.strip()

    issues = [
        ("exact_duplicate_rows", "Exact duplicate rows across all 31 columns", int(df.duplicated().sum())),
        ("adr_non_positive", "ADR <= 0 (free/complimentary or invalid negative rate)", int((df["ADR"] <= 0).sum())),
        ("adr_negative", "ADR < 0 (strictly negative rate)", int((df["ADR"] < 0).sum())),
        ("adr_zero", "ADR == 0 (zero daily rate)", int((df["ADR"] == 0).sum())),
        ("adr_extreme_above_cutoff", f"Extreme ADR > {adr_extreme_cutoff:g}", int((df["ADR"] > adr_extreme_cutoff).sum())),
        ("adr_extreme_iqr_3x", f"Extreme ADR > Q3 + 3*IQR ({iqr_upper:.2f})", int((df["ADR"] > iqr_upper).sum())),
        ("zero_total_guests", "Bookings with 0 Adults + 0 Children + 0 Babies", int((total_guests == 0).sum())),
        ("zero_total_nights", "Bookings with 0 weekend nights + 0 week nights", int((total_nights == 0).sum())),
        ("undefined_meal", "Meal == 'Undefined'", int((meal_str == "Undefined").sum())),
        ("undefined_distribution_channel", "DistributionChannel == 'Undefined'", int((dist_str == "Undefined").sum())),
        ("nan_children", "Missing (NaN) values in Children", int(df["Children"].isna().sum())),
        ("missing_country", "Missing (NaN) values in Country", int(df["Country"].isna().sum())),
        ("null_agent", "Missing ('NULL' -> NaN) values in Agent", int(df["Agent"].isna().sum())),
        ("null_company", "Missing ('NULL' -> NaN) values in Company", int(df["Company"].isna().sum())),
    ]

    out = pd.DataFrame(issues, columns=["flag", "description", "count"])
    out["pct_of_rows"] = (100.0 * out["count"] / max(len(df), 1)).round(4)
    return out


def build_skewness_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute skewness for numeric columns and mark log-transform candidates."""
    cfg = load_config()
    candidates = set(
        cfg.get("cleaning", {}).get("skewed_features", list(LOG_TRANSFORM_CANDIDATES))
    ) | set(LOG_TRANSFORM_CANDIDATES)

    num_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
        and c != "IsCanceled"
    ]
    rows = []
    for col in num_cols:
        series = df[col].dropna()
        skew_val = float(series.skew())
        rows.append({
            "column": col,
            "mean": round(float(series.mean()), 4),
            "median": round(float(series.median()), 4),
            "std": round(float(series.std()), 4),
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
            "skewness": round(skew_val, 4),
            "highly_skewed_abs_gt_1": abs(skew_val) > 1.0,
            "log_transform_candidate": col in candidates,
        })
    return pd.DataFrame(rows).sort_values("skewness", ascending=False).reset_index(drop=True)


def plot_eda_figures(df: pd.DataFrame, eda_fig_dir: Path) -> list[Path]:
    """Generate and save all T3 distribution and cancellation-rate breakdown plots."""
    sns.set_theme(style="whitegrid")
    saved: list[Path] = []

    # 1. LeadTime distribution (histogram, log1p histogram, boxplot)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    sns.histplot(df["LeadTime"].dropna(), bins=60, ax=axes[0], color="#2b5c8f")
    axes[0].set_title("LeadTime Histogram (Days)")
    axes[0].set_xlabel("LeadTime")
    sns.histplot(np.log1p(df["LeadTime"].clip(lower=0).dropna()), bins=50, ax=axes[1], color="#388e3c")
    axes[1].set_title("log1p(LeadTime) Histogram")
    axes[1].set_xlabel("log(1 + LeadTime)")
    sns.boxplot(x=df["LeadTime"].dropna(), ax=axes[2], color="#90caf9")
    axes[2].set_title("LeadTime Boxplot")
    fig.tight_layout()
    p_lead = eda_fig_dir / "lead_time_distribution.png"
    fig.savefig(p_lead, dpi=150)
    plt.close(fig)
    saved.append(p_lead)

    # 2. ADR distribution (histogram clipped for readability, log1p positive ADR, boxplot)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    adr_clipped = df["ADR"].dropna().clip(lower=0, upper=500)
    sns.histplot(adr_clipped, bins=60, ax=axes[0], color="#2b5c8f")
    axes[0].set_title("ADR Histogram (Clipped at 500)")
    axes[0].set_xlabel("ADR")
    adr_pos = df.loc[df["ADR"] > 0, "ADR"].dropna()
    sns.histplot(np.log1p(adr_pos), bins=50, ax=axes[1], color="#388e3c")
    axes[1].set_title("log1p(ADR) Histogram (ADR > 0)")
    axes[1].set_xlabel("log(1 + ADR)")
    sns.boxplot(x=adr_clipped, ax=axes[2], color="#ffcc80")
    axes[2].set_title("ADR Boxplot (Clipped at 500)")
    fig.tight_layout()
    p_adr = eda_fig_dir / "adr_distribution.png"
    fig.savefig(p_adr, dpi=150)
    plt.close(fig)
    saved.append(p_adr)

    # 3. Stay lengths distributions (histograms & boxplots)
    total_nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    stay_specs = [
        ("StaysInWeekendNights", df["StaysInWeekendNights"], "#5c6bc0"),
        ("StaysInWeekNights", df["StaysInWeekNights"], "#26a69a"),
        ("TotalStayNights", total_nights, "#ef6c00"),
    ]
    for idx, (label, series, color) in enumerate(stay_specs):
        clipped = series.dropna().clip(upper=20)
        sns.histplot(clipped, discrete=True, ax=axes[0, idx], color=color)
        axes[0, idx].set_title(f"{label} Histogram (<=20)")
        axes[0, idx].set_xlabel(label)
        sns.boxplot(x=series.dropna(), ax=axes[1, idx], color=color)
        axes[1, idx].set_title(f"{label} Boxplot")
        axes[1, idx].set_xlabel(label)
    fig.tight_layout()
    p_stays = eda_fig_dir / "stay_lengths_distribution.png"
    fig.savefig(p_stays, dpi=150)
    plt.close(fig)
    saved.append(p_stays)

    # 4. Cancellation rate by ArrivalDateMonth
    month_series = df["ArrivalDateMonth"].astype(str)
    month_stats = (
        df.assign(ArrivalDateMonth=month_series)
        .groupby("ArrivalDateMonth", observed=False)["IsCanceled"]
        .agg(["mean", "count"])
        .reindex([m for m in MONTH_ORDER if m in set(month_series)])
    )
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(month_stats.index, month_stats["mean"] * 100.0, color="#c62828")
    for bar, pct in zip(bars, month_stats["mean"] * 100.0):
        if pd.notna(pct):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6, f"{pct:.1f}%", ha="center", fontsize=8)
    ax.set_title("Cancellation Rate by Arrival Month")
    ax.set_ylabel("Cancellation Rate (%)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    p_month = eda_fig_dir / "cancellation_rate_by_month.png"
    fig.savefig(p_month, dpi=150)
    plt.close(fig)
    saved.append(p_month)

    # 5. Cancellation rate by MarketSegment
    seg_stats = (
        df.assign(MarketSegment=df["MarketSegment"].astype(str))
        .groupby("MarketSegment", observed=False)["IsCanceled"]
        .agg(["mean", "count"])
        .sort_values("mean", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(seg_stats.index, seg_stats["mean"] * 100.0, color="#ad1457")
    for bar, pct, cnt in zip(bars, seg_stats["mean"] * 100.0, seg_stats["count"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{pct:.1f}%\n(n={cnt})", ha="center", fontsize=7.5)
    ax.set_title("Cancellation Rate by Market Segment")
    ax.set_ylabel("Cancellation Rate (%)")
    ax.set_ylim(0, 110)
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    p_seg = eda_fig_dir / "cancellation_rate_by_market_segment.png"
    fig.savefig(p_seg, dpi=150)
    plt.close(fig)
    saved.append(p_seg)

    # 6. Cancellation rate by DepositType
    dep_stats = (
        df.assign(DepositType=df["DepositType"].astype(str))
        .groupby("DepositType", observed=False)["IsCanceled"]
        .agg(["mean", "count"])
        .sort_values("mean", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(dep_stats.index, dep_stats["mean"] * 100.0, color="#6a1b9a")
    for bar, pct, cnt in zip(bars, dep_stats["mean"] * 100.0, dep_stats["count"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{pct:.1f}% (n={cnt})", ha="center", fontsize=8.5)
    ax.set_title("Cancellation Rate by Deposit Type")
    ax.set_ylabel("Cancellation Rate (%)")
    ax.set_ylim(0, 110)
    fig.tight_layout()
    p_dep = eda_fig_dir / "cancellation_rate_by_deposit_type.png"
    fig.savefig(p_dep, dpi=150)
    plt.close(fig)
    saved.append(p_dep)

    return saved


def run_eda(
    raw: pd.DataFrame | None = None,
    clean: pd.DataFrame | None = None,
    log: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Execute Task T3 EDA, saving summary tables to outputs/tables/ and plots to outputs/figures/eda/.

    Accepts optional ``(raw, clean, log)`` arguments for backward compatibility with existing callers,
    or loads ``data/H2.csv`` via :func:`load_h2` when invoked with no arguments.
    """
    tables_dir, eda_fig_dir = _resolve_output_dirs()
    df = cast_h2_types(raw) if raw is not None else load_h2()

    summary_df = build_eda_summary_table(df)
    invalid_df = build_invalid_values_table(df)
    skew_df = build_skewness_table(df)

    summary_path = tables_dir / "eda_summary.csv"
    invalid_path = tables_dir / "eda_invalid_values.csv"
    skew_path = tables_dir / "eda_skewness.csv"

    summary_df.to_csv(summary_path, index=False)
    invalid_df.to_csv(invalid_path, index=False)
    skew_df.to_csv(skew_path, index=False)

    if log is not None:
        log.to_csv(tables_dir / "cleaning_log.csv", index=False)
    if clean is not None:
        overview = pd.DataFrame([
            ("rows in H2.csv", len(df)),
            ("columns", df.shape[1]),
            ("exact duplicate rows", int(df.duplicated().sum())),
            ("duplicate share (%)", round(100.0 * float(df.duplicated().mean()), 2)),
            ("rows after cleaning", len(clean)),
            ("canceled share, raw (%)", round(100.0 * float(df["IsCanceled"].mean()), 2)),
            ("canceled share, cleaned (%)", round(100.0 * float(clean["IsCanceled"].mean()), 2)),
        ], columns=["item", "value"])
        overview.to_csv(tables_dir / "eda_overview.csv", index=False)

    figure_paths = plot_eda_figures(df, eda_fig_dir)
    return {
        "summary_table": summary_path,
        "invalid_values_table": invalid_path,
        "skewness_table": skew_path,
        "figures": figure_paths,
    }


if __name__ == "__main__":
    results = run_eda()
    print(f"Saved EDA summary table: {results['summary_table']}")
    print(f"Saved invalid values table: {results['invalid_values_table']}")
    print(f"Saved skewness table: {results['skewness_table']}")
    print(f"Saved {len(results['figures'])} EDA figures to {results['figures'][0].parent}")
