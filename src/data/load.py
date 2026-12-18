"""Task T2 — Data Loading, Schema Verification, and Type Casting for City Hotel (H2)."""

from __future__ import annotations

from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

from src.config import ROOT, load_config

EXPECTED_SHAPE: tuple[int, int] = (79330, 31)

SOURCE_COLUMNS: tuple[str, ...] = (
    "IsCanceled",
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateMonth",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "ReservedRoomType",
    "AssignedRoomType",
    "BookingChanges",
    "DepositType",
    "Agent",
    "Company",
    "DaysInWaitingList",
    "CustomerType",
    "ADR",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
    "ReservationStatus",
    "ReservationStatusDate",
)

# Exact source label -> snake_case mapping for README / report documentation and optional renaming
COLUMN_MAPPING: dict[str, str] = {
    "IsCanceled": "is_canceled",
    "LeadTime": "lead_time",
    "ArrivalDateYear": "arrival_date_year",
    "ArrivalDateMonth": "arrival_date_month",
    "ArrivalDateWeekNumber": "arrival_date_week_number",
    "ArrivalDateDayOfMonth": "arrival_date_day_of_month",
    "StaysInWeekendNights": "stays_in_weekend_nights",
    "StaysInWeekNights": "stays_in_week_nights",
    "Adults": "adults",
    "Children": "children",
    "Babies": "babies",
    "Meal": "meal",
    "Country": "country",
    "MarketSegment": "market_segment",
    "DistributionChannel": "distribution_channel",
    "IsRepeatedGuest": "is_repeated_guest",
    "PreviousCancellations": "previous_cancellations",
    "PreviousBookingsNotCanceled": "previous_bookings_not_canceled",
    "ReservedRoomType": "reserved_room_type",
    "AssignedRoomType": "assigned_room_type",
    "BookingChanges": "booking_changes",
    "DepositType": "deposit_type",
    "Agent": "agent",
    "Company": "company",
    "DaysInWaitingList": "days_in_waiting_list",
    "CustomerType": "customer_type",
    "ADR": "adr",
    "RequiredCarParkingSpaces": "required_car_parking_spaces",
    "TotalOfSpecialRequests": "total_of_special_requests",
    "ReservationStatus": "reservation_status",
    "ReservationStatusDate": "reservation_status_date",
}

CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "AssignedRoomType",
    "DepositType",
    "Agent",
    "Company",
    "CustomerType",
    "ReservationStatus",
)

NULL_STRING_COLUMNS: tuple[str, ...] = ("Agent", "Company")


def _resolve_dataset_path(csv_path: str | Path | None = None) -> Path:
    """Resolve dataset file path relative to project root using config.yaml defaults."""
    if csv_path is not None:
        p = Path(csv_path)
        return p if p.is_absolute() else Path(ROOT) / p
    cfg = load_config()
    rel = cfg.get("paths", {}).get("dataset") or cfg.get("data", {}).get("raw_path", "data/H2.csv")
    return Path(ROOT) / rel


def download_h2(url: str | None = None, dest_path: str | Path | None = None) -> Path:
    """Download H2.csv from the configured mirror URL into data/H2.csv."""
    cfg = load_config()
    download_url = (
        url
        or cfg.get("paths", {}).get("download_url")
        or cfg.get("data", {}).get("url")
        or "https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv"
    )
    target = _resolve_dataset_path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(download_url, target)
    return target


def verify_schema(df: pd.DataFrame) -> None:
    """Assert H2.csv matches expected (79330, 31) shape and exact source column labels."""
    cfg = load_config()
    expected_rows = int(cfg.get("data", {}).get("expected_rows", EXPECTED_SHAPE[0]))
    expected_cols = int(cfg.get("data", {}).get("expected_columns", EXPECTED_SHAPE[1]))
    expected_shape = (expected_rows, expected_cols)

    assert df.shape == expected_shape, (
        f"Schema mismatch: expected shape {expected_shape}, got {df.shape}."
    )
    actual_cols = tuple(df.columns)
    assert actual_cols == SOURCE_COLUMNS, (
        f"Column names do not match source labels.\n"
        f"Missing: {sorted(set(SOURCE_COLUMNS) - set(actual_cols))}\n"
        f"Unexpected: {sorted(set(actual_cols) - set(SOURCE_COLUMNS))}"
    )


def cast_h2_types(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace, convert 'NULL' strings in Agent/Company to NaN, and cast categoricals."""
    out = df.copy()

    for col in out.columns:
        if pd.api.types.is_object_dtype(out[col]) or pd.api.types.is_string_dtype(out[col]):
            stripped = out[col].astype("string").str.strip()
            stripped = stripped.replace({"NULL": pd.NA, "null": pd.NA, "": pd.NA})
            out[col] = stripped.astype(object).where(stripped.notna(), np.nan)

    for col in NULL_STRING_COLUMNS:
        if col in out.columns:
            series = out[col]
            mask = series.astype(str).str.strip().isin({"NULL", "null", "nan", "None", "<NA>"})
            out[col] = series.where(~(series.isna() | mask), np.nan)

    for col in CATEGORICAL_COLUMNS:
        if col in out.columns:
            out[col] = out[col].astype("category")

    return out


def format_column_mapping() -> str:
    """Return a Markdown table mapping H2 source column names to snake_case names."""
    lines = [
        "| Source Label | `snake_case` Name |",
        "|---|---|",
    ]
    for src, snake in COLUMN_MAPPING.items():
        lines.append(f"| `{src}` | `{snake}` |")
    return "\n".join(lines)


def print_column_mapping() -> None:
    """Print the source-label to snake_case mapping table for README/report inclusion."""
    print(format_column_mapping())


def load_h2(
    csv_path: str | Path | None = None,
    *,
    rename_snake_case: bool = False,
    auto_download: bool = True,
) -> pd.DataFrame:
    """Load City Hotel H2.csv, verify (79330, 31) schema, normalize 'NULL's, and cast types.

    Parameters
    ----------
    csv_path:
        Optional path override; defaults to ``paths.dataset`` in ``config.yaml`` (``data/H2.csv``).
    rename_snake_case:
        If ``True``, rename columns using :data:`COLUMN_MAPPING` after schema verification.
    auto_download:
        If ``True`` and the CSV file is missing locally, download it from ``paths.download_url``.
    """
    target = _resolve_dataset_path(csv_path)
    if not target.exists():
        if not auto_download:
            raise FileNotFoundError(f"H2 dataset not found at {target}")
        download_h2(dest_path=target)

    raw_df = pd.read_csv(target, dtype={"Agent": "object", "Company": "object"})
    verify_schema(raw_df)
    typed_df = cast_h2_types(raw_df)

    if rename_snake_case:
        typed_df = typed_df.rename(columns=COLUMN_MAPPING)

    return typed_df


if __name__ == "__main__":
    df_loaded = load_h2()
    print(f"Loaded H2 dataset successfully: shape={df_loaded.shape}")
    print_column_mapping()
