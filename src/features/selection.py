"""Shared Feature Selection Interface & Leakage Guardrails across Tasks.

Owners:
- M2 (Regression — ADR): review/finalize ``FEATURES["regression"]`` (Task T7).
- M3 (Classification — IsCanceled): review/finalize ``FEATURES["classification"]`` (Task T10).
- M4 (Clustering — Customer/Booking Segmentation): review/finalize ``FEATURES["clustering"]`` (Task T17).

Mandatory Leakage Exclusions:
- ``ReservationStatus`` and ``ReservationStatusDate`` MUST NEVER be included in any task
  because they directly encode the final post-stay / post-cancellation outcome.
- ``IsCanceled`` is excluded from ``regression`` (unknown at booking time) and ``clustering``
  (unsupervised segmentation must exclude outcomes), and is the target ``y`` for ``classification``.
- ``ADR`` is excluded from ``regression`` (it is the target ``y`` for regression). For
  ``classification`` and ``clustering``, ``ADR`` is included as a booking-time quoted rate
  placeholder — M3 and M4 must document and justify their final decision on ``ADR``,
  ``AssignedRoomType``, ``BookingChanges``, ``DaysInWaitingList``, ``RequiredCarParkingSpaces``,
  and ``TotalOfSpecialRequests``.
"""

from __future__ import annotations

from src.config import load_config

BANNED_ALL_TASKS: frozenset[str] = frozenset({
    "ReservationStatus",
    "ReservationStatusDate",
})

TASK_TARGETS: dict[str, str | None] = {
    "regression": "ADR",
    "classification": "IsCanceled",
    "clustering": None,
}

# Shared Day-1 Feature Interface consumed by src/preprocessing/build.py.
# Note for M2, M3, M4:
# - Lifecycle/post-booking fields (AssignedRoomType, BookingChanges, RequiredCarParkingSpaces,
#   TotalOfSpecialRequests) are excluded by default to prevent post-booking leakage; justify in
#   your task's leakage audit if modifying any entry.
FEATURES: dict[str, list[str]] = {
    # M2 (ADR Regression): excludes target ADR, outcome IsCanceled, and ReservationStatus*
    "regression": [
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
        "DepositType",
        "Agent",
        "Company",
        "DaysInWaitingList",
        "CustomerType",
    ],
    # M3 (IsCanceled Classification): excludes target IsCanceled and ReservationStatus*;
    # M3 to confirm/justify quoted ADR and DaysInWaitingList at booking prediction point.
    "classification": [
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
        "DepositType",
        "Agent",
        "Company",
        "DaysInWaitingList",
        "CustomerType",
        "ADR",
    ],
    # M4 (Clustering): booking/customer attributes only; excludes IsCanceled, ReservationStatus*,
    # and high-cardinality IDs that distort Euclidean distance. M4 to finalize & justify subset.
    "clustering": [
        "LeadTime",
        "StaysInWeekendNights",
        "StaysInWeekNights",
        "Adults",
        "Children",
        "Babies",
        "IsRepeatedGuest",
        "ADR",
        "MarketSegment",
        "CustomerType",
        "DepositType",
        "Meal",
    ],
}


def validate_task_features(task: str, features: list[str] | None = None) -> list[str]:
    """Return validated feature list for ``task``, raising ValueError on any leakage column."""
    if task not in FEATURES:
        raise ValueError(f"Unknown task {task!r}. Expected one of {sorted(FEATURES)}.")

    selected = list(FEATURES[task] if features is None else features)
    leaked_status = BANNED_ALL_TASKS.intersection(selected)
    if leaked_status:
        raise ValueError(
            f"Leakage error in task={task!r}: status columns {sorted(leaked_status)} are forbidden."
        )

    if task in {"regression", "clustering"} and "IsCanceled" in selected:
        raise ValueError(f"Leakage error in task={task!r}: 'IsCanceled' must be excluded.")

    if task == "classification" and "IsCanceled" in selected:
        raise ValueError("Target 'IsCanceled' cannot appear in classification input features.")

    if task == "regression" and "ADR" in selected:
        raise ValueError("Target 'ADR' cannot appear in regression input features.")

    return selected


# ---------------------------------------------------------------------------
# Existing Milestone 1 definitions preserved for backward compatibility
# ---------------------------------------------------------------------------

NUMERIC_BASE = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "ArrivalDayOfWeek", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "DaysInWaitingList", "HasCompany",
]

CATEGORICAL_BASE = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel", "ReservedRoomType",
    "DepositType", "Agent", "CustomerType",
]

CLUSTER_LOG_COLUMNS = ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "ADR"]
CLUSTER_PLAIN_COLUMNS = ["Adults", "Children", "IsRepeatedGuest"]
CLUSTER_CATEGORICAL = ["MarketSegment", "CustomerType"]

DERIVED_FROM = {
    "ArrivalDayOfWeek": ["ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth"],
    "HasCompany": ["Company"],
}

DECISIONS = [
    ("IsCanceled", "target", "exclude", "exclude", "Final outcome. Target of Task B; unknown at the prediction point for Task A and Task C."),
    ("LeadTime", "use", "use", "use", "Known when the booking enters the PMS."),
    ("ArrivalDateYear", "use", "use", "exclude", "Stay date is fixed at booking. Not a segment-defining attribute for clustering."),
    ("ArrivalDateMonth", "use", "use", "exclude", "Stay date is fixed at booking. One-hot encoded so seasonality is not forced to be linear. Not used in clustering."),
    ("ArrivalDateWeekNumber", "use", "use", "exclude", "Stay date is fixed at booking."),
    ("ArrivalDateDayOfMonth", "use", "use", "exclude", "Stay date is fixed at booking."),
    ("StaysInWeekendNights", "use", "use", "use", "Requested stay length is part of the booking."),
    ("StaysInWeekNights", "use", "use", "use", "Requested stay length is part of the booking."),
    ("Adults", "use", "use", "use", "Party size declared at booking."),
    ("Children", "use", "use", "use", "Party size declared at booking."),
    ("Babies", "use", "use", "exclude", "Declared at booking. Almost always zero, so useless for distance-based clustering."),
    ("Meal", "use", "use", "exclude", "Chosen at booking. Low information for segmentation."),
    ("Country", "use", "use", "exclude", "Known at booking. 166 levels would dominate the distance in clustering."),
    ("MarketSegment", "use", "use", "use", "Known at booking."),
    ("DistributionChannel", "use", "use", "exclude", "Known at booking. Overlaps with MarketSegment for clustering."),
    ("IsRepeatedGuest", "use", "use", "use", "Guest history is known before the booking."),
    ("PreviousCancellations", "use", "use", "exclude", "Refers to earlier bookings, not this one. Heavily zero inflated for clustering."),
    ("PreviousBookingsNotCanceled", "use", "use", "exclude", "Refers to earlier bookings, not this one. Heavily zero inflated for clustering."),
    ("ReservedRoomType", "use", "use", "exclude", "Room requested at booking."),
    ("AssignedRoomType", "exclude", "exclude", "exclude", "Assigned at or near check-in. Rarely differs from ReservedRoomType for canceled bookings, so it leaks the outcome."),
    ("BookingChanges", "exclude", "exclude", "exclude", "Counts amendments up to check-in or cancellation, so it keeps growing after the prediction point."),
    ("DepositType", "use", "use", "exclude", "Known at booking. 97% of Non Refund bookings (99.8% before duplicate removal) were canceled, so it would make clusters mirror the outcome."),
    ("Agent", "use", "use", "exclude", "Known at booking. NULL means no agent. 224 levels."),
    ("Company", "use", "use", "exclude", "Known at booking. 95% NULL, so only the HasCompany flag is used."),
    ("DaysInWaitingList", "use", "use", "exclude", "Fixed by the time the booking is confirmed, which is the prediction point."),
    ("CustomerType", "use", "use", "use", "Known at booking."),
    ("ADR", "use", "target", "use", "Quoted rate for the booking. Target of Task A."),
    ("RequiredCarParkingSpaces", "exclude", "exclude", "exclude", "Zero for every canceled booking in the data, so it is recorded only for guests who arrive."),
    ("TotalOfSpecialRequests", "exclude", "exclude", "exclude", "Requests accumulate after booking and are far fewer for canceled bookings."),
    ("ReservationStatus", "exclude", "exclude", "exclude", "Final status. Directly encodes IsCanceled."),
    ("ReservationStatusDate", "exclude", "exclude", "exclude", "Date of the final status. Equals the cancellation date for canceled bookings."),
]


def source_columns(features):
    cols = set()
    for f in features:
        cols.update(DERIVED_FROM.get(f, [f]))
    return cols


def get_features(task):
    if task == "classification":
        return NUMERIC_BASE + ["ADR"], list(CATEGORICAL_BASE)
    if task == "regression":
        return list(NUMERIC_BASE), list(CATEGORICAL_BASE)
    raise ValueError(task)


def get_target(task):
    return {"classification": "IsCanceled", "regression": "ADR"}[task]


def task_frame(df, task):
    if task == "regression":
        cfg = load_config()
        return df[df["ADR"] > cfg["regression"]["adr_min_exclusive"]]
    return df
