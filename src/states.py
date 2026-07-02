import math
from typing import Any, Mapping

import numpy as np
import pandas as pd

try:
    from configs.config import (
        LOYALTY_STATES,
        MEMBER_ID_COL,
        OBSERVATION_DATE_COL,
        TARGET_COL,
    )
except Exception:  # pragma: no cover - lets the module run in ad hoc notebooks
    MEMBER_ID_COL = "member_id"
    OBSERVATION_DATE_COL = "observation_date"
    TARGET_COL = "loyalty_state"
    LOYALTY_STATES = [
        "Plateau Cruiser",
        "Silent Accumulator",
        "New & Uncertain",
        "Lapse Risk",
        "Redemption Hunter",
        "Momentum Builder",
        "Brand Advocate",
        "Value Maximizer",
        "Program Skeptic",
        "Win-Back Target",
    ]


VERY_HIGH = 0.90
HIGH = 0.75
LOW = 0.25
VERY_LOW = 0.10

IDENTIFIER_COLS = {MEMBER_ID_COL, OBSERVATION_DATE_COL, TARGET_COL}


def compute_feature_percentiles(snapshot_df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns snapshot-relative percentile ranks for numeric feature columns.

    This intentionally avoids fixed thresholds. A member is "high lapse" or
    "low tenure" relative to the population being scored at that snapshot.
    """
    numeric_cols = [
        col for col in snapshot_df.select_dtypes(include=[np.number]).columns
        if col not in IDENTIFIER_COLS
    ]
    percentiles = pd.DataFrame(index=snapshot_df.index)

    for col in numeric_cols:
        series = snapshot_df[col]
        if series.nunique(dropna=True) <= 1:
            percentiles[col] = 0.5
        else:
            percentiles[col] = series.rank(pct=True, method="average").fillna(0.5)

    return percentiles


def _get(row: Mapping[str, Any], col: str, default: Any = np.nan) -> Any:
    if col not in row:
        return default
    value = row[col]
    if value is None:
        return default
    return value


def _num(row: Mapping[str, Any], col: str) -> float:
    value = _get(row, col)
    try:
        if pd.isna(value):
            return np.nan
        return float(value)
    except Exception:
        return np.nan


def _pct(percentile_row: Mapping[str, Any], col: str) -> float:
    value = _get(percentile_row, col)
    try:
        if pd.isna(value):
            return np.nan
        return float(value)
    except Exception:
        return np.nan


def _valid(value: float) -> bool:
    return value is not None and not pd.isna(value) and math.isfinite(float(value))


def _high(p: float) -> bool:
    return _valid(p) and p >= HIGH


def _very_high(p: float) -> bool:
    return _valid(p) and p >= VERY_HIGH


def _low(p: float) -> bool:
    return _valid(p) and p <= LOW


def _very_low(p: float) -> bool:
    return _valid(p) and p <= VERY_LOW


def _mid(p: float) -> bool:
    return _valid(p) and LOW < p < HIGH


def _positive(row: Mapping[str, Any], col: str) -> bool:
    value = _num(row, col)
    return _valid(value) and value > 0


def _negative(row: Mapping[str, Any], col: str) -> bool:
    value = _num(row, col)
    return _valid(value) and value < 0


def _nonzero(row: Mapping[str, Any], col: str) -> bool:
    value = _num(row, col)
    return _valid(value) and value > 0


def _binary_zero(row: Mapping[str, Any], col: str) -> bool:
    value = _num(row, col)
    return _valid(value) and value == 0


def state_evidence(
    row: Mapping[str, Any],
    percentile_row: Mapping[str, Any],
    state: str,
) -> dict:
    """
    Explains how observed behavior supports the provided loyalty_state.

    The returned confidence is evidence strength, not a relabeling probability.
    """
    signals: list[tuple[str, int]] = []
    contradictions: list[str] = []

    def add_signal(condition: bool, text: str, strength: int = 1) -> None:
        if condition:
            signals.append((text, strength))

    def add_contradiction(condition: bool, text: str) -> None:
        if condition:
            contradictions.append(text)

    def high_col(col: str, text: str, strength: int = 1) -> None:
        p = _pct(percentile_row, col)
        add_signal(_very_high(p), f"very high {text}", max(strength, 2))
        add_signal(_high(p) and not _very_high(p), f"high {text}", strength)

    def low_col(col: str, text: str, strength: int = 1) -> None:
        p = _pct(percentile_row, col)
        add_signal(_very_low(p), f"very low {text}", max(strength, 2))
        add_signal(_low(p) and not _very_low(p), f"low {text}", strength)

    def mid_col(col: str, text: str) -> None:
        add_signal(_mid(_pct(percentile_row, col)), f"moderate {text}", 1)

    if state == "Brand Advocate":
        high_col("advocacy_score", "advocacy score", 2)
        high_col("referrals_l90", "90-day referrals", 1)
        high_col("referrals_l30", "recent referrals", 1)
        high_col("social_shares_l30", "social sharing", 1)
        high_col("digital_engagement_ratio", "digital engagement", 1)
        low_col("lapse_score", "lapse risk", 1)
        add_contradiction(_high(_pct(percentile_row, "lapse_score")), "high lapse risk")

    elif state == "Redemption Hunter":
        high_col("redemptions_l30", "recent redemptions", 2)
        high_col("redemptions_l90", "90-day redemptions", 1)
        high_col("reward_browse_l30", "reward browsing", 1)
        high_col("points_burn_rate", "points burn rate", 1)
        high_col("redemption_browse_ratio", "redemption browse ratio", 1)
        high_col("coupon_rate_l30", "coupon usage", 1)
        add_contradiction(
            not _nonzero(row, "redemptions_l30") and not _nonzero(row, "redemptions_l90"),
            "no observed redemption activity",
        )

    elif state == "Lapse Risk":
        high_col("lapse_score", "lapse score", 2)
        high_col("days_since_last_txn", "days since last transaction", 2)
        high_col("days_since_last_event", "days since last event", 1)
        add_signal(_negative(row, "spend_slope"), "negative spend trend", 1)
        add_signal(_negative(row, "app_open_trend_slope"), "negative app engagement trend", 1)
        low_col("engagement_momentum", "engagement momentum", 1)
        add_contradiction(_low(_pct(percentile_row, "days_since_last_txn")), "recent transaction activity")
        add_contradiction(_positive(row, "spend_slope"), "positive spend trend")

    elif state == "Win-Back Target":
        high_col("days_since_last_txn", "days since last transaction", 2)
        high_col("days_since_last_event", "days since last event", 1)
        high_col("lapse_score", "lapse score", 1)
        reactivation_cols = [
            "app_opens_l30", "reward_browse_l30", "email_clicks_l30",
            "balance_checks_l30", "push_opens_l30", "redemptions_l30",
        ]
        reactivation = [col for col in reactivation_cols if _nonzero(row, col)]
        add_signal(bool(reactivation), f"recent reactivation signal via {reactivation[0]}", 2)
        add_contradiction(_high(_pct(percentile_row, "spend_l30")), "high current spend")
        add_contradiction(not reactivation, "no recent reactivation signal")

    elif state == "New & Uncertain":
        low_col("days_enrolled", "tenure", 2)
        low_col("points_earned_l90", "90-day points earned", 1)
        low_col("app_opens_l90", "90-day app activity", 1)
        low_col("tier_upgrade_count", "tier upgrade history", 1)
        low_col("spend_l30", "recent spend", 1)
        add_contradiction(_high(_pct(percentile_row, "days_enrolled")), "high tenure")
        add_contradiction(_high(_pct(percentile_row, "points_earned_l90")), "high accumulated points")

    elif state == "Momentum Builder":
        add_signal(_positive(row, "spend_slope"), "positive spend trend", 2)
        add_signal(_positive(row, "spend_acceleration"), "positive spend acceleration", 1)
        add_signal(_positive(row, "app_open_trend_slope"), "positive app engagement trend", 1)
        high_col("engagement_momentum", "engagement momentum", 1)
        high_col("spend_velocity_30v60", "spend velocity", 1)
        high_col("digital_engagement_ratio", "digital engagement", 1)
        add_contradiction(_negative(row, "spend_slope"), "negative spend trend")
        add_contradiction(_high(_pct(percentile_row, "lapse_score")), "high lapse score")

    elif state == "Silent Accumulator":
        high_col("points_earned_l90", "90-day points earned", 1)
        high_col("points_earned_l30", "recent points earned", 1)
        high_col("balance_checks_l30", "balance checking", 1)
        low_col("digital_engagement_ratio", "digital engagement", 1)
        low_col("email_click_rate", "email click rate", 1)
        low_col("push_open_rate", "push open rate", 1)
        low_col("app_opens_l30", "recent app activity", 1)
        add_contradiction(_high(_pct(percentile_row, "digital_engagement_ratio")), "high digital engagement")

    elif state == "Value Maximizer":
        high_col("coupon_rate_l30", "coupon usage", 1)
        high_col("points_burn_rate", "points burn rate", 2)
        high_col("redemption_browse_ratio", "redemption browse ratio", 1)
        high_col("redemptions_l90", "90-day redemptions", 1)
        high_col("reward_browse_l30", "reward browsing", 1)
        high_col("spend_per_txn_l30", "spend per transaction", 1)
        add_contradiction(_low(_pct(percentile_row, "points_burn_rate")), "low points burn rate")
        add_contradiction(_low(_pct(percentile_row, "coupon_rate_l30")), "low coupon usage")

    elif state == "Program Skeptic":
        low_col("comms_receptivity", "communication receptivity", 2)
        high_col("push_dismissals_l30", "recent push dismissals", 1)
        high_col("push_dismissals_l90", "90-day push dismissals", 1)
        low_col("email_open_rate", "email open rate", 1)
        low_col("email_click_rate", "email click rate", 1)
        low_col("push_open_rate", "push open rate", 1)
        low_col("digital_engagement_ratio", "digital engagement", 1)
        add_signal(_binary_zero(row, "opt_in_email"), "email opt-out", 1)
        add_signal(_binary_zero(row, "opt_in_push"), "push opt-out", 1)
        add_contradiction(_high(_pct(percentile_row, "comms_receptivity")), "high communication receptivity")

    elif state == "Plateau Cruiser":
        mid_col("spend_l30", "recent spend")
        mid_col("engagement_momentum", "engagement momentum")
        mid_col("digital_engagement_ratio", "digital engagement")
        mid_col("spend_slope", "spend trend")
        add_signal(not _high(_pct(percentile_row, "lapse_score")), "not in highest lapse-risk band", 1)
        add_signal(not _very_high(_pct(percentile_row, "spend_velocity_30v60")), "no extreme spend acceleration", 1)
        add_contradiction(_high(_pct(percentile_row, "lapse_score")), "high lapse score")
        add_contradiction(_very_high(_pct(percentile_row, "engagement_momentum")), "very high engagement momentum")

    else:
        add_contradiction(True, "state not recognized by evidence rules")

    signal_count = len(signals)
    contradiction_count = len(contradictions)
    score = sum(strength for _, strength in signals)

    if signal_count >= 3 and score >= 4 and contradiction_count <= 1:
        confidence_level = "high"
        confidence_score = 0.75 + 0.04 * (signal_count - 3) + 0.03 * (score - 4)
    elif signal_count >= 2:
        confidence_level = "medium"
        confidence_score = 0.55 + 0.05 * (signal_count - 2) + 0.03 * min(score, 4)
    else:
        confidence_level = "low"
        confidence_score = 0.30 + 0.05 * signal_count + 0.03 * min(score, 3)

    confidence_score = max(
        0.05,
        min(0.95, confidence_score - 0.08 * contradiction_count),
    )

    if signal_count < 2:
        flag = "weak_evidence"
    elif contradiction_count >= 2:
        flag = "mixed_signals"
    else:
        flag = "aligned"

    evidence_text = "; ".join(text for text, _ in signals[:5])
    if not evidence_text:
        evidence_text = "source state retained; no strong percentile evidence found"

    return {
        "state_confidence": round(float(confidence_score), 6),
        "state_confidence_level": confidence_level,
        "supporting_evidence": evidence_text,
        "evidence_flag": flag,
        "evidence_score": score,
        "signal_count": signal_count,
        "contradiction_count": contradiction_count,
        "contradictory_evidence": "; ".join(contradictions[:3]),
    }


def build_state_assignments(snapshot_df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates current-state output with evidence, without changing loyalty_state.
    """
    required = {MEMBER_ID_COL, OBSERVATION_DATE_COL, TARGET_COL}
    missing = required - set(snapshot_df.columns)
    if missing:
        raise ValueError(f"Missing required state assignment columns: {sorted(missing)}")

    percentiles = compute_feature_percentiles(snapshot_df)
    row_cols = snapshot_df.columns.tolist()
    pct_cols = percentiles.columns.tolist()

    records = []
    for row_values, pct_values in zip(
        snapshot_df.itertuples(index=False, name=None),
        percentiles.itertuples(index=False, name=None),
    ):
        row = dict(zip(row_cols, row_values))
        pct_row = dict(zip(pct_cols, pct_values))
        state = row[TARGET_COL]
        evidence = state_evidence(row, pct_row, state)
        records.append({
            MEMBER_ID_COL: row[MEMBER_ID_COL],
            OBSERVATION_DATE_COL: row[OBSERVATION_DATE_COL],
            TARGET_COL: state,
            "state_confidence": evidence["state_confidence"],
            "state_confidence_level": evidence["state_confidence_level"],
            "supporting_evidence": evidence["supporting_evidence"],
            "evidence_flag": evidence["evidence_flag"],
        })

    return pd.DataFrame.from_records(records)


def audit_state_quality(snapshot_df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarizes evidence alignment for the provided current-state labels.
    """
    assignments = build_state_assignments(snapshot_df)
    total = len(assignments)
    grouped = assignments.groupby(TARGET_COL, dropna=False)

    audit = grouped.agg(
        member_count=(TARGET_COL, "size"),
        avg_state_confidence=("state_confidence", "mean"),
        high_confidence_rate=("state_confidence_level", lambda s: (s == "high").mean()),
        medium_confidence_rate=("state_confidence_level", lambda s: (s == "medium").mean()),
        low_confidence_rate=("state_confidence_level", lambda s: (s == "low").mean()),
        weak_evidence_rate=("evidence_flag", lambda s: (s == "weak_evidence").mean()),
        mixed_signals_rate=("evidence_flag", lambda s: (s == "mixed_signals").mean()),
    ).reset_index()

    audit["population_share"] = audit["member_count"] / max(total, 1)
    ordered_cols = [
        TARGET_COL, "member_count", "population_share",
        "avg_state_confidence",
        "high_confidence_rate", "medium_confidence_rate", "low_confidence_rate",
        "weak_evidence_rate", "mixed_signals_rate",
    ]
    return audit[ordered_cols].sort_values(TARGET_COL).reset_index(drop=True)


if __name__ == "__main__":
    print("states.py provides adaptive state evidence; import and call build_state_assignments().")
