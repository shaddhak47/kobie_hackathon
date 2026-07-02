from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from configs.config import MEMBER_ID_COL, OBSERVATION_DATE_COL, TARGET_COL


RAW_FILES = {
    "members": "members.parquet",
    "transactions": "transactions.parquet",
    "engagement_events": "engagement_events.parquet",
}

TIER_RANK = {
    "bronze": 1,
    "silver": 2,
    "gold": 3,
    "platinum": 4,
    "diamond": 5,
}

REQUIRED_BEHAVIORAL_FEATURES = [
    "days_enrolled", "spend_l30", "unique_channels_l30", "days_since_last_txn",
    "spend_velocity_30v60", "app_opens_l30", "reward_browse_l30",
    "balance_checks_l30", "tier_checks_l30", "push_dismissals_l30",
    "support_contacts_l30", "social_shares_l30", "surveys_l30",
    "profile_updates_l30", "email_clicks_l30", "push_opens_l30",
    "app_opens_l90", "redemptions_l90", "support_contacts_l90",
    "push_dismissals_l90", "referrals_l90", "avg_session_sec_l30",
    "unresolved_support_l90", "escalated_support_l90", "days_since_last_event",
    "return_count_l90", "engagement_per_txn", "coupon_rate_l30",
    "redemption_browse_ratio", "points_burn_rate", "comms_receptivity",
    "advocacy_score", "digital_engagement_ratio", "lapse_score",
    "spend_slope", "spend_acceleration", "app_open_trend_slope",
    "redemptions_l30", "referrals_l30", "engagement_momentum",
    "points_earned_l30", "email_open_rate", "spend_per_txn_l30",
    "return_rate", "points_earned_l90", "email_click_rate", "push_open_rate",
    "support_resolution_rate",
]


def is_raw_data_dir(path: str | Path) -> bool:
    data_dir = Path(path)
    return data_dir.is_dir() and all((data_dir / name).exists() for name in RAW_FILES.values())


def build_feature_matrix_from_raw(
    data_dir: str | Path,
    observation_date: str,
    history_months: int = 3,
) -> pd.DataFrame:
    """
    Build member-month feature snapshots from the raw challenge parquet files.

    This is the submission fallback used when the evaluator provides the raw
    train directory instead of the prebuilt feature matrix. It creates monthly
    snapshots through the requested observation date so downstream transition
    context still has history.
    """
    data_dir = Path(data_dir)
    requested = pd.to_datetime(observation_date).normalize()
    print("  loading members.parquet...", flush=True)
    members = _load_members(data_dir / RAW_FILES["members"])
    print(f"  members loaded: {len(members):,}", flush=True)
    print("  loading transactions.parquet...", flush=True)
    transactions = _load_transactions(data_dir / RAW_FILES["transactions"], requested)
    print(f"  transactions loaded through {requested.strftime('%Y-%m-%d')}: {len(transactions):,}", flush=True)
    print("  loading engagement_events.parquet...", flush=True)
    events = _load_events(data_dir / RAW_FILES["engagement_events"], requested)
    print(f"  engagement events loaded through {requested.strftime('%Y-%m-%d')}: {len(events):,}", flush=True)

    start_month = (requested - pd.DateOffset(months=max(history_months, 1))).to_period("M").to_timestamp()
    month_starts = list(pd.date_range(start=start_month, end=requested, freq="MS"))
    snapshot_dates = [date for date in month_starts if date <= requested]
    if requested not in snapshot_dates:
        snapshot_dates.append(requested)
    snapshot_dates = sorted(set(pd.Timestamp(date).normalize() for date in snapshot_dates))

    print(
        "  raw mode snapshot dates: "
        + ", ".join(date.strftime("%Y-%m-%d") for date in snapshot_dates),
        flush=True,
    )
    frames = []
    for idx, snapshot_date in enumerate(snapshot_dates, start=1):
        print(
            f"  building raw feature snapshot {idx}/{len(snapshot_dates)}: "
            f"{snapshot_date.strftime('%Y-%m-%d')}",
            flush=True,
        )
        frames.append(_build_snapshot(members, transactions, events, snapshot_date))
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values([MEMBER_ID_COL, OBSERVATION_DATE_COL]).reset_index(drop=True)
    print(f"  raw feature matrix built: rows={len(df):,}, cols={len(df.columns):,}", flush=True)
    return df


def _load_members(path: Path) -> pd.DataFrame:
    members = pd.read_parquet(path)
    for col in ["account_open_date", "account_close_date", "enrollment_date", "account_expire_date"]:
        if col in members.columns:
            members[col] = pd.to_datetime(members[col], errors="coerce")
    for col in ["cardholder_flag", "plcc_flag", "fraud_flag", "opt_in_email", "opt_in_push", "opt_in_sms"]:
        if col in members.columns:
            members[col] = members[col].fillna(False).astype(bool)
    return members


def _load_transactions(path: Path, observation_date: pd.Timestamp) -> pd.DataFrame:
    cols = [
        "member_id", "transaction_id", "transaction_date", "transaction_amount",
        "transaction_type", "channel", "points_earned", "points_clawed_back",
        "coupon_used",
    ]
    transactions = pd.read_parquet(path, columns=cols)
    transactions["transaction_date"] = pd.to_datetime(transactions["transaction_date"], errors="coerce")
    transactions = transactions[
        transactions["transaction_date"].notna()
        & (transactions["transaction_date"] <= observation_date + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1))
    ].copy()
    transactions["transaction_amount"] = pd.to_numeric(transactions["transaction_amount"], errors="coerce").fillna(0.0)
    transactions["points_earned"] = pd.to_numeric(transactions["points_earned"], errors="coerce").fillna(0.0)
    transactions["points_clawed_back"] = pd.to_numeric(transactions["points_clawed_back"], errors="coerce").fillna(0.0)
    transactions["coupon_used"] = transactions["coupon_used"].fillna(False).astype(bool)
    return transactions


def _load_events(path: Path, observation_date: pd.Timestamp) -> pd.DataFrame:
    cols = [
        "member_id", "event_date", "event_type", "event_channel",
        "session_duration_sec", "pages_viewed", "campaign_response",
        "support_resolution_status",
    ]
    events = pd.read_parquet(path, columns=cols)
    events["event_date"] = pd.to_datetime(events["event_date"], errors="coerce")
    events = events[
        events["event_date"].notna()
        & (events["event_date"] <= observation_date + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1))
    ].copy()
    events["session_duration_sec"] = pd.to_numeric(events["session_duration_sec"], errors="coerce")
    return events


def _min_valid(series: pd.Series) -> pd.Timestamp | pd.NaT:
    valid = series.dropna()
    if valid.empty:
        return pd.NaT
    return valid.min()


def _active_members(members: pd.DataFrame, observation_date: pd.Timestamp) -> pd.DataFrame:
    active = members.copy()
    if "enrollment_date" in active.columns:
        active = active[active["enrollment_date"].isna() | (active["enrollment_date"] <= observation_date)]
    if "account_open_date" in active.columns:
        active = active[active["account_open_date"].isna() | (active["account_open_date"] <= observation_date)]
    if "account_close_date" in active.columns:
        active = active[active["account_close_date"].isna() | (active["account_close_date"] > observation_date)]
    if "fraud_flag" in active.columns:
        active = active[~active["fraud_flag"].fillna(False)]
    return active.drop_duplicates(MEMBER_ID_COL).copy()


def _build_snapshot(
    members: pd.DataFrame,
    transactions: pd.DataFrame,
    events: pd.DataFrame,
    observation_date: pd.Timestamp,
) -> pd.DataFrame:
    base = _active_members(members, observation_date)
    out = pd.DataFrame({MEMBER_ID_COL: base[MEMBER_ID_COL].values})
    out[OBSERVATION_DATE_COL] = observation_date

    member_cols = [
        "cardholder_flag", "plcc_flag", "age_band", "gender", "urban_rural",
        "enrollment_channel", "acquisition_source", "portfolio", "region",
        "opt_in_email", "opt_in_push", "opt_in_sms", "tier_current",
    ]
    for col in member_cols:
        if col in base.columns:
            out[col] = base[col].values

    if "enrollment_date" in base.columns:
        out["days_enrolled"] = (observation_date - base["enrollment_date"]).dt.days.clip(lower=0).fillna(0).values
    else:
        out["days_enrolled"] = 0
    out["tier_at_obs"] = base.get("tier_current", pd.Series("unknown", index=base.index)).fillna("unknown").values
    out["highest_tier_reached"] = out["tier_at_obs"].map(_tier_rank).fillna(0).astype(int)
    out["tier_upgrade_count"] = 0

    txn = transactions[transactions["transaction_date"] <= observation_date]
    evt = events[events["event_date"] <= observation_date]
    out = out.merge(_transaction_features(txn, observation_date), on=MEMBER_ID_COL, how="left")
    out = out.merge(_event_features(evt, observation_date), on=MEMBER_ID_COL, how="left")

    numeric_cols = out.select_dtypes(include=[np.number, bool]).columns.tolist()
    out[numeric_cols] = out[numeric_cols].fillna(0)
    for col in ["days_since_last_txn", "days_since_last_event"]:
        if col in out.columns:
            out[col] = out[col].replace(0, 999)
    out = _derived_features(out)
    out = _ensure_required_features(out)
    out[TARGET_COL] = _assign_loyalty_states(out)
    return out


def _tier_rank(value: object) -> int:
    if pd.isna(value):
        return 0
    text = str(value).strip().lower()
    for key, rank in TIER_RANK.items():
        if key in text:
            return rank
    return 0


def _transaction_features(txn: pd.DataFrame, observation_date: pd.Timestamp) -> pd.DataFrame:
    if txn.empty:
        return pd.DataFrame(columns=[MEMBER_ID_COL])
    records = pd.DataFrame({MEMBER_ID_COL: txn[MEMBER_ID_COL].drop_duplicates()})
    for days in [30, 60, 90]:
        window = txn[txn["transaction_date"] > observation_date - pd.Timedelta(days=days)]
        grouped = window.groupby(MEMBER_ID_COL)
        if days == 30:
            agg = grouped.agg(
                spend_l30=("transaction_amount", "sum"),
                unique_channels_l30=("channel", pd.Series.nunique),
                points_earned_l30=("points_earned", "sum"),
                txn_count_l30=("transaction_id", "count"),
                coupon_rate_l30=("coupon_used", "mean"),
            ).reset_index()
            records = records.merge(agg, on=MEMBER_ID_COL, how="left")
        if days == 90:
            is_return = _is_return(window)
            tmp = window.assign(_is_return=is_return)
            agg = tmp.groupby(MEMBER_ID_COL).agg(
                points_earned_l90=("points_earned", "sum"),
                txn_count_l90=("transaction_id", "count"),
                return_count_l90=("_is_return", "sum"),
            ).reset_index()
            records = records.merge(agg, on=MEMBER_ID_COL, how="left")

    prev30 = txn[
        (txn["transaction_date"] <= observation_date - pd.Timedelta(days=30))
        & (txn["transaction_date"] > observation_date - pd.Timedelta(days=60))
    ].groupby(MEMBER_ID_COL)["transaction_amount"].sum().rename("spend_prev30")
    old30 = txn[
        (txn["transaction_date"] <= observation_date - pd.Timedelta(days=60))
        & (txn["transaction_date"] > observation_date - pd.Timedelta(days=90))
    ].groupby(MEMBER_ID_COL)["transaction_amount"].sum().rename("spend_old30")
    records = records.merge(prev30.reset_index(), on=MEMBER_ID_COL, how="left")
    records = records.merge(old30.reset_index(), on=MEMBER_ID_COL, how="left")

    last_txn = txn.groupby(MEMBER_ID_COL)["transaction_date"].max()
    days_since = (observation_date - last_txn).dt.days.rename("days_since_last_txn")
    records = records.merge(days_since.reset_index(), on=MEMBER_ID_COL, how="left")

    records = records.fillna(0)
    records["spend_velocity_30v60"] = records["spend_l30"] / (records["spend_prev30"].abs() + 1.0)
    records["spend_slope"] = (records["spend_l30"] - records["spend_prev30"]) / 30.0
    records["spend_acceleration"] = records["spend_l30"] - 2 * records["spend_prev30"] + records["spend_old30"]
    records["spend_per_txn_l30"] = records["spend_l30"] / records["txn_count_l30"].replace(0, np.nan)
    records["return_rate"] = records["return_count_l90"] / records["txn_count_l90"].replace(0, np.nan)
    return records.drop(columns=["spend_prev30", "spend_old30", "txn_count_l30", "txn_count_l90"], errors="ignore")


def _is_return(txn: pd.DataFrame) -> pd.Series:
    type_text = txn["transaction_type"].fillna("").astype(str).str.lower()
    return type_text.str.contains("return|refund|claw", regex=True) | (txn["transaction_amount"] < 0)


def _event_features(evt: pd.DataFrame, observation_date: pd.Timestamp) -> pd.DataFrame:
    if evt.empty:
        return pd.DataFrame(columns=[MEMBER_ID_COL])
    records = pd.DataFrame({MEMBER_ID_COL: evt[MEMBER_ID_COL].drop_duplicates()})
    event_map = {
        "app_open": "app_opens",
        "reward_browse": "reward_browse",
        "point_balance_check": "balance_checks",
        "tier_status_check": "tier_checks",
        "push_dismiss": "push_dismissals",
        "support_contact": "support_contacts",
        "social_share": "social_shares",
        "survey_completed": "surveys",
        "profile_update": "profile_updates",
        "email_click": "email_clicks",
        "push_open": "push_opens",
        "reward_redemption": "redemptions",
        "referral_sent": "referrals",
        "email_open": "email_opens",
    }
    for days in [30, 90]:
        window = evt[evt["event_date"] > observation_date - pd.Timedelta(days=days)]
        counts = pd.crosstab(window[MEMBER_ID_COL], window["event_type"]).reset_index()
        counts = counts.rename(columns={raw: f"{name}_l{days}" for raw, name in event_map.items() if raw in counts.columns})
        keep = [MEMBER_ID_COL] + [f"{name}_l{days}" for name in event_map.values() if f"{name}_l{days}" in counts.columns]
        records = records.merge(counts[keep], on=MEMBER_ID_COL, how="left")
        if days == 30:
            avg_session = window.groupby(MEMBER_ID_COL)["session_duration_sec"].mean().rename("avg_session_sec_l30")
            records = records.merge(avg_session.reset_index(), on=MEMBER_ID_COL, how="left")

    support90 = evt[
        (evt["event_date"] > observation_date - pd.Timedelta(days=90))
        & (evt["event_type"] == "support_contact")
    ].copy()
    if not support90.empty:
        support_status = pd.crosstab(support90[MEMBER_ID_COL], support90["support_resolution_status"]).reset_index()
        rename = {
            "unresolved": "unresolved_support_l90",
            "escalated": "escalated_support_l90",
            "resolved": "resolved_support_l90",
        }
        support_status = support_status.rename(columns={k: v for k, v in rename.items() if k in support_status.columns})
        records = records.merge(support_status, on=MEMBER_ID_COL, how="left")

    last_event = evt.groupby(MEMBER_ID_COL)["event_date"].max()
    days_since = (observation_date - last_event).dt.days.rename("days_since_last_event")
    records = records.merge(days_since.reset_index(), on=MEMBER_ID_COL, how="left")

    prev_app = evt[
        (evt["event_date"] <= observation_date - pd.Timedelta(days=30))
        & (evt["event_date"] > observation_date - pd.Timedelta(days=60))
        & (evt["event_type"] == "app_open")
    ].groupby(MEMBER_ID_COL).size().rename("app_opens_prev30")
    records = records.merge(prev_app.reset_index(), on=MEMBER_ID_COL, how="left")
    return records.fillna(0)


def _derived_features(df: pd.DataFrame) -> pd.DataFrame:
    for col in [
        "email_opens_l30", "email_clicks_l30", "push_opens_l30", "push_dismissals_l30",
        "app_opens_l30", "app_opens_l90", "reward_browse_l30", "redemptions_l30",
        "redemptions_l90", "referrals_l30", "referrals_l90", "social_shares_l30",
        "surveys_l30", "support_contacts_l30", "support_contacts_l90",
        "balance_checks_l30", "resolved_support_l90", "points_earned_l90",
        "spend_l30", "spend_slope", "days_since_last_txn", "days_since_last_event",
    ]:
        if col not in df.columns:
            df[col] = 0
    df["email_open_rate"] = df["email_opens_l30"] / (df["email_opens_l30"] + df["email_clicks_l30"] + 1.0)
    df["email_click_rate"] = df["email_clicks_l30"] / (df["email_opens_l30"] + 1.0)
    df["push_open_rate"] = df["push_opens_l30"] / (df["push_opens_l30"] + df["push_dismissals_l30"] + 1.0)
    df["support_resolution_rate"] = df["resolved_support_l90"] / (df["support_contacts_l90"] + 1.0)
    df["redemption_browse_ratio"] = df["redemptions_l30"] / (df["reward_browse_l30"] + 1.0)
    df["points_burn_rate"] = df["redemptions_l90"] / (df["points_earned_l90"] + 1.0)
    df["comms_receptivity"] = (df["email_clicks_l30"] + df["push_opens_l30"]) / (
        df["email_opens_l30"] + df["push_dismissals_l30"] + 1.0
    )
    df["advocacy_score"] = df["referrals_l90"] + df["social_shares_l30"] + df["surveys_l30"]
    event_activity = (
        df["app_opens_l30"] + df["reward_browse_l30"] + df["email_clicks_l30"]
        + df["push_opens_l30"] + df["balance_checks_l30"]
    )
    df["engagement_per_txn"] = event_activity / (df.get("spend_l30", 0).abs() + 1.0)
    df["digital_engagement_ratio"] = event_activity / (
        event_activity + df["push_dismissals_l30"] + df["support_contacts_l30"] + 1.0
    )
    df["engagement_momentum"] = event_activity - df["push_dismissals_l30"] - df["support_contacts_l30"]
    df["app_open_trend_slope"] = (df["app_opens_l30"] - df.get("app_opens_prev30", 0)) / 30.0
    df["lapse_score"] = (
        0.7 * np.minimum(df["days_since_last_txn"], 180) / 180.0
        + 0.3 * np.minimum(df["days_since_last_event"], 180) / 180.0
    )
    return df.replace([np.inf, -np.inf], 0).fillna(0)


def _ensure_required_features(df: pd.DataFrame) -> pd.DataFrame:
    for col in REQUIRED_BEHAVIORAL_FEATURES:
        if col not in df.columns:
            df[col] = 0
    return df.replace([np.inf, -np.inf], 0).fillna(0)


def _assign_loyalty_states(df: pd.DataFrame) -> pd.Series:
    pct = df.select_dtypes(include=[np.number]).rank(pct=True).fillna(0.5)
    states = pd.Series("Plateau Cruiser", index=df.index, dtype=object)
    states[(pct["days_enrolled"] <= 0.15) | ((pct["points_earned_l90"] <= 0.2) & (pct["app_opens_l90"] <= 0.2))] = "New & Uncertain"
    states[(pct["days_since_last_txn"] >= 0.85) & ((df["app_opens_l30"] > 0) | (df["email_clicks_l30"] > 0) | (df["reward_browse_l30"] > 0))] = "Win-Back Target"
    states[(pct["lapse_score"] >= 0.8) | ((pct["days_since_last_txn"] >= 0.8) & (df["spend_slope"] < 0))] = "Lapse Risk"
    states[(pct["push_dismissals_l90"] >= 0.75) & (pct["comms_receptivity"] <= 0.35)] = "Program Skeptic"
    states[(pct["redemptions_l90"] >= 0.75) | ((pct["reward_browse_l30"] >= 0.75) & (pct["points_burn_rate"] >= 0.6))] = "Redemption Hunter"
    states[(pct["coupon_rate_l30"] >= 0.75) | (pct["points_burn_rate"] >= 0.8)] = "Value Maximizer"
    states[(df["spend_slope"] > 0) & ((pct["engagement_momentum"] >= 0.65) | (df["app_open_trend_slope"] > 0))] = "Momentum Builder"
    states[(pct["advocacy_score"] >= 0.85) | (pct["referrals_l90"] >= 0.9)] = "Brand Advocate"
    states[(pct["points_earned_l90"] >= 0.6) & (pct["digital_engagement_ratio"] <= 0.35)] = "Silent Accumulator"
    return states
