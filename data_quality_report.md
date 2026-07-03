# Data Quality Report

## Overview

This report documents the main data quality issues identified during EDA and raw-to-feature auditing. The goal was not to discard difficult behavior, but to make sure the model was not consuming future-leaky or unexplained noise.

## Raw Files Reviewed

The raw training directory contains:

- `members.parquet`
- `transactions.parquet`
- `engagement_events.parquet`

The pipeline now accepts these raw files directly and builds features only from records on or before the requested `observation_date`.

## Date Handling

Raw transaction and engagement dates are stored as strings in some files, so they are parsed with `pd.to_datetime(..., errors="coerce")`. Invalid dates are excluded from feature aggregation. The audit found no meaningful invalid date rate in sampled scans.

Temporal features are computed with strict observation-date filtering:

- `l30`, `l60`, and `l90` windows use events before or on the observation date.
- `days_since_last_txn` and `days_since_last_event` are computed from past records only.
- Raw mode filters all transactions and engagement events to `event_date <= observation_date` or `transaction_date <= observation_date`.

No obvious future-leakage flags were found in the matrix-level checks.

## Returns and Negative Transactions

Transactions include returns and negative amounts. In the sampled audit, returns and negative amounts were both about 5.26% of scanned transaction rows. This matters because spend features can be defined as gross purchase spend, net spend, or purchase spend excluding returns.

Decision:

- Preserve return behavior as a signal through `return_count_l90` and `return_rate`.
- Treat `spend_l30` as formula-sensitive in documentation.
- Avoid pretending exact reconstruction unless the feature owner confirms the original formula.

## Missing Engagement Fields

Several engagement fields are naturally sparse:

- `campaign_response` is often missing for non-campaign events.
- `support_resolution_status` is missing for non-support events.
- `session_duration_sec` and `pages_viewed` are missing outside session-like events.

Decision:

- Missing campaign/support/session values are not treated as errors.
- Support status features are computed only for support events.
- Session duration is averaged where present and filled with zero when no session behavior exists.

## Campaign and Seasonal Effects

The raw engagement file includes campaign response fields, but campaign fields are sparse and not all event types are campaign-driven. The final pipeline does not use external calendars, holiday flags, or named campaign metadata. This is intentional because the rules prohibit external data and because hidden test campaigns may not have the same identifiers.

Decision:

- Capture campaign and seasonal effects through observed member behavior: clicks, opens, push dismissals, reward browsing, redemptions, spend velocity, and recent segment movement.
- Avoid hardcoding a December/holiday adjustment that may not generalize to a different `observation_date`.
- Explain this as behavior-first seasonality: the model responds to what members actually did, rather than assuming a calendar effect.

## Feature Source Coverage

The raw audit reviewed 63 engineered features:

- 56 direct or ratio-supported features.
- 6 derived temporal features.
- 1 feature requiring review: `lapse_score`.

Derived features such as spend slope, spend acceleration, app trend slope, advocacy score, and engagement momentum are explainable from raw transaction and engagement behavior.

## Spot-Check Recalculation

Spot checks showed strong alignment for:

- `days_since_last_event`
- `days_since_last_txn`
- `app_opens_l30`
- `reward_browse_l30`
- `push_dismissals_l30`
- `support_contacts_l30`

Lower exact match rates appeared for:

- `spend_l30`
- `points_earned_l90`

These likely reflect formula differences around returns, clawbacks, and transaction inclusion rules. We kept these features because they remain behaviorally meaningful, but documented them as definition-sensitive.

## State Label Sanity

The provided `loyalty_state` column is not overwritten. Instead, the pipeline computes evidence confidence for each state. Weak evidence is used as a QA signal, not as a reason to relabel.

This protects against two risks:

- Breaking teammate-provided state logic without full threshold knowledge.
- Presenting state labels without business-facing explanation.

## Sampling and Bias Risks

Early transition experiments sampled only complete-history members. This was later changed because complete-history filtering excludes the exact members most likely to be `New & Uncertain`, `Win-Back Target`, or otherwise irregular. Including partial-history members improved business realism and reduced sampling bias.

Validation later used temporal rolling splits and last-month simulation rather than random 80/20 splits.

## Final Data Quality Decision

The data is usable for modeling with documented caveats:

- Returns must be handled intentionally.
- Sparse engagement fields must be interpreted by event type.
- Spend and points formulas should be treated as business-definition-sensitive.
- Temporal filtering is mandatory.

The final pipeline includes safeguards for these issues and produces additional audit artifacts under `outputs/evaluation/`.
