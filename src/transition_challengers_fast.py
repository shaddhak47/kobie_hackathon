import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

from src.outputs import (
    MEMBER_ID_COL,
    OBSERVATION_DATE_COL,
    TARGET_COL,
    compute_segment_transition_matrix,
    load_clustering_artifacts,
    segment_id,
)
from src.segment_transition_model import (
    attach_transition_context,
    build_segment_pairs,
    build_transition_features,
    full_probability_matrix,
    load_feature_matrix,
)


NEGATIVE_IMPORTANCE_FEATURES = {
    "spend_acceleration",
    "spend_per_txn_l30",
    "days_enrolled",
    "advocacy_score",
    "points_earned_l30",
    "current_segment_6",
    "days_since_last_event",
}

BEST_VARIANT = {
    "name": "all_enhancements",
    "segment_confidence": True,
    "soft_membership": True,
    "temporal_context": True,
    "recent_weight": 1.0,
    "blend_alpha_supervised": 1.0,
}


def sample_members(df: pd.DataFrame, n_members: int, seed: int) -> pd.DataFrame:
    if not n_members or df[MEMBER_ID_COL].nunique() <= n_members:
        return df.copy()
    members = pd.Series(df[MEMBER_ID_COL].unique()).sample(n_members, random_state=seed)
    return df[df[MEMBER_ID_COL].isin(set(members))].copy()


def make_frame(
    df: pd.DataFrame,
    pairs: pd.DataFrame,
    artifacts: dict[str, Any],
    feature_columns: list[str] | None,
    max_rows: int,
    seed: int,
    drop_negative: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, list[str], pd.Series]:
    context_cols = [
        MEMBER_ID_COL,
        OBSERVATION_DATE_COL,
        "segment_label",
        "next_segment_label",
        "next_date",
        "segment_confidence",
        "previous_segment_label",
        "changed_last_month",
        "months_in_current_segment",
    ]
    context_cols.extend([col for col in pairs.columns if col.startswith("segment_prob_S")])
    for optional in [TARGET_COL, "previous_state", "state_changed_last_month"]:
        if optional in pairs.columns:
            context_cols.append(optional)
    rows = pairs[list(dict.fromkeys(context_cols))].merge(
        df,
        on=[MEMBER_ID_COL, OBSERVATION_DATE_COL],
        how="left",
    )
    if TARGET_COL in rows.columns and f"{TARGET_COL}_x" in rows.columns:
        rows[TARGET_COL] = rows[f"{TARGET_COL}_x"].combine_first(rows.get(f"{TARGET_COL}_y"))
        rows = rows.drop(columns=[c for c in [f"{TARGET_COL}_x", f"{TARGET_COL}_y"] if c in rows.columns])
    if max_rows and len(rows) > max_rows:
        rows = rows.sample(max_rows, random_state=seed)
    X, feature_columns = build_transition_features(rows, artifacts, BEST_VARIANT, feature_columns)
    if drop_negative:
        X = X.drop(columns=[c for c in NEGATIVE_IMPORTANCE_FEATURES if c in X.columns], errors="ignore")
        feature_columns = X.columns.tolist() if feature_columns is None else [c for c in feature_columns if c in X.columns]
    y = rows["next_segment_label"].astype(int).values
    return X, y, feature_columns, rows[OBSERVATION_DATE_COL]


def weighted_fit_hgb(X: pd.DataFrame, y: np.ndarray, seed: int) -> HistGradientBoostingClassifier:
    weights = compute_sample_weight(class_weight="balanced", y=y)
    model = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=120,
        max_leaf_nodes=31,
        l2_regularization=0.05,
        random_state=seed,
    )
    model.fit(X, y, sample_weight=weights)
    return model


def weighted_fit_xgb(X: pd.DataFrame, y: np.ndarray, seed: int):
    try:
        from xgboost import XGBClassifier
    except Exception as exc:
        print(f"Skipping XGBoost challengers: {type(exc).__name__}: {exc}", flush=True)
        return None

    weights = compute_sample_weight(class_weight="balanced", y=y)
    model = XGBClassifier(
        objective="multi:softprob",
        num_class=int(np.max(y)) + 1,
        n_estimators=140,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=2,
        tree_method="hist",
    )
    model.fit(X, y, sample_weight=weights, verbose=False)
    return model


def xgb_full_probs(model, X: pd.DataFrame, n_segments: int) -> np.ndarray:
    raw = model.predict_proba(X)
    full = np.zeros((len(X), n_segments), dtype=float)
    classes = getattr(model, "classes_", np.arange(raw.shape[1]))
    for idx, label in enumerate(classes):
        if int(label) < n_segments:
            full[:, int(label)] = raw[:, idx]
    sums = full.sum(axis=1, keepdims=True)
    return np.divide(full, sums, out=np.full_like(full, 1.0 / n_segments), where=sums > 0)


def apply_prior_adjustment(probs: np.ndarray, y_train: np.ndarray, gamma: float) -> np.ndarray:
    counts = np.bincount(y_train, minlength=probs.shape[1]).astype(float)
    priors = counts / max(counts.sum(), 1.0)
    factors = np.power(np.maximum(priors, 1e-9), -gamma)
    adjusted = probs * factors.reshape(1, -1)
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def evaluate(name: str, y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    pred = probs.argmax(axis=1)
    return {
        "model": name,
        "validation_rows": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted")),
        "mean_confidence": float(probs.max(axis=1).mean()),
    }


def run(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading and sampling feature matrix...", flush=True)
    df = load_feature_matrix(args.feature_matrix)
    df = sample_members(df, args.sample_members, args.random_seed)
    print(f"Sample rows={len(df):,}, members={df[MEMBER_ID_COL].nunique():,}", flush=True)

    artifacts = load_clustering_artifacts(args.model_dir)
    print("Scoring sampled segment context...", flush=True)
    segmented = attach_transition_context(df, artifacts)
    pairs = build_segment_pairs(segmented)
    dates = sorted(pd.to_datetime(df[OBSERVATION_DATE_COL].unique()))
    validation_date = dates[-1]
    train_pairs = pairs[pairs["next_date"] < validation_date].copy()
    val_pairs = pairs[pairs["next_date"] == validation_date].copy()
    if len(val_pairs) > args.max_validation_rows:
        val_pairs = val_pairs.sample(args.max_validation_rows, random_state=args.random_seed)
    print(f"train_pairs={len(train_pairs):,}, val_pairs={len(val_pairs):,}", flush=True)

    n_segments = artifacts["kmeans"].n_clusters
    transition_matrix = compute_segment_transition_matrix(
        segmented[segmented[OBSERVATION_DATE_COL] < validation_date],
        n_segments,
    )
    y_val = val_pairs["next_segment_label"].astype(int).values
    markov_probs = transition_matrix[val_pairs["segment_label"].astype(int).values]

    results = [evaluate("markov_baseline", y_val, markov_probs)]

    print("Training HGB baseline...", flush=True)
    X_train, y_train, cols, _ = make_frame(
        df, train_pairs, artifacts, None, args.max_train_rows, args.random_seed
    )
    X_val, _, _, _ = make_frame(
        df, val_pairs, artifacts, cols, 0, args.random_seed
    )
    hgb = weighted_fit_hgb(X_train, y_train, args.random_seed)
    hgb_probs = full_probability_matrix(hgb, X_val, n_segments)
    results.append(evaluate("hgb_all_enhancements", y_val, hgb_probs))

    print("Training HGB without negative-importance features...", flush=True)
    X_train_drop, y_train_drop, cols_drop, _ = make_frame(
        df, train_pairs, artifacts, None, args.max_train_rows, args.random_seed, drop_negative=True
    )
    X_val_drop, _, _, _ = make_frame(
        df, val_pairs, artifacts, cols_drop, 0, args.random_seed, drop_negative=True
    )
    hgb_drop = weighted_fit_hgb(X_train_drop, y_train_drop, args.random_seed)
    hgb_drop_probs = full_probability_matrix(hgb_drop, X_val_drop, n_segments)
    results.append(evaluate("hgb_drop_negative_importance", y_val, hgb_drop_probs))

    for gamma in [0.1, 0.2, 0.3]:
        results.append(evaluate(
            f"hgb_prior_adjust_gamma_{gamma}",
            y_val,
            apply_prior_adjustment(hgb_probs, y_train, gamma),
        ))

    xgb = weighted_fit_xgb(X_train, y_train, args.random_seed)
    xgb_probs = None
    if xgb is not None:
        xgb_probs = xgb_full_probs(xgb, X_val, n_segments)
        results.append(evaluate("xgb_all_enhancements", y_val, xgb_probs))
        for gamma in [0.1, 0.2, 0.3]:
            results.append(evaluate(
                f"xgb_prior_adjust_gamma_{gamma}",
                y_val,
                apply_prior_adjustment(xgb_probs, y_train, gamma),
            ))

        print("Training XGBoost without negative-importance features...", flush=True)
        xgb_drop = weighted_fit_xgb(X_train_drop, y_train_drop, args.random_seed)
        if xgb_drop is not None:
            xgb_drop_probs = xgb_full_probs(xgb_drop, X_val_drop, n_segments)
            results.append(evaluate("xgb_drop_negative_importance", y_val, xgb_drop_probs))

        for alpha in [0.25, 0.5, 0.75]:
            ensemble = alpha * xgb_probs + (1.0 - alpha) * hgb_probs
            ensemble = ensemble / ensemble.sum(axis=1, keepdims=True)
            results.append(evaluate(f"ensemble_xgb_{alpha}_hgb_{1-alpha}", y_val, ensemble))

    result_df = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
    out_path = output_dir / "transition_challengers_fast.csv"
    result_df.to_csv(out_path, index=False)
    print(result_df.to_string(index=False), flush=True)
    print(f"Saved: {out_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fast transition challenger experiment.")
    parser.add_argument("--feature_matrix", required=True)
    parser.add_argument("--model_dir", default="models")
    parser.add_argument("--output_dir", default="outputs/evaluation/transition_challengers_fast")
    parser.add_argument("--sample_members", type=int, default=80000)
    parser.add_argument("--max_train_rows", type=int, default=120000)
    parser.add_argument("--max_validation_rows", type=int, default=60000)
    parser.add_argument("--random_seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
