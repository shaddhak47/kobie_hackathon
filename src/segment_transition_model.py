import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

from src.outputs import (
    MEMBER_ID_COL,
    OBSERVATION_DATE_COL,
    TARGET_COL,
    compute_segment_transition_matrix,
    load_clustering_artifacts,
    prepare_behavioral_matrix,
    segment_id,
)


MODEL_FILE = "segment_transition_hgb.joblib"
FEATURES_FILE = "segment_transition_features.json"
METADATA_FILE = "segment_transition_metadata.json"
IMPORTANCE_FILE = "segment_transition_permutation_importance.csv"
VALIDATION_FILE = "segment_transition_validation.csv"

RANDOM_SEED = 42


VARIANTS = [
    {
        "name": "baseline_supervised",
        "segment_confidence": False,
        "soft_membership": False,
        "temporal_context": False,
        "recent_weight": 0.0,
    },
    {
        "name": "plus_segment_confidence",
        "segment_confidence": True,
        "soft_membership": False,
        "temporal_context": False,
        "recent_weight": 0.0,
    },
    {
        "name": "plus_soft_membership",
        "segment_confidence": True,
        "soft_membership": True,
        "temporal_context": False,
        "recent_weight": 0.0,
    },
    {
        "name": "plus_temporal_context",
        "segment_confidence": True,
        "soft_membership": False,
        "temporal_context": True,
        "recent_weight": 0.0,
    },
    {
        "name": "plus_recent_weighting",
        "segment_confidence": True,
        "soft_membership": False,
        "temporal_context": True,
        "recent_weight": 1.0,
    },
    {
        "name": "all_enhancements",
        "segment_confidence": True,
        "soft_membership": True,
        "temporal_context": True,
        "recent_weight": 1.0,
    },
]

BLEND_ALPHAS = [1.0, 0.9, 0.8, 0.7, 0.6]


def get_variant(name: str) -> dict[str, Any]:
    for variant in VARIANTS:
        if variant["name"] == name:
            return dict(variant)
    valid = ", ".join(variant["name"] for variant in VARIANTS)
    raise ValueError(f"Unknown variant {name!r}. Valid variants: {valid}")


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, (pd.Timestamp,)):
        return value.strftime("%Y-%m-%d")
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def load_feature_matrix(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "obs_date" in df.columns and OBSERVATION_DATE_COL not in df.columns:
        df = df.rename(columns={"obs_date": OBSERVATION_DATE_COL})
    df[OBSERVATION_DATE_COL] = pd.to_datetime(df[OBSERVATION_DATE_COL])
    return df.sort_values([MEMBER_ID_COL, OBSERVATION_DATE_COL]).reset_index(drop=True)


def attach_transition_context(
    df: pd.DataFrame,
    artifacts: dict[str, Any],
    chunk_size: int = 250_000,
) -> pd.DataFrame:
    kmeans = artifacts["kmeans"]
    chunks = []
    total = len(df)
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        df_chunk = df.iloc[start:end].copy()
        X = prepare_behavioral_matrix(df_chunk, artifacts["behavioral_cols"], artifacts["skewed_cols"])
        X_scaled = artifacts["scaler"].transform(X)
        X_pca = artifacts["pca"].transform(X_scaled)
        labels = kmeans.predict(X_pca).astype(int)
        distances = kmeans.transform(X_pca)
        inv_dist = 1.0 / (distances + 1e-9)
        soft_probs = inv_dist / inv_dist.sum(axis=1, keepdims=True)
        confidence = soft_probs[np.arange(len(labels)), labels]

        out_chunk = df_chunk[[MEMBER_ID_COL, OBSERVATION_DATE_COL]].copy()
        if TARGET_COL in df_chunk.columns:
            out_chunk[TARGET_COL] = df_chunk[TARGET_COL].values
        out_chunk["segment_label"] = labels
        out_chunk["segment_confidence"] = confidence
        for label in range(kmeans.n_clusters):
            out_chunk[f"segment_prob_{segment_id(label)}"] = soft_probs[:, label]
        chunks.append(out_chunk)
        print(f"  scored segment context rows {end:,}/{total:,}", flush=True)

    out = pd.concat(chunks, ignore_index=True)

    out = out.sort_values([MEMBER_ID_COL, OBSERVATION_DATE_COL]).reset_index(drop=True)
    out["previous_segment_label"] = out.groupby(MEMBER_ID_COL)["segment_label"].shift(1)
    out["changed_last_month"] = (
        out["previous_segment_label"].notna()
        & (out["previous_segment_label"] != out["segment_label"])
    ).astype(int)
    if TARGET_COL in out.columns:
        out["previous_state"] = out.groupby(MEMBER_ID_COL)[TARGET_COL].shift(1)
        out["state_changed_last_month"] = (
            out["previous_state"].notna()
            & (out["previous_state"] != out[TARGET_COL])
        ).astype(int)

    same_as_prev = (
        out.groupby(MEMBER_ID_COL)["segment_label"].shift(1) == out["segment_label"]
    )
    run_break = (~same_as_prev).astype(int)
    out["_run_id"] = run_break.groupby(out[MEMBER_ID_COL]).cumsum()
    out["months_in_current_segment"] = (
        out.groupby([MEMBER_ID_COL, "_run_id"]).cumcount() + 1
    )
    out = out.drop(columns=["_run_id"])
    return out


def load_or_build_segment_context(
    df: pd.DataFrame,
    artifacts: dict[str, Any],
    output_dir: Path,
    reuse_context: bool,
    chunk_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    context_path = output_dir / "segment_transition_context.parquet"
    pairs_path = output_dir / "segment_transition_pairs.parquet"
    if reuse_context and context_path.exists() and pairs_path.exists():
        print(f"Reusing checkpointed context: {context_path}", flush=True)
        segmented = pd.read_parquet(context_path)
        segmented[OBSERVATION_DATE_COL] = pd.to_datetime(segmented[OBSERVATION_DATE_COL])
        print(f"Reusing checkpointed pairs: {pairs_path}", flush=True)
        pairs = pd.read_parquet(pairs_path)
        pairs[OBSERVATION_DATE_COL] = pd.to_datetime(pairs[OBSERVATION_DATE_COL])
        pairs["next_date"] = pd.to_datetime(pairs["next_date"])
        return segmented, pairs

    print("Scoring historical segment context...", flush=True)
    segmented = attach_transition_context(df, artifacts, chunk_size=chunk_size)
    segmented.to_parquet(context_path, index=False)
    print(f"Saved context checkpoint: {context_path}", flush=True)
    pairs = build_segment_pairs(segmented)
    pairs.to_parquet(pairs_path, index=False)
    print(f"Saved pairs checkpoint: {pairs_path}", flush=True)
    return segmented, pairs


def build_segment_pairs(segmented: pd.DataFrame) -> pd.DataFrame:
    temp = segmented.sort_values([MEMBER_ID_COL, OBSERVATION_DATE_COL]).copy()
    temp["next_segment_label"] = temp.groupby(MEMBER_ID_COL)["segment_label"].shift(-1)
    temp["next_date"] = temp.groupby(MEMBER_ID_COL)[OBSERVATION_DATE_COL].shift(-1)

    dates = sorted(pd.to_datetime(temp[OBSERVATION_DATE_COL].unique()))
    next_date_lookup = {dates[i]: dates[i + 1] for i in range(len(dates) - 1)}
    temp["expected_next_date"] = temp[OBSERVATION_DATE_COL].map(next_date_lookup)
    valid = temp[
        temp["next_segment_label"].notna()
        & (temp["next_date"] == temp["expected_next_date"])
    ].copy()
    valid["next_segment_label"] = valid["next_segment_label"].astype(int)
    return valid


def build_transition_features(
    rows: pd.DataFrame,
    artifacts: dict[str, Any],
    variant: dict[str, Any],
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    X = prepare_behavioral_matrix(rows, artifacts["behavioral_cols"], artifacts["skewed_cols"])
    current_segment = pd.get_dummies(rows["segment_label"].astype(int), prefix="current_segment")
    X = pd.concat([X.reset_index(drop=True), current_segment.reset_index(drop=True)], axis=1)

    if TARGET_COL in rows.columns:
        states = pd.get_dummies(rows[TARGET_COL].fillna("unknown"), prefix="state")
        X = pd.concat([X, states.reset_index(drop=True)], axis=1)

    if variant.get("segment_confidence"):
        X["segment_confidence"] = rows["segment_confidence"].fillna(0.0).values

    if variant.get("soft_membership"):
        soft_cols = [col for col in rows.columns if col.startswith("segment_prob_S")]
        X = pd.concat([X, rows[soft_cols].reset_index(drop=True).fillna(0.0)], axis=1)

    if variant.get("temporal_context"):
        X["months_in_current_segment"] = rows["months_in_current_segment"].fillna(1).values
        X["changed_last_month"] = rows["changed_last_month"].fillna(0).values
        prev_segment = pd.get_dummies(
            rows["previous_segment_label"].fillna(-1).astype(int),
            prefix="previous_segment",
        )
        X = pd.concat([X, prev_segment.reset_index(drop=True)], axis=1)
        if "state_changed_last_month" in rows.columns:
            X["state_changed_last_month"] = rows["state_changed_last_month"].fillna(0).values

    if feature_columns is None:
        feature_columns = X.columns.tolist()
    else:
        X = X.reindex(columns=feature_columns, fill_value=0.0)
    return X.fillna(0.0), feature_columns


def make_training_frame(
    df: pd.DataFrame,
    pairs: pd.DataFrame,
    artifacts: dict[str, Any],
    variant: dict[str, Any],
    max_rows: int,
    seed: int,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, list[str], pd.Series]:
    context_cols = [
        MEMBER_ID_COL, OBSERVATION_DATE_COL, "segment_label", "next_segment_label",
        "next_date", "segment_confidence", "previous_segment_label",
        "changed_last_month", "months_in_current_segment",
    ]
    context_cols.extend([col for col in pairs.columns if col.startswith("segment_prob_S")])
    for optional in [TARGET_COL, "previous_state", "state_changed_last_month"]:
        if optional in pairs.columns:
            context_cols.append(optional)
    context_cols = list(dict.fromkeys(context_cols))
    rows = pairs[context_cols].merge(df, on=[MEMBER_ID_COL, OBSERVATION_DATE_COL], how="left")
    if f"{TARGET_COL}_x" in rows.columns:
        rows[TARGET_COL] = rows[f"{TARGET_COL}_x"].combine_first(rows.get(f"{TARGET_COL}_y"))
        rows = rows.drop(columns=[c for c in [f"{TARGET_COL}_x", f"{TARGET_COL}_y"] if c in rows.columns])

    if max_rows and len(rows) > max_rows:
        rows = rows.sample(max_rows, random_state=seed)
    X, feature_columns = build_transition_features(rows, artifacts, variant, feature_columns)
    y = rows["next_segment_label"].astype(int).values
    return X, y, feature_columns, rows[OBSERVATION_DATE_COL]


def fit_model(
    X: pd.DataFrame,
    y: np.ndarray,
    row_dates: pd.Series,
    variant: dict[str, Any],
    seed: int,
) -> HistGradientBoostingClassifier:
    sample_weight = compute_sample_weight(class_weight="balanced", y=y).astype(float)
    strength = float(variant.get("recent_weight", 0.0))
    if strength > 0:
        month_rank = pd.to_datetime(row_dates).rank(method="dense").astype(float)
        if month_rank.max() > month_rank.min():
            recency = (month_rank - month_rank.min()) / (month_rank.max() - month_rank.min())
            sample_weight *= 1.0 + strength * recency.to_numpy()

    model = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=140,
        max_leaf_nodes=31,
        l2_regularization=0.05,
        random_state=seed,
    )
    model.fit(X, y, sample_weight=sample_weight)
    return model


def full_probability_matrix(model: HistGradientBoostingClassifier, X: pd.DataFrame, n_segments: int) -> np.ndarray:
    probs = model.predict_proba(X)
    full = np.zeros((len(X), n_segments), dtype=float)
    for idx, label in enumerate(model.classes_):
        full[:, int(label)] = probs[:, idx]
    row_sums = full.sum(axis=1, keepdims=True)
    return np.divide(full, row_sums, out=np.full_like(full, 1.0 / n_segments), where=row_sums > 0)


def metric_row(
    model_name: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    train_rows: int,
    feature_count: int,
    blend_alpha: float,
) -> dict[str, Any]:
    pred = probs.argmax(axis=1)
    return {
        "model": model_name,
        "train_rows": int(train_rows),
        "validation_rows": int(len(y_true)),
        "feature_count": int(feature_count),
        "blend_alpha_supervised": float(blend_alpha),
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted")),
        "mean_confidence": float(probs.max(axis=1).mean()),
    }


def validate_grid(
    df: pd.DataFrame,
    pairs: pd.DataFrame,
    segmented: pd.DataFrame,
    artifacts: dict[str, Any],
    output_dir: Path,
    max_train_rows: int,
    max_validation_rows: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any], list[str], HistGradientBoostingClassifier]:
    dates = sorted(pd.to_datetime(df[OBSERVATION_DATE_COL].unique()))
    validation_date = dates[-1]
    train_pairs = pairs[pairs["next_date"] < validation_date].copy()
    val_pairs = pairs[pairs["next_date"] == validation_date].copy()
    if max_validation_rows and len(val_pairs) > max_validation_rows:
        val_pairs = val_pairs.sample(max_validation_rows, random_state=seed)
    if train_pairs.empty or val_pairs.empty:
        raise ValueError("Not enough adjacent monthly pairs for holdout validation.")

    n_segments = artifacts["kmeans"].n_clusters
    transition_matrix = compute_segment_transition_matrix(
        segmented[segmented[OBSERVATION_DATE_COL] < validation_date],
        n_segments,
    )
    y_val = val_pairs["next_segment_label"].astype(int).values
    markov_probs = transition_matrix[val_pairs["segment_label"].astype(int).values]

    rows = [
        metric_row("markov_baseline", y_val, markov_probs, len(train_pairs), 0, 0.0)
    ]
    print(
        f"Validation setup: train_pairs={len(train_pairs):,}, "
        f"val_pairs={len(val_pairs):,}, n_segments={n_segments}",
        flush=True,
    )
    trained: dict[str, tuple[HistGradientBoostingClassifier, list[str], dict[str, Any]]] = {}

    for variant in VARIANTS:
        print(f"Training variant: {variant['name']}", flush=True)
        X_train, y_train, feature_columns, train_dates = make_training_frame(
            df, train_pairs, artifacts, variant, max_train_rows, seed
        )
        print(
            f"  rows={len(X_train):,}, features={len(feature_columns):,}",
            flush=True,
        )
        model = fit_model(X_train, y_train, train_dates, variant, seed)
        X_val, _, _, _ = make_training_frame(
            df, val_pairs, artifacts, variant, 0, seed, feature_columns
        )
        supervised_probs = full_probability_matrix(model, X_val, n_segments)
        trained[variant["name"]] = (model, feature_columns, variant)

        for alpha in BLEND_ALPHAS:
            probs = alpha * supervised_probs + (1.0 - alpha) * markov_probs
            probs = probs / probs.sum(axis=1, keepdims=True)
            name = variant["name"] if alpha == 1.0 else f"{variant['name']}_blend_{alpha:.1f}"
            row = metric_row(name, y_val, probs, len(X_train), len(feature_columns), alpha)
            row["variant"] = variant["name"]
            row["uses_segment_confidence"] = bool(variant.get("segment_confidence"))
            row["uses_soft_membership"] = bool(variant.get("soft_membership"))
            row["uses_temporal_context"] = bool(variant.get("temporal_context"))
            row["recent_weight_strength"] = float(variant.get("recent_weight", 0.0))
            rows.append(row)
        best_so_far = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).iloc[0]
        print(
            f"  best so far: {best_so_far['model']} macro_f1={best_so_far['macro_f1']:.4f}",
            flush=True,
        )

    metrics = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    metrics.to_csv(output_dir / VALIDATION_FILE, index=False)
    best = metrics.iloc[0].to_dict()
    best_variant_name = best.get("variant", "baseline_supervised")
    if best["model"] == "markov_baseline":
        best_variant_name = "baseline_supervised"
        best["blend_alpha_supervised"] = 1.0
    model, feature_columns, variant = trained[best_variant_name]
    variant = dict(variant)
    variant["blend_alpha_supervised"] = float(best["blend_alpha_supervised"])
    return metrics, variant, feature_columns, model


def write_permutation_importance(
    model: HistGradientBoostingClassifier,
    df: pd.DataFrame,
    pairs: pd.DataFrame,
    artifacts: dict[str, Any],
    variant: dict[str, Any],
    feature_columns: list[str],
    output_dir: Path,
    max_rows: int,
    n_repeats: int,
    seed: int,
) -> pd.DataFrame:
    dates = sorted(pd.to_datetime(df[OBSERVATION_DATE_COL].unique()))
    val_pairs = pairs[pairs["next_date"] == dates[-1]].copy()
    X_val, y_val, _, _ = make_training_frame(df, val_pairs, artifacts, variant, 0, seed, feature_columns)
    if max_rows and len(X_val) > max_rows:
        sample_idx = np.random.default_rng(seed).choice(len(X_val), size=max_rows, replace=False)
        X_val = X_val.iloc[sample_idx]
        y_val = y_val[sample_idx]

    print(
        f"Running permutation importance on {len(X_val):,} rows, "
        f"{len(X_val.columns):,} features, repeats={n_repeats}",
        flush=True,
    )
    result = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="f1_macro",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )
    importance = pd.DataFrame({
        "feature": X_val.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False)
    importance.to_csv(output_dir / IMPORTANCE_FILE, index=False)
    return importance


def train_final_artifact(
    df: pd.DataFrame,
    pairs: pd.DataFrame,
    artifacts: dict[str, Any],
    variant: dict[str, Any],
    model_dir: Path,
    max_train_rows: int,
    seed: int,
) -> dict[str, Any]:
    X_train, y_train, feature_columns, train_dates = make_training_frame(
        df, pairs, artifacts, variant, max_train_rows, seed
    )
    model = fit_model(X_train, y_train, train_dates, variant, seed)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / MODEL_FILE)
    save_json(feature_columns, model_dir / FEATURES_FILE)

    metadata = {
        "model_type": "HistGradientBoostingClassifier",
        "target": "next anchored segment label",
        "train_rows": int(len(X_train)),
        "feature_count": int(len(feature_columns)),
        "classes": [int(label) for label in model.classes_],
        "class_segment_ids": [segment_id(int(label)) for label in model.classes_],
        "variant": variant,
        "blend_alpha_supervised": float(variant.get("blend_alpha_supervised", 1.0)),
        "random_seed": seed,
    }
    save_json(metadata, model_dir / METADATA_FILE)
    return metadata


def run_training(args: argparse.Namespace) -> dict[str, Path]:
    output_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.fast_mode:
        args.max_validation_train_rows = min(args.max_validation_train_rows, 80_000)
        args.max_validation_rows = min(args.max_validation_rows, 80_000)
        args.max_final_train_rows = 100_000 if args.max_final_train_rows == 0 else min(args.max_final_train_rows, 100_000)
        args.max_importance_rows = min(args.max_importance_rows, 3_000)
        args.importance_repeats = min(args.importance_repeats, 2)
        print(
            "FAST_MODE enabled: capped validation train rows=80k, validation rows=80k, "
            "final rows=100k, importance rows=3k, repeats=2",
            flush=True,
        )

    print("Loading feature matrix...", flush=True)
    df = load_feature_matrix(args.feature_matrix)
    print(f"Loaded rows={len(df):,}, members={df[MEMBER_ID_COL].nunique():,}", flush=True)
    artifacts = load_clustering_artifacts(model_dir)
    segmented, pairs = load_or_build_segment_context(
        df,
        artifacts,
        output_dir,
        args.reuse_context,
        args.context_chunk_size,
    )
    if pairs.empty:
        raise ValueError("No adjacent monthly segment pairs found.")
    print(f"Adjacent monthly pairs={len(pairs):,}", flush=True)

    if args.skip_validation_grid:
        final_variant = get_variant(args.final_variant)
        final_variant["blend_alpha_supervised"] = float(args.blend_alpha_supervised)
        print(
            "Skipping validation grid; training one final variant: "
            f"{final_variant['name']}",
            flush=True,
        )
        print(
            "Final training rows: "
            + ("all adjacent pairs" if args.max_final_train_rows == 0 else f"{args.max_final_train_rows:,}"),
            flush=True,
        )
        metadata = train_final_artifact(
            df,
            pairs,
            artifacts,
            final_variant,
            model_dir,
            args.max_final_train_rows,
            args.random_seed,
        )
        metadata["holdout_validation_best"] = {
            "model": final_variant["name"],
            "note": (
                "Validation grid skipped for final artifact build. "
                "Use stored last-month validation results for model-selection evidence."
            ),
        }
        metadata["top_permutation_features"] = []
        save_json(metadata, output_dir / "segment_transition_training_summary.json")
        save_json(metadata, model_dir / METADATA_FILE)

        paths = {
            "model": model_dir / MODEL_FILE,
            "features": model_dir / FEATURES_FILE,
            "metadata": model_dir / METADATA_FILE,
            "training_summary": output_dir / "segment_transition_training_summary.json",
        }
        print("Segment transition final artifact training complete.")
        for name, path in paths.items():
            print(f"  {name}: {path}")
        return paths

    validation_metrics, best_variant, best_features, best_model = validate_grid(
        df,
        pairs,
        segmented,
        artifacts,
        output_dir,
        args.max_validation_train_rows,
        args.max_validation_rows,
        args.random_seed,
    )
    importance = write_permutation_importance(
        best_model,
        df,
        pairs,
        artifacts,
        best_variant,
        best_features,
        output_dir,
        args.max_importance_rows,
        args.importance_repeats,
        args.random_seed,
    )
    print("Training final production artifact...", flush=True)
    metadata = train_final_artifact(
        df,
        pairs,
        artifacts,
        best_variant,
        model_dir,
        args.max_final_train_rows,
        args.random_seed,
    )
    metadata["holdout_validation_best"] = validation_metrics.iloc[0].to_dict()
    metadata["top_permutation_features"] = importance.head(20).to_dict("records")
    save_json(metadata, output_dir / "segment_transition_training_summary.json")
    save_json(metadata, model_dir / METADATA_FILE)

    paths = {
        "model": model_dir / MODEL_FILE,
        "features": model_dir / FEATURES_FILE,
        "metadata": model_dir / METADATA_FILE,
        "validation": output_dir / VALIDATION_FILE,
        "permutation_importance": output_dir / IMPORTANCE_FILE,
        "training_summary": output_dir / "segment_transition_training_summary.json",
    }
    print("Segment transition model training complete.")
    for name, path in paths.items():
        print(f"  {name}: {path}")
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train supervised next-segment transition model.")
    parser.add_argument("--feature_matrix", required=True)
    parser.add_argument("--model_dir", default="models")
    parser.add_argument("--output_dir", default="outputs/evaluation/segment_transition_model")
    parser.add_argument("--max_validation_train_rows", type=int, default=250000)
    parser.add_argument("--max_validation_rows", type=int, default=0, help="0 means validate on all last-month pairs.")
    parser.add_argument("--max_final_train_rows", type=int, default=0, help="0 means use all adjacent monthly pairs.")
    parser.add_argument("--max_importance_rows", type=int, default=30000)
    parser.add_argument("--importance_repeats", type=int, default=4)
    parser.add_argument("--fast_mode", action="store_true", help="Run a capped smoke test before expensive full training.")
    parser.add_argument(
        "--reuse_context",
        action="store_true",
        help="Reuse checkpointed segment context and adjacent pairs from output_dir if available.",
    )
    parser.add_argument(
        "--context_chunk_size",
        type=int,
        default=250000,
        help="Rows per chunk when scoring historical segment context.",
    )
    parser.add_argument(
        "--skip_validation_grid",
        action="store_true",
        help="Train one final variant directly and save artifacts without running the full ablation grid.",
    )
    parser.add_argument(
        "--final_variant",
        default="baseline_supervised",
        choices=[variant["name"] for variant in VARIANTS],
        help="Variant to train when --skip_validation_grid is set.",
    )
    parser.add_argument(
        "--blend_alpha_supervised",
        type=float,
        default=1.0,
        help="Stored metadata blend alpha for final supervised model.",
    )
    parser.add_argument("--random_seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
