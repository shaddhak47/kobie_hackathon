import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.outputs import (
    MEMBER_ID_COL,
    OBSERVATION_DATE_COL,
    TARGET_COL,
    compute_segment_transition_matrix,
    load_clustering_artifacts,
    prepare_behavioral_matrix,
    score_segments,
    segment_id,
)


RANDOM_SEED = 42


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


def load_feature_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "obs_date" in df.columns and OBSERVATION_DATE_COL not in df.columns:
        df = df.rename(columns={"obs_date": OBSERVATION_DATE_COL})
    df[OBSERVATION_DATE_COL] = pd.to_datetime(df[OBSERVATION_DATE_COL])
    return df.sort_values([MEMBER_ID_COL, OBSERVATION_DATE_COL]).reset_index(drop=True)


def sample_members(df: pd.DataFrame, sample_members_n: int | None, seed: int) -> pd.DataFrame:
    if not sample_members_n or sample_members_n <= 0:
        return df
    members = pd.Series(df[MEMBER_ID_COL].unique())
    if len(members) <= sample_members_n:
        return df
    chosen = members.sample(sample_members_n, random_state=seed)
    return df[df[MEMBER_ID_COL].isin(set(chosen))].copy()


def attach_anchor_segments(df: pd.DataFrame, artifacts: dict[str, Any]) -> pd.DataFrame:
    labels, probs = score_segments(df, artifacts, include_probabilities=True)
    out = df[[MEMBER_ID_COL, OBSERVATION_DATE_COL]].copy()
    if TARGET_COL in df.columns:
        out[TARGET_COL] = df[TARGET_COL].values
    out["segment_label"] = labels.astype(int)
    out["segment_id"] = [segment_id(label) for label in labels]
    out["segment_confidence"] = probs[np.arange(len(labels)), labels] if probs is not None else np.nan
    return out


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


def confidence_deciles(y_true: np.ndarray, y_pred: np.ndarray, confidence: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred,
        "confidence": confidence,
        "correct": y_true == y_pred,
    })
    ranked = df["confidence"].rank(method="first")
    df["confidence_decile"] = pd.qcut(ranked, q=10, labels=False, duplicates="drop") + 1
    return df.groupby("confidence_decile").agg(
        members=("correct", "size"),
        avg_confidence=("confidence", "mean"),
        accuracy=("correct", "mean"),
    ).reset_index()


def evaluate_predictions(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    model_name: str,
    n_segments: int,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    y_pred = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    metrics = {
        "model": model_name,
        "n_val": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "mean_confidence": float(confidence.mean()),
        "predicted_change_rate": float((y_pred != y_true).mean()),
    }
    labels = list(range(n_segments))
    confusion = pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=labels),
        index=[segment_id(i) for i in labels],
        columns=[segment_id(i) for i in labels],
    )
    calibration = confidence_deciles(y_true, y_pred, confidence)
    calibration.insert(0, "model", model_name)
    return metrics, confusion, calibration


def markov_last_month_validation(
    df: pd.DataFrame,
    artifacts: dict[str, Any],
    output_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame]:
    dates = sorted(pd.to_datetime(df[OBSERVATION_DATE_COL].unique()))
    if len(dates) < 3:
        raise ValueError("Need at least three monthly snapshots for last-month validation.")
    train_until = dates[-2]
    validation_date = dates[-1]

    history = df[df[OBSERVATION_DATE_COL] <= train_until].copy()
    current = df[df[OBSERVATION_DATE_COL] == train_until].copy()
    future = df[df[OBSERVATION_DATE_COL] == validation_date].copy()

    history_segmented = attach_anchor_segments(history, artifacts)
    current_segmented = attach_anchor_segments(current, artifacts)
    future_segmented = attach_anchor_segments(future, artifacts)

    n_segments = artifacts["kmeans"].n_clusters
    transition_matrix = compute_segment_transition_matrix(history_segmented, n_segments)
    validation = current_segmented[[MEMBER_ID_COL, "segment_label"]].merge(
        future_segmented[[MEMBER_ID_COL, "segment_label"]],
        on=MEMBER_ID_COL,
        suffixes=("_current", "_true_next"),
    )
    probs = transition_matrix[validation["segment_label_current"].astype(int).values]

    metrics, confusion, calibration = evaluate_predictions(
        validation["segment_label_true_next"].astype(int).values,
        probs,
        "markov_segment_transition",
        n_segments,
    )
    metrics["train_until"] = train_until.strftime("%Y-%m-%d")
    metrics["validation_date"] = validation_date.strftime("%Y-%m-%d")

    confusion.to_csv(output_dir / "last_month_markov_confusion.csv")
    calibration.to_csv(output_dir / "last_month_markov_calibration.csv", index=False)
    pd.DataFrame(transition_matrix, index=[segment_id(i) for i in range(n_segments)], columns=[segment_id(i) for i in range(n_segments)]).to_csv(
        output_dir / "last_month_markov_transition_matrix.csv"
    )
    return metrics, validation


def make_supervised_training_frame(
    df: pd.DataFrame,
    segmented_pairs: pd.DataFrame,
    artifacts: dict[str, Any],
    max_train_rows: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    feature_cols = artifacts["behavioral_cols"]
    pair_keys = segmented_pairs[[MEMBER_ID_COL, OBSERVATION_DATE_COL, "segment_label", "next_segment_label"]].copy()
    merged = pair_keys.merge(df, on=[MEMBER_ID_COL, OBSERVATION_DATE_COL], how="left")
    if max_train_rows and len(merged) > max_train_rows:
        merged = merged.sample(max_train_rows, random_state=seed)

    X = prepare_behavioral_matrix(merged, feature_cols, artifacts["skewed_cols"])
    segment_dummies = pd.get_dummies(merged["segment_label"].astype(int), prefix="current_segment")
    X = pd.concat([X.reset_index(drop=True), segment_dummies.reset_index(drop=True)], axis=1)
    if TARGET_COL in merged.columns:
        state_dummies = pd.get_dummies(merged[TARGET_COL].fillna("unknown"), prefix="state")
        X = pd.concat([X, state_dummies.reset_index(drop=True)], axis=1)
    y = merged["next_segment_label"].astype(int).values
    return X, y


def train_supervised_next_segment(
    df: pd.DataFrame,
    artifacts: dict[str, Any],
    validation_pairs: pd.DataFrame,
    output_dir: Path,
    max_train_rows: int,
    seed: int,
) -> tuple[dict[str, Any], HistGradientBoostingClassifier | None, list[str]]:
    dates = sorted(pd.to_datetime(df[OBSERVATION_DATE_COL].unique()))
    train_until = dates[-2]
    history = df[df[OBSERVATION_DATE_COL] <= train_until].copy()
    history_segmented = attach_anchor_segments(history, artifacts)
    all_pairs = build_segment_pairs(history_segmented)
    train_pairs = all_pairs[all_pairs["next_date"] < dates[-1]].copy()
    if train_pairs.empty:
        return {"model": "supervised_next_segment", "status": "skipped_no_training_pairs"}, None, []

    X_train, y_train = make_supervised_training_frame(df, train_pairs, artifacts, max_train_rows, seed)
    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
    model = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=140,
        max_leaf_nodes=31,
        l2_regularization=0.05,
        random_state=seed,
    )
    model.fit(X_train, y_train, sample_weight=sample_weight)

    validation_current = validation_pairs.rename(columns={"segment_label_current": "segment_label"})
    validation_current = validation_current[[MEMBER_ID_COL, "segment_label"]].merge(
        df[df[OBSERVATION_DATE_COL] == dates[-2]],
        on=MEMBER_ID_COL,
        how="left",
    )
    validation_current[OBSERVATION_DATE_COL] = dates[-2]
    X_val = prepare_behavioral_matrix(validation_current, artifacts["behavioral_cols"], artifacts["skewed_cols"])
    X_val = pd.concat(
        [X_val.reset_index(drop=True), pd.get_dummies(validation_current["segment_label"].astype(int), prefix="current_segment").reset_index(drop=True)],
        axis=1,
    )
    if TARGET_COL in validation_current.columns:
        X_val = pd.concat(
            [X_val, pd.get_dummies(validation_current[TARGET_COL].fillna("unknown"), prefix="state").reset_index(drop=True)],
            axis=1,
        )
    X_val = X_val.reindex(columns=X_train.columns, fill_value=0.0)
    probs = model.predict_proba(X_val)

    n_segments = artifacts["kmeans"].n_clusters
    full_probs = np.zeros((len(X_val), n_segments), dtype=float)
    for idx, label in enumerate(model.classes_):
        full_probs[:, int(label)] = probs[:, idx]
    row_sums = full_probs.sum(axis=1, keepdims=True)
    full_probs = np.divide(full_probs, row_sums, out=np.full_like(full_probs, 1.0 / n_segments), where=row_sums > 0)

    y_true = validation_pairs["segment_label_true_next"].astype(int).values
    metrics, confusion, calibration = evaluate_predictions(
        y_true,
        full_probs,
        "supervised_next_segment_hgb",
        n_segments,
    )
    metrics["train_rows"] = int(len(X_train))
    metrics["feature_count"] = int(len(X_train.columns))
    confusion.to_csv(output_dir / "last_month_supervised_confusion.csv")
    calibration.to_csv(output_dir / "last_month_supervised_calibration.csv", index=False)
    pd.DataFrame({
        "feature": X_train.columns,
    }).to_csv(output_dir / "supervised_feature_columns.csv", index=False)
    return metrics, model, X_train.columns.tolist()


def pca_ablation(
    df: pd.DataFrame,
    artifacts: dict[str, Any],
    output_dir: Path,
    sample_size: int,
    seed: int,
) -> pd.DataFrame:
    dates = sorted(pd.to_datetime(df[OBSERVATION_DATE_COL].unique()))
    train_date = dates[-2]
    validation_date = dates[-1]
    train = df[df[OBSERVATION_DATE_COL] == train_date].copy()
    validation = df[df[OBSERVATION_DATE_COL] == validation_date].copy()
    n_segments = artifacts["kmeans"].n_clusters

    X_train = prepare_behavioral_matrix(train, artifacts["behavioral_cols"], artifacts["skewed_cols"])
    X_val = prepare_behavioral_matrix(validation, artifacts["behavioral_cols"], artifacts["skewed_cols"])
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    configs = []
    for name, train_matrix, val_matrix, n_components in [
        ("kmeans_pca_85", None, None, "auto"),
        ("kmeans_no_pca", X_train_scaled, X_val_scaled, X_train_scaled.shape[1]),
    ]:
        if name == "kmeans_pca_85":
            pca = PCA(n_components=0.85, random_state=seed)
            train_matrix = pca.fit_transform(X_train_scaled)
            val_matrix = pca.transform(X_val_scaled)
            n_components = train_matrix.shape[1]

        model = KMeans(n_clusters=n_segments, random_state=seed, n_init=5)
        train_labels = model.fit_predict(train_matrix)
        val_labels = model.predict(val_matrix)
        sample_idx = np.random.default_rng(seed).choice(
            len(train_matrix),
            size=min(sample_size, len(train_matrix)),
            replace=False,
        )
        sil = silhouette_score(train_matrix[sample_idx], train_labels[sample_idx])
        db = davies_bouldin_score(train_matrix[sample_idx], train_labels[sample_idx])

        common = train[[MEMBER_ID_COL]].copy()
        common["train_label"] = train_labels
        val_common = validation[[MEMBER_ID_COL]].copy()
        val_common["val_label"] = val_labels
        joined = common.merge(val_common, on=MEMBER_ID_COL, how="inner")
        retention = float((joined["train_label"] == joined["val_label"]).mean())
        ari = float(adjusted_rand_score(joined["train_label"], joined["val_label"]))
        min_share = float(pd.Series(train_labels).value_counts(normalize=True).min())
        max_share = float(pd.Series(train_labels).value_counts(normalize=True).max())
        configs.append({
            "configuration": name,
            "train_date": train_date.strftime("%Y-%m-%d"),
            "validation_date": validation_date.strftime("%Y-%m-%d"),
            "n_components_or_features": int(n_components),
            "silhouette": float(sil),
            "davies_bouldin": float(db),
            "month_to_month_retention": retention,
            "month_to_month_ari": ari,
            "min_cluster_share": min_share,
            "max_cluster_share": max_share,
            "interpretability_note": (
                "Clusters in PCA space; explain with original-feature profiles."
                if name == "kmeans_pca_85"
                else "Direct original-feature clustering; easier to explain but more collinear/noisy."
            ),
        })

    result = pd.DataFrame(configs)
    result.to_csv(output_dir / "pca_ablation.csv", index=False)
    return result


def maybe_write_shap(
    model: HistGradientBoostingClassifier | None,
    feature_names: list[str],
    supervised_metrics: dict[str, Any],
    markov_metrics: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    shap_status = {
        "attempted": False,
        "reason": "supervised model did not beat Markov macro F1; SHAP not forced",
    }
    if model is None:
        shap_status["reason"] = "supervised model was not trained"
        save_json(shap_status, output_dir / "shap_status.json")
        return shap_status
    if supervised_metrics.get("macro_f1", 0.0) <= markov_metrics.get("macro_f1", 0.0):
        save_json(shap_status, output_dir / "shap_status.json")
        return shap_status
    try:
        import shap  # type: ignore
    except Exception as exc:
        shap_status = {
            "attempted": True,
            "reason": f"supervised model beat Markov, but shap is unavailable: {type(exc).__name__}: {exc}",
        }
        save_json(shap_status, output_dir / "shap_status.json")
        return shap_status

    shap_status = {
        "attempted": True,
        "reason": "SHAP package is available, but HistGradientBoostingClassifier support is environment-dependent; use permutation importance if SHAP fails.",
        "feature_count": len(feature_names),
    }
    save_json(shap_status, output_dir / "shap_status.json")
    return shap_status


def write_methodology_summary(
    output_dir: Path,
    metrics: list[dict[str, Any]],
    ablation: pd.DataFrame,
    shap_status: dict[str, Any],
) -> None:
    metrics_df = pd.DataFrame(metrics)
    best = metrics_df.sort_values("macro_f1", ascending=False).iloc[0]
    lines = [
        "# Validation Suite Summary",
        "",
        "This suite simulates the final hidden-month setup by training transition evidence through the penultimate available month and validating against the last available month.",
        "",
        "## Last-Month Transition Validation",
    ]
    for _, row in metrics_df.iterrows():
        lines.append(
            f"- {row['model']}: accuracy {row['accuracy']:.4f}, macro F1 {row['macro_f1']:.4f}, weighted F1 {row['weighted_f1']:.4f}, mean confidence {row['mean_confidence']:.4f}."
        )
    lines.extend([
        "",
        f"Decision: `{best['model']}` is the best challenger by macro F1 in this simulation.",
        "",
        "## PCA Ablation",
    ])
    for _, row in ablation.iterrows():
        lines.append(
            f"- {row['configuration']}: silhouette {row['silhouette']:.4f}, DB {row['davies_bouldin']:.4f}, retention {row['month_to_month_retention']:.4f}, ARI {row['month_to_month_ari']:.4f}. {row['interpretability_note']}"
        )
    lines.extend([
        "",
        "## SHAP Decision",
        f"- {shap_status['reason']}",
        "",
        "## Methodology Use",
        "- Report this as Hypothesis -> Experiment -> Result -> Decision evidence in METHODOLOGY.md.",
        "- Keep HDBSCAN as a considered-but-rejected alternative because business-important low-density members should not be discarded as noise.",
    ])
    (output_dir / "validation_summary.md").write_text("\n".join(lines), encoding="utf-8")


def run_validation(args: argparse.Namespace) -> dict[str, Path]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_feature_matrix(Path(args.feature_matrix))
    df = sample_members(df, args.sample_members, args.random_seed)
    artifacts = load_clustering_artifacts(args.model_dir)

    markov_metrics, validation_pairs = markov_last_month_validation(df, artifacts, output_dir)
    supervised_metrics, supervised_model, supervised_features = train_supervised_next_segment(
        df,
        artifacts,
        validation_pairs,
        output_dir,
        args.max_train_rows,
        args.random_seed,
    )
    ablation = pca_ablation(df, artifacts, output_dir, args.cluster_sample, args.random_seed)
    shap_status = maybe_write_shap(
        supervised_model,
        supervised_features,
        supervised_metrics,
        markov_metrics,
        output_dir,
    )
    metrics = [markov_metrics]
    if "accuracy" in supervised_metrics:
        metrics.append(supervised_metrics)
    pd.DataFrame(metrics).to_csv(output_dir / "last_month_validation_metrics.csv", index=False)
    write_methodology_summary(output_dir, metrics, ablation, shap_status)

    paths = {
        "metrics": output_dir / "last_month_validation_metrics.csv",
        "pca_ablation": output_dir / "pca_ablation.csv",
        "summary": output_dir / "validation_summary.md",
        "shap_status": output_dir / "shap_status.json",
    }
    print("Validation suite complete.")
    for name, path in paths.items():
        print(f"  {name}: {path}")
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run last-month validation and clustering ablations.")
    parser.add_argument("--feature_matrix", required=True)
    parser.add_argument("--model_dir", default="models")
    parser.add_argument("--output_dir", default="outputs/evaluation/validation_suite")
    parser.add_argument("--sample_members", type=int, default=80000, help="Member sample for fast validation; 0 means all members.")
    parser.add_argument("--max_train_rows", type=int, default=250000)
    parser.add_argument("--cluster_sample", type=int, default=40000)
    parser.add_argument("--random_seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


if __name__ == "__main__":
    run_validation(parse_args())
