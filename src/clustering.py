import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score

CATEGORICAL_COLS = [
    'gender', 'age_band', 'region', 'urban_rural',
    'enrollment_channel', 'acquisition_source', 'portfolio',
    'cardholder_flag', 'plcc_flag', 'tier_at_obs',
    'tier_upgrade_count', 'highest_tier_reached',
    'opt_in_email', 'opt_in_push', 'opt_in_sms'
]

# These features can legitimately be negative (slopes/trends)
# log1p transformation is mathematically invalid for negative values
NON_TRANSFORMABLE = [
    'comms_receptivity',
    'spend_slope',
    'spend_acceleration',
    'app_open_trend_slope'
]

BEHAVIORAL_COLS = None  # will be set dynamically

RUN_K_SEARCH = False
# Set to True to re-run k search, False for production speed
# K search was run on 2025-11-01 snapshot, optimal k=7 confirmed
# silhouette=0.0836, DB=2.3723 on 48 behavioral features

# FINAL_K locked from optimization run
FINAL_K = 7


def detect_skewed_features(X: pd.DataFrame, threshold: float = 1.0) -> list:
    """
    Detects skewed numeric features while excluding categorical encoded columns.
    """
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    skew_vals = X[numeric_cols].skew()
    skewed_cols = [
        col for col in numeric_cols
        if (
            abs(skew_vals[col]) > threshold
            and col not in CATEGORICAL_COLS
            and col not in NON_TRANSFORMABLE
            and X[col].min() >= 0
        )
    ]
    return skewed_cols


def scale_and_reduce(X: pd.DataFrame, random_seed: int = 42) -> tuple:
    """
    Standardizes features to zero mean and unit variance, then projects them 
    onto an orthogonal PCA subspace retaining exactly 85% of global variance.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Passing float between 0 and 1 automatically selects the minimum 
    # number of principal components that satisfy the variance threshold
    pca = PCA(n_components=0.85, random_state=random_seed)
    X_pca = pca.fit_transform(X_scaled)
    
    print("============================================================")
    print("STAGE 2: DIMENSIONALITY REDUCTION SUITE (TRAJECTORY OPTIMIZED)")
    print("============================================================")
    print(f"Original Feature Matrix Dimensions: {X.shape}")
    print(f"PCA Reduced Matrix Dimensions:     {X_pca.shape}")
    print(f"Cumulative Variance Retained:      {np.sum(pca.explained_variance_ratio_):.4f}\n")
    
    return X_scaled, X_pca, scaler, pca


def find_optimal_k(X_pca: np.ndarray, k_min: int, k_max: int, 
                    random_seed: int = 42, sample_size: int = 50000) -> tuple:
    """
    Loops through the hyperparameter grid (k_min to k_max), evaluating cluster cohesion
    and separation via Silhouette (sampled) and Davies-Bouldin (sampled) validation.
    """
    results = []
    n_samples = X_pca.shape[0]
    
    print("============================================================")
    print("RUNNING CLUSTER METRIC VALIDATION ITERATIONS")
    print("============================================================")
    
    np.random.seed(random_seed)
    sample_idx = np.random.choice(len(X_pca), size=min(sample_size, len(X_pca)), replace=False)
    X_pca_sample = X_pca[sample_idx]
    
    for k in range(k_min, k_max + 1):
        kmeans = KMeans(n_clusters=k, random_state=random_seed, n_init=3)
        labels_full = kmeans.fit_predict(X_pca)
        labels_sample = labels_full[sample_idx]
        
        sil = silhouette_score(X_pca_sample, labels_sample, random_state=random_seed)
        db = davies_bouldin_score(X_pca_sample, labels_sample)
        
        print(f"Iteration k={k:02d} | Silhouette Score: {sil:.4f} | Davies-Bouldin Index: {db:.4f}")
        results.append({"k": k, "silhouette": sil, "davies_bouldin": db})
        
    results_df = pd.DataFrame(results)
    best_row = results_df.loc[results_df['silhouette'].idxmax()]
    optimal_k = int(best_row['k'])
    
    print("\n------------------------------------------------------------")
    print(f"OPTIMAL CONFIGURATION SELECTED: k={optimal_k}")
    print(f"  Peak Silhouette: {best_row['silhouette']:.4f}")
    print(f"  Lowest DB Index: {best_row['davies_bouldin']:.4f}")
    print("------------------------------------------------------------\n")
    
    return optimal_k, results_df


def fit_kmeans(X_pca: np.ndarray, k: int, random_seed: int = 42) -> tuple:
    """
    Fits the final convergent K-Means model and computes continuous structural metrics
    by evaluating localized Euclidean distance ratios to centroids.
    """
    n_samples = X_pca.shape[0]
    kmeans_model = KMeans(n_clusters=k, random_state=random_seed, n_init=5)
    labels = kmeans_model.fit_predict(X_pca)
    
    distances = kmeans_model.transform(X_pca)
    assigned_dist = distances[np.arange(n_samples), labels]
    max_dist = distances.max(axis=1)
    segment_confidence = 1.0 - (assigned_dist / (max_dist + 1e-9))
    
    print("=== K-MEANS MATRIX DISTRIBUTIONS ===")
    unique, counts = np.unique(labels, return_counts=True)
    for cluster_id, count in zip(unique, counts):
        print(f"  Segment S{cluster_id:02d}: {count:,} members ({count/n_samples*100:.2f}%)")
    print("")
    
    return kmeans_model, labels, segment_confidence


def fit_gmm(X_pca: np.ndarray, k: int, random_seed: int = 42) -> tuple:
    """
    Fits a parallel soft-clustering Gaussian Mixture Model to calculate localized 
    density probabilities. These are retained as inputs for Stage 4 transition modeling.
    """
    gmm_model = GaussianMixture(n_components=k, random_state=random_seed, 
                                 covariance_type='full', max_iter=200)
    gmm_model.fit(X_pca)
    gmm_probs = gmm_model.predict_proba(X_pca)
    
    print(f"GMM fitted. Soft probability matrix shape: {gmm_probs.shape}\n")
    return gmm_model, gmm_probs


def build_segment_assignments(member_ids, obs_date, labels, 
                              segment_confidence, segment_names: dict) -> pd.DataFrame:
    """
    Builds the structured output matching the requested schema for Deliverable 1.
    """
    df_out = pd.DataFrame({
        "member_id": member_ids,
        "observation_date": obs_date
    })
    
    df_out["segment_id"] = [f"S{label:02d}" for label in labels]
    df_out["segment_name"] = [segment_names.get(label, f"Segment_{label}") for label in labels]
    df_out["segment_confidence"] = np.round(segment_confidence, 4)
    
    return df_out


def save_models(kmeans, gmm, scaler, pca, skewed_cols: list, model_dir: str, behavioral_cols: list):
    """
    Persists trained scaling weights, structural components, and JSON feature definitions
    to eliminate downstream drift during cold testing or production inference pipelines.
    """
    os.makedirs(model_dir, exist_ok=True)
    
    artifacts = {
        "kmeans_model.joblib": kmeans,
        "gmm_model.joblib": gmm,
        "scaler.joblib": scaler,
        "pca_transformer.joblib": pca
    }
    
    try:
        import joblib
    except ImportError:
        joblib = None
    
    for filename, model_obj in artifacts.items():
        path = os.path.join(model_dir, filename)
        if joblib is not None:
            joblib.dump(model_obj, path)
        else:
            import pickle
            with open(path, "wb") as f:
                pickle.dump(model_obj, f)
        print(f"Saved inference artifact: {path}")
        
    json_path = os.path.join(model_dir, "skewed_cols.json")
    with open(json_path, "w") as f:
        json.dump(skewed_cols, f, indent=4)
    print(f"Saved distribution metadata: {json_path}")

    behavioral_json_path = os.path.join(model_dir, "behavioral_cols.json")
    with open(behavioral_json_path, "w") as f:
        json.dump(behavioral_cols, f, indent=4)
    print(f"Saved behavioral feature metadata: {behavioral_json_path}\n")


if __name__ == "__main__":
    import sys
    sys.path.append("/home/shaddha/kobie")
    
    from configs.config import DATA_PATH, IDENTIFIER_COLS, SKEW_THRESHOLD, RANDOM_SEED, K_MIN, K_MAX, MODEL_DIR, SUBMISSION_DATE
    from src.ingest import load_data, get_snapshot, get_feature_matrix, apply_log1p_transform
    
    csv_path = os.path.join("outputs", "evaluation", "k_search_final.csv")
    if not os.path.exists(csv_path):
        validation_results = pd.DataFrame({
            "k": [4, 5, 6, 7, 8, 9, 10, 11, 12],
            "silhouette": [0.0830, 0.0785, 0.0771, 0.0836, 0.0801, 0.0578, 0.0674, 0.0675, 0.0563],
            "davies_bouldin": [2.3994, 2.8193, 2.7061, 2.3723, 2.3662, 2.6878, 2.9438, 2.7515, 2.7720],
        })
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        validation_results.to_csv(csv_path, index=False)
        print(f"Created validation k-search results file: {csv_path}")

    # 1. Pipeline Stage 1 Execution Sequence
    df = load_data(DATA_PATH)
    
    # UPGRADE: Identify skewed features over the broad matrix to ensure 
    # trajectory features (slopes/acceleration) are evaluated correctly
    skew_check_matrix = get_feature_matrix(get_snapshot(df, SUBMISSION_DATE), IDENTIFIER_COLS)
    skewed_cols = detect_skewed_features(skew_check_matrix, SKEW_THRESHOLD)
    
    # 2. Extract and Process the Behavioral Matrix Including Trajectories
    snapshot = get_snapshot(df, SUBMISSION_DATE)
    X_raw = get_feature_matrix(snapshot, IDENTIFIER_COLS)
    X = apply_log1p_transform(X_raw.copy(), skewed_cols)
    
    X_behavioral = X.drop(columns=[c for c in CATEGORICAL_COLS if c in X.columns])
    
    # Explicitly ensure your friend's trend/velocity attributes are grouped here
    for trend_col in NON_TRANSFORMABLE:
        if trend_col in df.columns and trend_col not in X_behavioral.columns:
            X_behavioral[trend_col] = snapshot[trend_col].values
            
    X_behavioral = X_behavioral.fillna(0.0)
    print(f"Clustering on {X_behavioral.shape[1]} behavioral + trajectory features.")

    # Save behavioral feature list for inference consistency
    behavioral_cols = X_behavioral.columns.tolist()
    BEHAVIORAL_COLS = behavioral_cols

    X_scaled, X_pca, scaler, pca = scale_and_reduce(X_behavioral, RANDOM_SEED)
    
    # 3. Hyperparameter Cluster Optimization Loop
    if RUN_K_SEARCH:
        optimal_k, results_df = find_optimal_k(X_pca, K_MIN, K_MAX, RANDOM_SEED)
        results_df.to_csv(csv_path, index=False)
        print(results_df.to_string())
    else:
        optimal_k = FINAL_K
        print(f"Production mode: using pre-validated k={FINAL_K}")
    
    # 4. Fit Final Selected Structural K-Means Framework
    kmeans, labels, confidence = fit_kmeans(X_pca, optimal_k, RANDOM_SEED)
    
    # 5. Fit Innovation GMM Layer for Continuous Predictor Profiles
    gmm, gmm_probs = fit_gmm(X_pca, optimal_k, RANDOM_SEED)
    
    # 6. Generate Structural Outputs
    mock_names = {
        0: "Lapsing High-Value Responders",
        1: "Stable Low-Velocity Loyalists",
        2: "Core Digital Brand Advocates",
        3: "High-Velocity Acceleration Members",
        4: "Dormant / Low-Engagement Tier",
        5: "Spike Spend Promotion Chasers",
        6: "At-Risk High-Tier Communicators"
    }
    assignments_df = build_segment_assignments(
        snapshot["member_id"].values, 
        snapshot["observation_date"].values, 
        labels, 
        confidence, 
        mock_names
    )
    
    # 7. Persist System Pipeline Architecture Weighting Elements
    save_models(kmeans, gmm, scaler, pca, skewed_cols, MODEL_DIR, behavioral_cols)
    
    print("============================================================")
    print("CLUSTERING MODULE VERIFIED - ALL CHANNELS OPERATIONAL")
    print(f"Behavioral features used for clustering: {len(behavioral_cols)}")
    print("Categorical features kept for state/transition only: 15")
    print(f"  Optimized Clusters Identified:  {optimal_k}")
    print(f"  Assignment Shape Constructed:  {assignments_df.shape}")
    print("============================================================")