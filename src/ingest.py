import pandas as pd
import numpy as np
import json
import os
import sys
sys.path.append("/home/shaddha/kobie")
from configs.config import (DATA_PATH, IDENTIFIER_COLS, SKEW_THRESHOLD,
                             RANDOM_SEED, MODEL_DIR)


def load_data(data_path: str = DATA_PATH) -> pd.DataFrame:
    """
    Loads the full parquet file.
    - Converts observation_date to datetime
    - Sorts by member_id then observation_date
    - Prints shape, date range, unique members
    - Returns full dataframe
    """
    df = pd.read_parquet(data_path)

    # rename obs_date to observation_date immediately on load
    if 'obs_date' in df.columns:
        df = df.rename(columns={'obs_date': 'observation_date'})
    
    df['observation_date'] = pd.to_datetime(df['observation_date'])
    df = df.sort_values(['member_id', 'observation_date']).reset_index(drop=True)
    
    print(f"Loaded data shape: {df.shape}")
    print(f"Observation date range: {df['observation_date'].min()} "
          f"to {df['observation_date'].max()}")
    print(f"Unique members: {df['member_id'].nunique():,}")
    print(f"Unique dates: {sorted(df['observation_date'].dt.strftime('%Y-%m-%d').unique())}")
    
    return df


def get_snapshot(df: pd.DataFrame, observation_date: str) -> pd.DataFrame:
    """
    Filters to ONLY rows matching observation_date exactly.
    - Converts observation_date string to datetime for comparison
    - Raises ValueError if no rows found
    - Prints count of members found
    - Returns filtered dataframe
    """
    obs_date = pd.to_datetime(observation_date)
    snapshot = df[df["observation_date"] == obs_date].copy()

    if snapshot.empty:
        raise ValueError(f"No rows found for observation_date={observation_date}")

    print(f"Snapshot rows for {observation_date}: {len(snapshot)}")
    print(f"Snapshot unique members: {snapshot['member_id'].nunique()}")
    return snapshot


def get_feature_matrix(df: pd.DataFrame, 
                        identifier_cols: list = IDENTIFIER_COLS) -> pd.DataFrame:
    """
    Drops identifier columns, returns only feature columns as X.
    - Prints feature count
    - Returns dataframe of only numeric feature columns
    """
    feature_df = df.drop(columns=identifier_cols, errors="ignore")
    numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    X = feature_df[numeric_cols].copy()

    print(f"Feature matrix columns: {X.shape[1]}")
    return X


def get_historical_data(df: pd.DataFrame, 
                         observation_date: str) -> pd.DataFrame:
    """
    Returns all rows STRICTLY BEFORE observation_date.
    Used only for transition model training.
    Enforces no data leakage - future data never enters training.
    - Prints row count and unique months returned
    - Returns filtered dataframe
    """
    obs_date = pd.to_datetime(observation_date)
    hist = df[df["observation_date"] < obs_date].copy()

    if hist.empty:
        raise ValueError(f"No historical rows found before {observation_date}")

    print(f"Historical rows before {observation_date}: {len(hist)}")
    print(f"Historical unique months: {sorted(hist['observation_date'].dt.to_period('M').astype(str).unique())}")
    return hist


def detect_skewed_features(X: pd.DataFrame, 
                            threshold: float = SKEW_THRESHOLD) -> list:
    """
    Detects right-skewed numeric features.
    - Computes .skew() for all numeric columns
    - Returns list of column names where skew > threshold
    - Prints each detected column with its skewness value
    - This list MUST be saved to disk and reused identically at inference
    """
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        return []

    skew_vals = X[numeric_cols].skew()
    skewed_cols = [
        col for col in numeric_cols
        if pd.notna(skew_vals[col]) and skew_vals[col] > threshold
    ]

    for col in skewed_cols:
        print(f"Right-skewed feature: {col} -> {skew_vals[col]:.3f}")

    return skewed_cols


def apply_log1p_transform(X: pd.DataFrame, 
                           skewed_cols: list) -> pd.DataFrame:
    """
    Applies np.log1p ONLY to columns in skewed_cols list.
    - Does not modify any other columns
    - Returns transformed dataframe
    - Prints confirmation of transformation
    """
    transformed = X.copy()
    if not skewed_cols:
        print("No right-skewed columns to transform")
        return transformed

    for col in skewed_cols:
        if col not in transformed.columns:
            continue

        if transformed[col].min() < 0:
            print(f"WARNING: Skipping log1p for {col} - contains negative values")
            continue

        values = transformed[col].astype(float)
        safe_values = np.where(np.isfinite(values), values, 0.0)
        safe_values = np.clip(safe_values, 0.0, None)
        transformed[col] = np.log1p(safe_values)

    if not np.isfinite(transformed[skewed_cols]).all().all():
        raise ValueError("Log1p transform introduced non-finite values")

    print(f"Applied safe log1p transform to {len(skewed_cols)} columns")
    return transformed


def save_skewed_cols(skewed_cols: list, 
                     model_dir: str = MODEL_DIR) -> None:
    """
    Saves skewed_cols list as JSON to model_dir/skewed_cols.json
    Critical: must be identical at training and inference time.
    Prints save path.
    """
    os.makedirs(model_dir, exist_ok=True)
    save_path = os.path.join(model_dir, "skewed_cols.json")
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(skewed_cols, f, indent=2)
    print(f"Saved skewed columns to: {save_path}")


def load_skewed_cols(model_dir: str = MODEL_DIR) -> list:
    """
    Loads skewed_cols from model_dir/skewed_cols.json
    Raises FileNotFoundError with helpful message if not found.
    """
    load_path = os.path.join(model_dir, "skewed_cols.json")
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"skewed_cols.json not found at {load_path}")

    with open(load_path, "r", encoding="utf-8") as f:
        skewed_cols = json.load(f)
    print(f"Loaded skewed columns from: {load_path}")
    return skewed_cols


if __name__ == "__main__":
    print("=" * 60)
    print("INGEST MODULE VERIFICATION")
    print("=" * 60)
    
    df = load_data()
    
    print()
    snapshot_date = "2025-11-01"
    snapshot = get_snapshot(df, snapshot_date)
    
    print()
    X_raw = get_feature_matrix(snapshot)
    
    print()
    skewed_cols = detect_skewed_features(X_raw)
    
    print()
    X_transformed = apply_log1p_transform(X_raw.copy(), skewed_cols)
    
    print()
    save_skewed_cols(skewed_cols)
    loaded_back = load_skewed_cols()
    assert loaded_back == skewed_cols, "ERROR: skewed_cols save/load mismatch!"
    print(f"skewed_cols save/load verified: {len(loaded_back)} features")
    
    print()
    hist = get_historical_data(df, snapshot_date)
    
    print()
    print("=" * 60)
    print(f"INGEST VERIFIED")
    print(f"  Full dataset rows:      {len(df):,}")
    print(f"  Snapshot members:       {len(snapshot):,}")
    print(f"  Feature columns:        {X_raw.shape[1]}")
    print(f"  Skewed features:        {len(skewed_cols)}")
    print(f"  Historical rows:        {len(hist):,}")
    print("=" * 60)
