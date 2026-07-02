import argparse
import sys
from pathlib import Path

import pandas as pd

from configs.config import OBSERVATION_DATE_COL, RAW_DATE_COL
from src.outputs import resolve_snapshot_date, write_all_outputs
from src.raw_features import is_raw_data_dir, build_feature_matrix_from_raw


REPO_ROOT = Path(__file__).resolve().parent


def find_input_parquet(data_dir: str | Path) -> Path:
    data_path = Path(data_dir)
    if data_path.is_file():
        if data_path.suffix.lower() != ".parquet":
            raise ValueError(f"Input file must be parquet, got: {data_path}")
        return data_path

    if not data_path.exists():
        raise FileNotFoundError(f"data_dir does not exist: {data_path}")

    parquet_files = sorted(data_path.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under data_dir: {data_path}")
    if len(parquet_files) > 1:
        print(f"Multiple parquet files found; reading parquet dataset directory: {data_path}")
        return data_path
    return parquet_files[0]


def load_feature_matrix(parquet_path: Path) -> pd.DataFrame:
    try:
        df = pd.read_parquet(parquet_path)
    except Exception:
        if not parquet_path.is_dir():
            raise
        parquet_files = sorted(parquet_path.rglob("*.parquet"))
        if not parquet_files:
            raise
        print("Directory read failed; falling back to concatenating parquet files.")
        df = pd.concat((pd.read_parquet(path) for path in parquet_files), ignore_index=True)
    if RAW_DATE_COL in df.columns and OBSERVATION_DATE_COL not in df.columns:
        df = df.rename(columns={RAW_DATE_COL: OBSERVATION_DATE_COL})
    if OBSERVATION_DATE_COL not in df.columns:
        raise ValueError(f"Missing required date column: {OBSERVATION_DATE_COL}")
    df[OBSERVATION_DATE_COL] = pd.to_datetime(df[OBSERVATION_DATE_COL])
    return df.sort_values(["member_id", OBSERVATION_DATE_COL]).reset_index(drop=True)


def load_pipeline_input(data_dir: str | Path, observation_date: str) -> pd.DataFrame:
    data_path = Path(data_dir)
    if is_raw_data_dir(data_path):
        print(f"Raw parquet directory detected: {data_path}")
        print("Building feature snapshots from members/transactions/engagement_events...")
        return build_feature_matrix_from_raw(data_path, observation_date)

    parquet_path = find_input_parquet(data_path)
    print(f"Loading feature matrix: {parquet_path}")
    return load_feature_matrix(parquet_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kobie loyalty segmentation pipeline")
    parser.add_argument("--data_dir", required=True, help="Directory or parquet file containing feature matrix")
    parser.add_argument("--observation_date", required=True, help="Requested scoring date, e.g. 2025-12-31")
    parser.add_argument("--output_dir", required=True, help="Directory where output files are written")
    parser.add_argument(
        "--model_dir",
        default=str(REPO_ROOT / "models"),
        help="Directory containing saved model artifacts",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    df = load_pipeline_input(args.data_dir, args.observation_date)
    print(f"Loaded rows={len(df):,}, members={df['member_id'].nunique():,}")
    print(
        "Available observation_date range: "
        f"{df[OBSERVATION_DATE_COL].min().strftime('%Y-%m-%d')} to "
        f"{df[OBSERVATION_DATE_COL].max().strftime('%Y-%m-%d')}"
    )

    resolved_date = resolve_snapshot_date(df, args.observation_date)
    write_all_outputs(
        df=df,
        resolved_date=resolved_date,
        output_dir=args.output_dir,
        model_dir=args.model_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
