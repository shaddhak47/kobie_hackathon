from pathlib import Path

import pandas as pd


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    parquet_path = script_dir / "feature_matrix_with_states (1).parquet"

    df = pd.read_parquet(parquet_path)

    print("DataFrame shape (rows, columns):", df.shape)
    print("Columns:")
    print(df.columns.tolist())
    print("loyalty_state value counts:")
    print(df["loyalty_state"].value_counts())


if __name__ == "__main__":
    main()
