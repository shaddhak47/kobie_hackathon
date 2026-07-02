import pandas as pd
import numpy as np

# Load the data
df = pd.read_parquet("feature_matrix_with_states (1).parquet")

print("=== CHECKING FOR MISSING VALUES (NaNs) ===")
missing_vals = df.isnull().sum()
print(missing_vals[missing_vals > 0] if missing_vals.sum() > 0 else "No missing values found! Perfectly clean.")

print("\n=== SKEWNESS DETECTION (Outlier Check) ===")
# Let's check how stretched out your transactional numbers are
skewed_cols = ['spend_l30', 'app_opens_l30', 'days_since_last_txn', 'engagement_momentum']
for col in skewed_cols:
    skew = df[col].skew()
    print(f"Column '{col}' Skewness: {skew:.2f}")
    print(f"   -> Min: {df[col].min()} | Median: {df[col].median()} | Max: {df[col].max()}")