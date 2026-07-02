import os

# ── Paths ─────────────────────────────────────────────────────────
DATA_PATH  = "/mnt/c/Users/Lenovo/Desktop/feature_matrix_with_states (1).parquet"
BASE_DIR   = "/home/shaddha/kobie"
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR  = os.path.join(BASE_DIR, "models")

# ── Reproducibility ───────────────────────────────────────────────
RANDOM_SEED = 42

# ── Column identifiers ────────────────────────────────────────────
# NOTE: raw parquet uses 'obs_date' — we rename to 'observation_date' on load
RAW_DATE_COL         = "obs_date"
OBSERVATION_DATE_COL = "observation_date"
MEMBER_ID_COL        = "member_id"
TARGET_COL           = "loyalty_state"
IDENTIFIER_COLS      = ["member_id", "observation_date", "loyalty_state"]

# ── Feature engineering ───────────────────────────────────────────
SKEW_THRESHOLD = 1.0

# ── Clustering ────────────────────────────────────────────────────
K_MIN             = 4
K_MAX             = 12
PCA_VARIANCE      = 0.85
SILHOUETTE_SAMPLE = 50000

# ── Confirmed dates from EDA ──────────────────────────────────────
# Dataset: 2025-01-01 to 2025-11-01 (11 monthly snapshots)
# Submission outputs generated at: 2025-11-01
# Transition prediction target: December 2025
# Adya scores us by re-running pipeline at: 2026-01-31
SUBMISSION_DATE = "2025-11-01"
PREDICTION_DATE = "2025-12-01"

# ── Confirmed member counts ───────────────────────────────────────
TOTAL_ROWS       = 4_698_792   # total rows across all 11 months
UNIQUE_MEMBERS   = 490_344     # unique members at 2025-11-01 snapshot

# ── 10 Loyalty-Native States (exact strings, do not modify) ───────
LOYALTY_STATES = [
    "Plateau Cruiser",
    "Silent Accumulator",
    "New & Uncertain",
    "Lapse Risk",
    "Redemption Hunter",
    "Momentum Builder",
    "Brand Advocate",
    "Value Maximizer",
    "Program Skeptic",
    "Win-Back Target"
]

# ── Class counts from EDA (used for sample weights in XGBoost) ────
# Total = 4,698,792 rows across all 11 months
STATE_COUNTS = {
    "Plateau Cruiser":    1_847_257,
    "Silent Accumulator": 1_003_610,
    "New & Uncertain":      487_287,
    "Lapse Risk":           412_872,
    "Redemption Hunter":    249_245,
    "Momentum Builder":     184_738,
    "Brand Advocate":       176_007,
    "Value Maximizer":      164_240,
    "Program Skeptic":      131_844,
    "Win-Back Target":       41_692
}

# ── Segment ID helper ─────────────────────────────────────────────
def segment_id(k: int) -> str:
    return f"S{k:02d}"

# ── Output filenames ──────────────────────────────────────────────
SEGMENT_ASSIGNMENTS_FILE    = os.path.join(OUTPUT_DIR, "segment_assignments.csv")
STATE_ASSIGNMENTS_FILE      = os.path.join(OUTPUT_DIR, "state_assignments.csv")
TRANSITION_PREDICTIONS_FILE = os.path.join(OUTPUT_DIR, "transition_predictions.csv")
SEGMENT_PROFILES_FILE       = os.path.join(OUTPUT_DIR, "segment_profiles.json")
FEATURE_DESCRIPTIONS_FILE   = os.path.join(OUTPUT_DIR, "feature_descriptions.json")

# ── Sanity check ──────────────────────────────────────────────────
if __name__ == "__main__":
    print("Config loaded successfully.")
    print(f"Data path:        {DATA_PATH}")
    print(f"Raw date col:     {RAW_DATE_COL} → renamed to → {OBSERVATION_DATE_COL}")
    print(f"Submission date:  {SUBMISSION_DATE}")
    print(f"Prediction date:  {PREDICTION_DATE}")
    print(f"K search range:   {K_MIN} to {K_MAX}")
    print(f"Loyalty states:   {len(LOYALTY_STATES)}")
    print(f"Total rows:       {TOTAL_ROWS:,}")
    print(f"Unique members:   {UNIQUE_MEMBERS:,}")
    print(f"State counts sum: {sum(STATE_COUNTS.values()):,}")
