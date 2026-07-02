#!/usr/bin/env bash
set -e

mkdir -p /home/shaddha/kobie/src
printf 'Created: %s\n' /home/shaddha/kobie/src

mkdir -p /home/shaddha/kobie/models
printf 'Created: %s\n' /home/shaddha/kobie/models

mkdir -p /home/shaddha/kobie/outputs
printf 'Created: %s\n' /home/shaddha/kobie/outputs

mkdir -p /home/shaddha/kobie/outputs/evaluation
printf 'Created: %s\n' /home/shaddha/kobie/outputs/evaluation

mkdir -p /home/shaddha/kobie/configs
printf 'Created: %s\n' /home/shaddha/kobie/configs

mkdir -p /home/shaddha/kobie/notebooks
printf 'Created: %s\n' /home/shaddha/kobie/notebooks

cp "/mnt/c/Users/Lenovo/Desktop/eda_checks.py" /home/shaddha/kobie/notebooks/eda_checks.py
printf 'Created: %s\n' /home/shaddha/kobie/notebooks/eda_checks.py

cp "/mnt/c/Users/Lenovo/Desktop/inspect_data.py" /home/shaddha/kobie/notebooks/inspect_data.py
printf 'Created: %s\n' /home/shaddha/kobie/notebooks/inspect_data.py

create_file_with_header() {
  local file_path="$1"
  printf '# %s - Kobie Hackathon Pipeline\n' "$(basename "$file_path")" > "$file_path"
  printf 'Created: %s\n' "$file_path"
}

create_file_with_header /home/shaddha/kobie/pipeline.py
create_file_with_header /home/shaddha/kobie/src/__init__.py
create_file_with_header /home/shaddha/kobie/src/ingest.py
create_file_with_header /home/shaddha/kobie/src/clustering.py
create_file_with_header /home/shaddha/kobie/src/transition.py
create_file_with_header /home/shaddha/kobie/src/states.py
create_file_with_header /home/shaddha/kobie/src/outputs.py
create_file_with_header /home/shaddha/kobie/src/evaluate.py
create_file_with_header /home/shaddha/kobie/configs/__init__.py
create_file_with_header /home/shaddha/kobie/configs/config.py

cat > /home/shaddha/kobie/requirements.txt <<'EOF'
pandas
numpy
scikit-learn
xgboost
pyarrow
fastparquet
joblib
matplotlib
seaborn
imbalanced-learn
EOF
printf 'Created: %s\n' /home/shaddha/kobie/requirements.txt

find /home/shaddha/kobie -type f | sort
printf 'SETUP COMPLETE\n'
