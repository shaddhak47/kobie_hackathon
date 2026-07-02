import pandas as pd
import numpy as np
import joblib
import json
import os
import sys
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import f1_score, classification_report
from imblearn.over_sampling import SMOTE
from collections import Counter

sys.path.append('/home/shaddha/kobie')
from configs.config import RANDOM_SEED, MODEL_DIR, TARGET_COL, LOYALTY_STATES

NON_TRANSFORMABLE = [
    'comms_receptivity', 'spend_slope',
    'spend_acceleration', 'app_open_trend_slope'
]

USE_SMOTE = False
PRIOR_ALPHA = 1.0
PRIOR_FEATURE_PREFIXES = ('prior_state_', 'prior_state_segment_')
LAG_FEATURE_SUFFIXES = ('_lag1', '_delta')

def env_flag(name, default=False):
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {'1', 'true', 'yes', 'y'}

def env_int(name, default):
    value = os.getenv(name)
    if value is None or value.strip() == '':
        return default
    return int(value)

def compute_dampened_weights(y, dampening=0.6):
    balanced = compute_sample_weight('balanced', y)
    return balanced ** dampening

def apply_smote_safe(X_train, y_train, random_state=42):
    counts = Counter(y_train)
    min_class_size = min(counts.values())
    safe_k = min(3, max(1, min_class_size - 1))
    smote = SMOTE(random_state=random_state, k_neighbors=safe_k)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f'SMOTE: {len(X_train):,} -> {len(X_res):,} rows | k_neighbors={safe_k}')
    return X_res, y_res

def apply_log_transforms(df, skewed_cols):
    transformed = df.copy()
    for col in skewed_cols:
        if col in transformed.columns and col not in NON_TRANSFORMABLE:
            if transformed[col].min() >= 0:
                transformed[col] = np.log1p(transformed[col])
    return transformed

def add_months_in_current_state(df):
    enriched = df.sort_values(['member_id', 'observation_date']).copy()
    state_changed = (
        enriched.groupby('member_id')[TARGET_COL].shift(1) != enriched[TARGET_COL]
    ).astype(int)
    enriched['_state_run_id'] = state_changed.groupby(enriched['member_id']).cumsum()
    enriched['months_in_current_state'] = (
        enriched.groupby(['member_id', '_state_run_id']).cumcount() + 1
    )
    return enriched.drop(columns=['_state_run_id'])

def get_prior_feature_cols():
    cols = []
    for j in range(len(LOYALTY_STATES)):
        cols.append(f'prior_state_{j}')
    for j in range(len(LOYALTY_STATES)):
        cols.append(f'prior_state_segment_{j}')
    return cols

def fit_transition_prior_tables(df, target_col='next_state_encoded'):
    classes = list(range(len(LOYALTY_STATES)))
    global_counts = df[target_col].value_counts().reindex(classes, fill_value=0).astype(float)
    global_probs = ((global_counts + PRIOR_ALPHA) /
                    (global_counts.sum() + PRIOR_ALPHA * len(classes))).tolist()

    state_table = {}
    state_counts = pd.crosstab(df['current_state_encoded'], df[target_col])
    for current_state, row in state_counts.iterrows():
        counts = row.reindex(classes, fill_value=0).astype(float)
        probs = ((counts + PRIOR_ALPHA) /
                 (counts.sum() + PRIOR_ALPHA * len(classes))).tolist()
        state_table[str(int(current_state))] = probs

    segment_table = {}
    if 'current_segment' in df.columns:
        segment_counts = pd.crosstab(
            [df['current_state_encoded'], df['current_segment']], df[target_col]
        )
        for key, row in segment_counts.iterrows():
            current_state, segment = key
            counts = row.reindex(classes, fill_value=0).astype(float)
            probs = ((counts + PRIOR_ALPHA) /
                     (counts.sum() + PRIOR_ALPHA * len(classes))).tolist()
            segment_table[f'{int(current_state)}|{int(segment)}'] = probs

    return {
        'global': global_probs,
        'by_current_state': state_table,
        'by_current_state_segment': segment_table,
    }

def apply_transition_prior_features(df, prior_tables):
    enriched = df.copy()
    global_probs = prior_tables['global']
    state_table = prior_tables.get('by_current_state', {})
    segment_table = prior_tables.get('by_current_state_segment', {})

    state_keys = enriched['current_state_encoded'].astype(int).astype(str)
    if 'current_segment' in enriched.columns:
        segment_keys = (
            enriched['current_state_encoded'].astype(int).astype(str)
            + '|'
            + enriched['current_segment'].fillna(0).astype(int).astype(str)
        )
    else:
        segment_keys = pd.Series('', index=enriched.index)

    for j in range(len(LOYALTY_STATES)):
        enriched[f'prior_state_{j}'] = state_keys.map(
            lambda key: state_table.get(key, global_probs)[j]
        ).astype(np.float32)
        enriched[f'prior_state_segment_{j}'] = segment_keys.map(
            lambda key: segment_table.get(key, global_probs)[j]
        ).astype(np.float32)

    return enriched

def prepare_transition_dataset(df, skewed_cols, behavioral_cols):
    df = add_months_in_current_state(df)
    df = apply_log_transforms(df, skewed_cols)
    dates = sorted(df['observation_date'].unique())
    results = []

    lag_cols = ['spend_l30', 'app_opens_l30', 'engagement_momentum',
                'lapse_score', 'push_dismissals_l30', 'redemptions_l30',
                'days_since_last_txn']

    for i in range(len(dates) - 1):
        t = dates[i]
        t1 = dates[i + 1]

        snap_t = df[df['observation_date'] == t].copy()
        snap_t1 = df[df['observation_date'] == t1][['member_id', TARGET_COL]].copy()
        snap_t1 = snap_t1.rename(columns={TARGET_COL: 'next_state'})

        merged = snap_t.merge(snap_t1, on='member_id', how='inner')
        if merged.empty:
            continue

        if i > 0:
            prev_t = dates[i - 1]
            snap_prev = df[df['observation_date'] == prev_t][['member_id'] + lag_cols].copy()
            snap_prev = snap_prev.rename(columns={c: f'{c}_lag1' for c in lag_cols})
            merged = merged.merge(snap_prev, on='member_id', how='left')
            for col in lag_cols:
                merged[f'{col}_delta'] = merged[col] - merged[f'{col}_lag1']
        else:
            for col in lag_cols:
                merged[f'{col}_lag1'] = np.nan
                merged[f'{col}_delta'] = np.nan

        results.append(merged)
        print(f'Processing T={str(t)[:10]} -> T+1={str(t1)[:10]} | rows={len(merged)}')

    if not results:
        raise ValueError('No transition pairs found')

    prepared = pd.concat(results, ignore_index=True)

    le = LabelEncoder()
    le.fit(LOYALTY_STATES)
    prepared['next_state_encoded'] = le.transform(prepared['next_state'])
    prepared['current_state_encoded'] = le.transform(prepared[TARGET_COL])

    try:
        gmm = joblib.load(os.path.join(MODEL_DIR, 'gmm_model.joblib'))
        scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.joblib'))
        pca = joblib.load(os.path.join(MODEL_DIR, 'pca_transformer.joblib'))
        X_clust = prepared[behavioral_cols].copy()
        X_scaled = scaler.transform(X_clust.fillna(0))
        X_pca = pca.transform(X_scaled)
        gmm_probs = gmm.predict_proba(X_pca)
        for j in range(gmm_probs.shape[1]):
            prepared[f'gmm_prob_{j}'] = gmm_probs[:, j]
        try:
            kmeans = joblib.load(os.path.join(MODEL_DIR, 'kmeans_model.joblib'))
            prepared['current_segment'] = kmeans.predict(X_pca).astype(int)
            print('Current segment labels added from KMeans artifacts')
        except Exception as segment_error:
            prepared['current_segment'] = 0
            print(f'KMeans segment feature skipped: {segment_error}')
        print(f'GMM probabilities added: {gmm_probs.shape[1]} components')
    except Exception as e:
        prepared['current_segment'] = 0
        print(f'GMM features skipped: {e}')

    lag_coverage = prepared[[f'{c}_lag1' for c in lag_cols]].notna().mean().mean()
    print(f'Lag feature alignment coverage: {lag_coverage*100:.2f}%')
    print(f'Prepared transition dataset shape: {prepared.shape}')
    print('months_in_current_state distribution:')
    print(prepared['months_in_current_state'].describe())
    print('Next-state class distribution:')
    print(prepared['next_state'].value_counts())

    return prepared

def remove_prior_feature_cols(feature_cols):
    return [
        col for col in feature_cols
        if not any(col.startswith(prefix) for prefix in PRIOR_FEATURE_PREFIXES)
    ]

def select_feature_cols(feature_cols, mode='full'):
    mode = (mode or 'full').lower()
    base_cols = remove_prior_feature_cols(feature_cols)

    if mode == 'full':
        return base_cols + get_prior_feature_cols()
    if mode == 'no_lags':
        cols = [
            col for col in base_cols
            if not col.endswith(LAG_FEATURE_SUFFIXES)
        ]
        return cols + get_prior_feature_cols()
    if mode == 'priors_only':
        anchor_cols = [
            col for col in [
                'current_state_encoded', 'current_segment',
                'months_in_current_state'
            ]
            if col in base_cols
        ]
        return anchor_cols + get_prior_feature_cols()
    if mode == 'core':
        core_names = {
            'current_state_encoded', 'current_segment',
            'months_in_current_state', 'days_enrolled',
            'spend_l30', 'days_since_last_txn', 'app_opens_l30',
            'redemptions_l30', 'engagement_momentum', 'lapse_score',
            'spend_slope', 'spend_acceleration', 'digital_engagement_ratio',
            'advocacy_score', 'comms_receptivity', 'coupon_rate_l30',
            'points_burn_rate', 'support_contacts_l30', 'push_dismissals_l30',
        }
        cols = [col for col in base_cols if col in core_names or col.startswith('gmm_prob_')]
        return cols + get_prior_feature_cols()

    raise ValueError(f'Unknown feature mode: {mode}')

def predict_by_current_state(df, prior_tables):
    global_probs = prior_tables['global']
    state_table = prior_tables.get('by_current_state', {})
    preds = []
    for state_id in df['current_state_encoded'].astype(int):
        probs = state_table.get(str(state_id), global_probs)
        preds.append(int(np.argmax(probs)))
    return np.array(preds, dtype=int)

def label_names_for_report(y_true, y_pred):
    le = LabelEncoder()
    le.fit(LOYALTY_STATES)
    labels = sorted(set(np.asarray(y_true).astype(int)) | set(np.asarray(y_pred).astype(int)))
    names = [le.inverse_transform([label])[0] for label in labels]
    return labels, names

def print_named_classification_report(y_true, y_pred):
    labels, names = label_names_for_report(y_true, y_pred)
    print(classification_report(
        y_true, y_pred, labels=labels, target_names=names, zero_division=0
    ))

def adjusted_argmax_predictions(probs, y_train, alpha=0.0):
    if alpha <= 0:
        return probs.argmax(axis=1)
    counts = pd.Series(y_train).value_counts().reindex(
        range(probs.shape[1]), fill_value=0
    ).astype(float)
    priors = (counts + PRIOR_ALPHA) / (counts.sum() + PRIOR_ALPHA * probs.shape[1])
    multipliers = np.power(1.0 / priors.values, alpha)
    adjusted = probs * multipliers.reshape(1, -1)
    return adjusted.argmax(axis=1)

def print_baseline_report(train, val, target_col='next_state_encoded',
                          report=False, label=''):
    y_val = val[target_col].astype(int).values
    persistence_preds = val['current_state_encoded'].astype(int).values
    prior_tables = fit_transition_prior_tables(train, target_col)
    markov_preds = predict_by_current_state(val, prior_tables)

    persistence_f1 = f1_score(y_val, persistence_preds, average='macro', zero_division=0)
    markov_f1 = f1_score(y_val, markov_preds, average='macro', zero_division=0)
    print(f'{label}Baseline persistence macro_F1={persistence_f1:.4f}')
    print(f'{label}Baseline Markov prior macro_F1={markov_f1:.4f}')

    if report:
        print(f'{label}Persistence classification report:')
        print_named_classification_report(y_val, persistence_preds)
        print(f'{label}Markov prior classification report:')
        print_named_classification_report(y_val, markov_preds)

    return persistence_f1, markov_f1

def walk_forward_validate(df_prepared, feature_cols, target_col='next_state_encoded',
                          min_train_months=3, use_smote=USE_SMOTE,
                          max_folds=None, feature_mode='full',
                          print_reports=False, prob_adjust_alpha=0.0):
    results = []
    month_dates = sorted(df_prepared['observation_date'].unique())
    model_feature_cols = select_feature_cols(feature_cols, feature_mode)
    print(f'Feature mode: {feature_mode} | model features: {len(model_feature_cols)}')

    for i in range(min_train_months, len(month_dates)):
        val_date = month_dates[i]
        train = df_prepared[df_prepared['observation_date'] < val_date]
        val = df_prepared[df_prepared['observation_date'] == val_date]

        if len(val) < 100:
            continue

        print_baseline_report(
            train, val, target_col,
            report=print_reports and len(results) == 0,
            label=f'Fold {str(val_date)[:10]} | '
        )

        prior_tables = fit_transition_prior_tables(train, target_col)
        train = apply_transition_prior_features(train, prior_tables)
        val = apply_transition_prior_features(val, prior_tables)

        X_train = train[model_feature_cols].fillna(0).astype(np.float32)
        y_train = train[target_col].astype(int)
        X_val = val[model_feature_cols].fillna(0).astype(np.float32)
        y_val = val[target_col].astype(int)

        if use_smote:
            X_fit, y_fit = apply_smote_safe(X_train.values, y_train.values)
        else:
            X_fit, y_fit = X_train.values, y_train.values
        sw = compute_dampened_weights(y_fit, dampening=0.6)

        model = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_SEED, eval_metric='mlogloss', n_jobs=-1
        )
        model.fit(X_fit, y_fit, sample_weight=sw)

        probs = model.predict_proba(X_val)
        preds = adjusted_argmax_predictions(probs, y_fit, prob_adjust_alpha)
        f1 = f1_score(y_val, preds, average='macro', zero_division=0)

        results.append({'val_date': str(val_date)[:10], 'macro_f1': f1, 'n_val': len(val)})
        print(f'Fold {str(val_date)[:10]} | macro_F1={f1:.4f} | n_val={len(val):,}')
        if print_reports and len(results) == 1:
            print('XGBoost classification report:')
            print_named_classification_report(y_val, preds)

        if max_folds is not None and len(results) >= max_folds:
            print(f'Stopping after max_folds={max_folds}')
            break

    return pd.DataFrame(results)

def train_final_model(df_prepared, feature_cols, target_col='next_state_encoded',
                      use_smote=USE_SMOTE, feature_mode='full'):
    prior_tables = fit_transition_prior_tables(df_prepared, target_col)
    df_prepared = apply_transition_prior_features(df_prepared, prior_tables)
    model_feature_cols = select_feature_cols(feature_cols, feature_mode)

    X = df_prepared[model_feature_cols].fillna(0).astype(np.float32)
    y = df_prepared[target_col].astype(int)

    if use_smote:
        X_fit, y_fit = apply_smote_safe(X.values, y.values)
    else:
        X_fit, y_fit = X.values, y.values
    sw = compute_dampened_weights(y_fit, dampening=0.6)

    model = XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8,
        random_state=RANDOM_SEED, eval_metric='mlogloss', n_jobs=-1
    )
    model.fit(X_fit, y_fit, sample_weight=sw)

    le = LabelEncoder()
    le.fit(LOYALTY_STATES)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODEL_DIR, 'transition_xgb.joblib'))
    joblib.dump(le, os.path.join(MODEL_DIR, 'transition_label_encoder.joblib'))
    with open(os.path.join(MODEL_DIR, 'transition_feature_cols.json'), 'w') as f:
        json.dump(model_feature_cols, f, indent=2)
    with open(os.path.join(MODEL_DIR, 'transition_prior_tables.json'), 'w') as f:
        json.dump(prior_tables, f, indent=2)

    print('Saved: transition_xgb.joblib, transition_label_encoder.joblib, transition_feature_cols.json')
    print('Saved: transition_prior_tables.json')
    return model, le

def predict_transitions(snapshot_df, segment_labels, gmm_probs, skewed_cols, behavioral_cols):
    model = joblib.load(os.path.join(MODEL_DIR, 'transition_xgb.joblib'))
    le = joblib.load(os.path.join(MODEL_DIR, 'transition_label_encoder.joblib'))
    with open(os.path.join(MODEL_DIR, 'transition_feature_cols.json')) as f:
        feature_cols = json.load(f)
    prior_path = os.path.join(MODEL_DIR, 'transition_prior_tables.json')
    prior_tables = None
    if os.path.exists(prior_path):
        with open(prior_path) as f:
            prior_tables = json.load(f)

    X = apply_log_transforms(snapshot_df, skewed_cols)

    X['current_state_encoded'] = le.transform(snapshot_df[TARGET_COL])
    X['current_segment'] = segment_labels

    for j in range(gmm_probs.shape[1]):
        X[f'gmm_prob_{j}'] = gmm_probs[:, j]

    if prior_tables is not None:
        X = apply_transition_prior_features(X, prior_tables)

    for col in feature_cols:
        if col not in X.columns:
            X[col] = 0.0

    X_input = X[feature_cols].fillna(0).astype(np.float32)
    probs = model.predict_proba(X_input)
    predicted_idx = probs.argmax(axis=1)
    predicted_state = le.inverse_transform(predicted_idx)
    confidence = probs.max(axis=1)

    result = pd.DataFrame({'member_id': snapshot_df['member_id'].values})
    result['current_segment_id'] = [f'S{s:02d}' for s in segment_labels]
    result['predicted_next_state'] = predicted_state
    result['prediction_confidence'] = confidence.round(4)

    for j, state in enumerate(le.classes_):
        col_name = f'prob_{state.replace(" ", "_")}'
        result[col_name] = probs[:, j].round(4)

    return result

if __name__ == '__main__':
    print('=' * 60)
    print('STAGE 4: TRANSITION PREDICTION MODEL')
    print('=' * 60)

    from src.ingest import load_data

    df = load_data()

    with open(os.path.join(MODEL_DIR, 'skewed_cols.json')) as f:
        skewed_cols = json.load(f)
    with open(os.path.join(MODEL_DIR, 'behavioral_cols.json')) as f:
        behavioral_cols = json.load(f)

    hist = df[df['observation_date'] < '2025-11-01'].copy()
    print(f'Historical rows: {len(hist):,}')

    member_counts = hist.groupby('member_id')['observation_date'].nunique()
    full_members = member_counts[member_counts == 10].index.tolist()
    eligible_members = member_counts[member_counts >= 2].index.tolist()
    np.random.seed(RANDOM_SEED)
    fast_diag = env_flag('FAST_DIAG', False)
    sample_members = env_int('SAMPLE_MEMBERS', 15000 if fast_diag else 50000)
    max_folds = env_int('MAX_FOLDS', 1 if fast_diag else 0)
    max_folds = max_folds if max_folds > 0 else None
    min_train_months = env_int('MIN_TRAIN_MONTHS', 3)
    feature_mode = os.getenv('FEATURE_MODE', 'full')
    sample_mode = os.getenv('SAMPLE_MODE', 'all').strip().lower()
    train_final = env_flag('TRAIN_FINAL', not fast_diag)
    skip_validation = env_flag('SKIP_VALIDATION', False)
    print_reports = env_flag('PRINT_REPORTS', fast_diag)
    prob_adjust_alpha = float(os.getenv('PROB_ADJUST_ALPHA', '0.0'))

    if sample_mode == 'complete':
        member_pool = full_members
    elif sample_mode == 'all':
        member_pool = eligible_members
    else:
        raise ValueError("SAMPLE_MODE must be either 'complete' or 'all'")

    sampled_members = np.random.choice(
        member_pool, size=min(sample_members, len(member_pool)), replace=False
    )
    hist_sample = hist[hist['member_id'].isin(sampled_members)].copy()
    print(f'Member-based sample: {len(sampled_members):,} members | {len(hist_sample):,} rows')
    print(f'SAMPLE_MODE={sample_mode} | complete-history pool={len(full_members):,} | eligible pool={len(eligible_members):,}')
    print(f'FAST_DIAG={fast_diag} | MIN_TRAIN_MONTHS={min_train_months} | MAX_FOLDS={max_folds} | FEATURE_MODE={feature_mode} | TRAIN_FINAL={train_final}')
    print(f'SKIP_VALIDATION={skip_validation}')
    print(f'PROB_ADJUST_ALPHA={prob_adjust_alpha}')

    prepared = prepare_transition_dataset(hist_sample, skewed_cols, behavioral_cols)

    exclude = ['member_id', 'observation_date', TARGET_COL,
               'next_state', 'next_state_encoded']
    feature_cols = [c for c in prepared.columns if c not in exclude]
    print(f'Transition model feature count: {len(feature_cols)}')

    if skip_validation:
        val_results = pd.DataFrame()
        print('Skipping walk-forward validation because SKIP_VALIDATION=1')
    else:
        val_results = walk_forward_validate(
            prepared, feature_cols, max_folds=max_folds,
            min_train_months=min_train_months, feature_mode=feature_mode,
            print_reports=print_reports, prob_adjust_alpha=prob_adjust_alpha
        )
        print()
        print(val_results.to_string(index=False))
        print(f'Mean macro F1: {val_results["macro_f1"].mean():.4f}')

    if train_final:
        model, le = train_final_model(prepared, feature_cols, feature_mode=feature_mode)
    else:
        print('Skipping final model training because TRAIN_FINAL=0 or FAST_DIAG=1')

    os.makedirs('outputs/evaluation', exist_ok=True)
    if not val_results.empty:
        val_results.to_csv('outputs/evaluation/walk_forward_results.csv', index=False)
        print('Saved: outputs/evaluation/walk_forward_results.csv')
    print('=' * 60)
    print('TRANSITION MODEL COMPLETE')
    print('=' * 60)
