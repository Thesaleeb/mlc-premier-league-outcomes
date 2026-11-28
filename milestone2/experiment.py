"""Inputs, chronological folds, and unchanged pipeline specifications.

Importing this module reads or writes no data and fits no estimators.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 202301228
LABELS = ['H', 'D', 'A']
KEYS = ['Season', 'Date', 'HomeTeam', 'AwayTeam']
SEASONS = ['2021/22', '2022/23', '2023/24', '2024/25']
SEASON_COUNTS = {'2021/22': 280, '2022/23': 302, '2023/24': 280, '2024/25': 287,
                 '2025/26': 276}
HISTORY = ['home_last5_points', 'away_last5_points', 'home_last5_wins',
           'away_last5_wins', 'home_last5_avg_goals_scored',
           'away_last5_avg_goals_scored', 'home_last5_avg_goals_conceded',
           'away_last5_avg_goals_conceded']
NUMERIC = ['match_month', 'match_day_of_week', 'kickoff_hour'] + HISTORY
CATEGORICAL = ['Season', 'HomeTeam', 'AwayTeam', 'Time', 'Div', 'Referee']
EXPORTED = ['Season', 'Date', 'HomeTeam', 'AwayTeam', 'Time', 'Div', 'Referee'] + NUMERIC
METRICS = ['accuracy', 'f1_macro', 'f1_weighted']


def require(condition, message):
    """Stop with an explanation when a data or experiment check fails."""
    if not bool(condition):
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dates(frame):
    parsed = pd.to_datetime(frame['Date'], format='%d/%m/%Y', errors='coerce')
    require(parsed.notna().all(), 'Invalid Date: expected explicit day-first dd/mm/YYYY.')
    return parsed


def match_ids(frame):
    # Full key, canonical JSON and SHA-256 avoid ambiguous separator-based identifiers.
    return frame[KEYS].apply(lambda row: hashlib.sha256(
        json.dumps(row.tolist(), ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    ).hexdigest(), axis=1)


def validate_config(config):
    expected = {
        'student_id': str(SEED), 'random_seed': SEED,
        'sampling': {'method': 'train_test_split', 'train_size': 0.75, 'stratify': 'FTR'},
        'selected_features': EXPORTED, 'model_features': NUMERIC + CATEGORICAL,
        'metadata_columns': ['Date'], 'target': 'FTR', 'target_labels': LABELS,
        'numeric_features': NUMERIC, 'categorical_features': CATEGORICAL,
        'historical_features': HISTORY,
        'imputation_strategy': {'numeric': 'median', 'categorical': 'most_frequent',
                                'keep_empty_features': True},
        'pipeline_status': 'unfitted', 'csv_values': 'unscaled and unencoded',
        'historical_policy': {
            'source': 'full original five-season EPL history', 'window': 5,
            'eligibility': 'historical match Date strictly less than current match Date',
            'same_day': 'excluded', 'season_reset': False,
            'partial_history': 'use available 1-4 prior matches',
            'no_history': 'zero for all four form statistics',
            'prediction_protocol': 'rolling pre-match; prior observed evaluation outcomes may update later form',
        },
    }
    for name, value in expected.items():
        require(config.get(name) == value, f'Configuration mismatch: {name}. No data repair attempted.')
    require(config.get('scaling', {}).get('method') == 'StandardScaler' and
            config['scaling'].get('applied_to') == NUMERIC and
            config['scaling'].get('status') == 'planned_unfitted',
            'Configuration mismatch: scaling.')
    encoding = config.get('encoding', {})
    require(encoding.get('categorical_method') == 'OneHotEncoder' and
            encoding.get('handle_unknown') == 'ignore' and
            encoding.get('applied_to') == CATEGORICAL, 'Configuration mismatch: encoding.')
    split = config.get('recommended_split', {})
    require(split.get('development_seasons') == SEASONS and
            split.get('test_season') == '2025/26' and
            split.get('validation') == 'expanding chronological folds with whole-date groups',
            'Configuration mismatch: recommended_split.')
    require(config.get('paths') == {
        'raw_sample': 'data/processed/premier_league_personalised.csv',
        'enriched_sample': 'data/processed/premier_league_personalised_features.csv',
        'cleaned': 'data/processed/premier_league_cleaned.csv'}, 'Configuration mismatch: paths.')


def validate_frames(raw, cleaned, config):
    """Integrity checks may inspect holdout labels for agreement, never performance."""
    validate_config(config)
    require(len(raw) == 1425, f'Expected 1,425 personalised rows, found {len(raw)}.')
    require(cleaned.shape == (1425, 19), f'Expected cleaned shape (1425, 19), found {cleaned.shape}.')
    require(cleaned.columns.tolist() == config['selected_features'] + ['FTR'],
            'Cleaned columns/order mismatch with configuration.')
    require(cleaned.columns.is_unique and raw.columns.is_unique, 'Duplicate column names.')
    require(set(KEYS + ['FTR']).issubset(raw), 'Raw personalised match keys/target missing.')
    require(not cleaned.isna().any().any(), 'Missing values in verified cleaned export.')
    for name in cleaned.select_dtypes(include=['object', 'string']).columns:
        require(cleaned[name].str.strip().ne('').all(), f'Empty strings in {name}.')
        require(cleaned[name].eq(cleaned[name].str.strip()).all(), f'Untrimmed strings in {name}.')
    for name, frame in [('cleaned', cleaned), ('personalised', raw)]:
        require(not frame[KEYS + ['FTR']].isna().any().any(), f'Missing core fields in {name}.')
        require(not frame.duplicated(KEYS).any(), f'Duplicate match keys in {name}.')
        require(not frame.duplicated().any(), f'Duplicate records in {name}.')
        require(frame['FTR'].isin(LABELS).all(), f'Invalid FTR labels in {name}.')
        require(frame['HomeTeam'].ne(frame['AwayTeam']).all(), f'Self-fixture in {name}.')
        parsed = dates(frame)
        for season, group in frame.groupby('Season'):
            require(season in SEASON_COUNTS, f'Unexpected season: {season}.')
            year = int(season[:4])
            require(parsed.loc[group.index].between(f'{year}-08-01', f'{year+1}-07-31').all(),
                    f'Dates do not agree with season {season}.')
        require(frame['Season'].value_counts().to_dict() == SEASON_COUNTS,
                f'Unexpected season membership/counts in {name}.')
    require(raw[KEYS + ['FTR']].reset_index(drop=True).equals(
        cleaned[KEYS + ['FTR']].reset_index(drop=True)), 'Raw/cleaned match membership, order or target mismatch.')
    require(all(pd.api.types.is_numeric_dtype(cleaned[c]) for c in NUMERIC),
            'All numeric predictors, including eight historical features, must be numerical.')
    require(np.isfinite(cleaned[NUMERIC].to_numpy()).all(), 'Non-finite numeric/historical values.')
    require(cleaned[HISTORY].ge(0).all().all(), 'Negative historical form values.')
    for side in ['home', 'away']:
        points = cleaned[f'{side}_last5_points']
        wins = cleaned[f'{side}_last5_wins']
        require(points.between(0, 15).all() and wins.between(0, 5).all(), 'Invalid last-five bounds.')
        require(points.mod(1).eq(0).all() and wins.mod(1).eq(0).all(), 'Fractional form sums.')
        draws = points - 3 * wins
        require(draws.ge(0).all() and (wins + draws).le(5).all(), 'Inconsistent form points/wins.')
    parsed = dates(cleaned)
    require(np.array_equal(parsed.dt.month, cleaned['match_month']) and
            np.array_equal(parsed.dt.dayofweek, cleaned['match_day_of_week']),
            'Calendar features disagree with Date.')
    require(cleaned['Time'].str.fullmatch(r'(?:[01]\d|2[0-3]):[0-5]\d').all(), 'Invalid Time.')
    require(np.array_equal(cleaned['Time'].str[:2].astype(int), cleaned['kickoff_hour']),
            'kickoff_hour disagrees with Time.')
    require(cleaned['Div'].eq('E0').all(), 'Unexpected division.')
    return {'personalised_rows': len(raw), 'cleaned_shape': list(cleaned.shape),
            'model_inputs': len(config['model_features']), 'historical_features': len(HISTORY),
            'missing_cleaned_values': 0, 'duplicate_match_keys': 0, 'random_seed': SEED,
            'season_counts': SEASON_COUNTS, 'holdout_label_use': 'integrity checks only'}


@dataclass
class Inputs:
    development: pd.DataFrame
    config: dict
    validation: dict
    test_lock: dict


def load_inputs(root):
    root = Path(root)
    check_evidence(root)
    processed = root / 'data/processed'
    recorded = json.loads((processed / 'artifact_manifest.json').read_text(encoding='utf-8'))
    for name, expected in recorded.items():
        require((root / name).is_file() and digest(root / name) == expected,
                f'Verified Milestone 1 artifact hash mismatch: {name}.')
    config = json.loads((processed / 'preprocessing_config.json').read_text(encoding='utf-8'))
    raw = pd.read_csv(processed / 'premier_league_personalised.csv', low_memory=False)
    cleaned = pd.read_csv(processed / 'premier_league_cleaned.csv')
    report = validate_frames(raw, cleaned, config)
    sample = json.loads((processed / 'sample_manifest.json').read_text(encoding='utf-8'))
    require(sample.get('random_seed') == SEED and sample.get('student_id') == str(SEED) and
            sample.get('rows') == 1425 and sample.get('train_size') == 0.75 and
            sample.get('stratify') == 'FTR' and
            sample.get('method') == 'sklearn.model_selection.train_test_split',
            'Personalisation manifest metadata mismatch.')
    require(sample.get('sample_sha256') == digest(processed / 'premier_league_personalised.csv'),
            'Personalisation sample hash mismatch.')
    source_path = root / 'data/original/premier_league_combined.csv'
    require(sample.get('source_sha256') == digest(source_path), 'Personalisation source hash mismatch.')
    # Verify stored original row indices without drawing/replacing a sample or using test labels for selection.
    source = pd.read_csv(source_path, low_memory=False)
    indices = sample.get('source_indices_in_sample_order', [])
    require(len(indices) == 1425 and len(set(indices)) == 1425 and
            all(isinstance(i, int) and 0 <= i < len(source) for i in indices),
            'Invalid recorded sample indices.')
    require(source.iloc[indices][KEYS + ['FTR']].reset_index(drop=True).equals(raw[KEYS + ['FTR']]),
            'Sample does not agree with recorded original row indices.')
    enriched = pd.read_csv(processed / 'premier_league_personalised_features.csv', low_memory=False)
    require(enriched[KEYS + HISTORY].equals(cleaned[KEYS + HISTORY]),
            'Historical values disagree with verified enriched export.')
    cleaned = cleaned.assign(_date=dates(cleaned), match_id=match_ids(cleaned),
                             source_row=np.arange(len(cleaned)))
    ordered = cleaned.sort_values(['_date', 'HomeTeam', 'AwayTeam'], kind='stable').reset_index(drop=True)
    development = ordered.loc[ordered['Season'].isin(SEASONS)].reset_index(drop=True)
    reserved = ordered.loc[ordered['Season'].eq('2025/26')]
    require(len(development) == 1149 and len(reserved) == 276, 'Development/test count mismatch.')
    require(development['_date'].max() < reserved['_date'].min(), 'Development overlaps final season.')
    lock = {'season': '2025/26', 'rows': 276, 'status': 'historical test already evaluated; metadata only',
            'match_ids': reserved['match_id'].tolist(),
            'cleaned_source_sha256': digest(processed / 'premier_league_cleaned.csv'),
            'labels_returned_to_experiments': False}
    # The returned object has NO final-test features or targets.
    return Inputs(development, config, report, lock)


def validate_development(development):
    require(len(development) == 1149 and
            development['Season'].value_counts().to_dict() == {s: SEASON_COUNTS[s] for s in SEASONS},
            'Training/evaluation requires exactly the 1,149 development matches; final season forbidden.')
    require(development.index.equals(pd.RangeIndex(len(development))), 'Development index must be positional.')
    require(dates(development).is_monotonic_increasing, 'Development must be sorted by parsed Date.')
    require(development['match_id'].is_unique, 'Development match IDs must be unique.')
    require(set(development['FTR']) == set(LABELS), 'Development must contain H, D, A.')


def build_folds(development):
    validate_development(development)
    parsed = dates(development)
    folds, rows = [], []
    for fold_number, validation_season in enumerate(SEASONS[1:], start=1):
        train_seasons = SEASONS[:fold_number]
        train_rows = np.flatnonzero(development['Season'].isin(train_seasons))
        validation_rows = np.flatnonzero(development['Season'].eq(validation_season))
        require(parsed.iloc[train_rows].max() < parsed.iloc[validation_rows].min(), f'Fold {fold_number}: chronology violated.')
        require(not set(parsed.iloc[train_rows]) & set(parsed.iloc[validation_rows]), f'Fold {fold_number}: date split across partitions.')
        require(not set(train_rows) & set(validation_rows), f'Fold {fold_number}: overlapping rows.')
        for name, index in [('train', train_rows), ('validation', validation_rows)]:
            require(set(development.iloc[index]['FTR']) == set(LABELS), f'Fold {fold_number}: missing {name} class.')
            # Each selected date must include every development fixture on that date.
            for when in parsed.iloc[index].unique():
                require(set(np.flatnonzero(parsed.eq(when))).issubset(set(index)),
                        f'Fold {fold_number}: partial date group in {name}.')
        folds.append((train_rows, validation_rows))
        rows.append({'fold': fold_number, 'train_seasons': ', '.join(train_seasons), 'validation_season': validation_season,
                     'train_rows': len(train_rows), 'validation_rows': len(validation_rows),
                     'train_start': str(parsed.iloc[train_rows].min().date()),
                     'train_end': str(parsed.iloc[train_rows].max().date()),
                     'validation_start': str(parsed.iloc[validation_rows].min().date()),
                     'validation_end': str(parsed.iloc[validation_rows].max().date())})
    require(sum(len(v) for _, v in folds) == 869, 'Expected 869 validation observations (initial 280 train only).')
    return folds, pd.DataFrame(rows)


def assert_exact_folds(development, folds):
    expected, _ = build_folds(development)
    require(len(folds) == 3 and all(np.array_equal(a, c) and np.array_equal(b, d)
            for (a, b), (c, d) in zip(folds, expected)), 'Only the three specified season folds are allowed.')


def make_preprocessor(config, clusters=False):
    validate_config(config)
    transformers = [
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
            ('scaler', StandardScaler()),
        ]), config['numeric_features']),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent', keep_empty_features=True)),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
        ]), config['categorical_features']),
    ]
    if clusters:
        # KMeans ignores y. Distances use only these eight historical predictors.
        transformers.append(('form_clusters', Pipeline([
            ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
            ('scaler', StandardScaler()),
            ('kmeans', KMeans(n_clusters=3, n_init=20, random_state=SEED, algorithm='lloyd')),
        ]), config['historical_features']))
    # Dense encoding is small here (~100 columns) and works with all three classifiers.
    return ColumnTransformer(transformers, remainder='drop', sparse_threshold=0)


def model_pipelines(config):
    """Give each classifier its own training-only preprocessing pipeline."""
    models = {
        'Dummy': DummyClassifier(strategy='most_frequent', random_state=SEED),
        'LogisticRegression': LogisticRegression(solver='lbfgs', max_iter=3000,
                                                tol=1e-6, random_state=SEED),
        'RandomForest': RandomForestClassifier(n_estimators=100, max_depth=8,
                                               min_samples_leaf=2, max_features='sqrt',
                                               n_jobs=1, random_state=SEED),
        'GradientBoosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                                       max_depth=3, min_samples_leaf=5,
                                                       n_iter_no_change=None, random_state=SEED),
    }
    pipelines = {}
    for name, model in models.items():
        pipelines[name] = Pipeline([
            ('preprocess', make_preprocessor(config)),
            ('model', model),
        ])
    return pipelines


def search_spaces():
    return {
        'LogisticRegression': {'model__C': [0.01, 0.1, 1.0, 10.0],
                               'model__class_weight': [None, 'balanced']},
        'RandomForest': {'model__n_estimators': [100, 200], 'model__max_depth': [4, 8],
                         'model__min_samples_leaf': [2, 5], 'model__max_features': ['sqrt', 0.5]},
        'GradientBoosting': {'model__learning_rate': [0.05, 0.1],
                            'model__n_estimators': [60, 100], 'model__max_depth': [1, 3]},
    }


def scores(y_true, y_pred):
    return {'accuracy': float(accuracy_score(y_true, y_pred)),
            'f1_macro': float(f1_score(y_true, y_pred, labels=LABELS, average='macro', zero_division=0)),
            'f1_weighted': float(f1_score(y_true, y_pred, labels=LABELS, average='weighted', zero_division=0))}


def class_scores(y_true, y_pred):
    """Return one row of precision, recall and F1 for each outcome."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0)
    rows = []
    for index, label in enumerate(LABELS):
        rows.append({'label': label, 'precision': float(precision[index]),
                     'recall': float(recall[index]), 'f1': float(f1[index]),
                     'support': int(support[index])})
    return rows


def preprocessing_audit(fitted, train, config):
    prep = fitted.named_steps['preprocess']
    num = prep.named_transformers_['num']
    np.testing.assert_allclose(num['imputer'].statistics_, train[NUMERIC].median(), atol=1e-12)
    np.testing.assert_allclose(num['scaler'].mean_, train[NUMERIC].mean(), atol=1e-12)
    np.testing.assert_allclose(num['scaler'].var_, train[NUMERIC].var(ddof=0), atol=1e-12)
    encoder = prep.named_transformers_['cat']['encoder']
    for column, categories in zip(CATEGORICAL, encoder.categories_):
        require(set(categories) == set(train[column]), f'Encoder vocabulary escaped training fold: {column}.')
    names = prep.get_feature_names_out().tolist()
    require(all('num__' + feature in names for feature in HISTORY), 'Missing transformed form feature.')
    require(not any(name.endswith('__Date') or name.endswith('__FTR') for name in names),
            'Date/target reached model preprocessing.')
    audit = {'training_rows': len(train), 'transformed_columns': len(names),
             'numeric_imputer_medians': num['imputer'].statistics_.tolist(),
             'numeric_scaler_means': num['scaler'].mean_.tolist(),
             'numeric_scaler_variances': num['scaler'].var_.tolist(),
             'categorical_vocabularies': {name: values.tolist() for name, values in
                                        zip(CATEGORICAL, encoder.categories_)},
             'training_only_statistics_verified': True}
    if 'form_clusters' in prep.named_transformers_:
        branch = prep.named_transformers_['form_clusters']
        np.testing.assert_allclose(branch['scaler'].mean_, train[HISTORY].mean(), atol=1e-12)
        audit['cluster_centers_scaled_training_space'] = branch['kmeans'].cluster_centers_.tolist()
        audit['cluster_inertia_training_only'] = float(branch['kmeans'].inertia_)
    return audit


def check_evidence(root):
    """Check copied data/models/results against their original bytes."""
    root = Path(root)
    manifest = json.loads((root / 'evidence/copied_artifacts.json').read_text(encoding='utf-8'))
    changed = []
    for name, expected in manifest.items():
        path = root / name
        if not path.is_file() or digest(path) != expected:
            changed.append(name)
    require(not changed, f'Frozen evidence missing or changed: {changed}')
    return len(manifest)
