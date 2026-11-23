"""Fixed AI decision-tree baseline. Existing M2 models are never called.

First execution performs three CV fits and one final fit. Later executions
verify and load saved predictions. A failed run needs investigation, not a retry.
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import platform

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix

from milestone2.experiment import (
    SEED, LABELS, load_inputs, build_folds, make_preprocessor,
    preprocessing_audit, match_ids, dates, scores, class_scores, digest, require,
)
from milestone2.final_evaluation import probability_scores, load_saved_evaluation

SETTINGS = dict(max_depth=5, min_samples_leaf=10, class_weight='balanced', random_state=SEED)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def prediction_rows(model, frame, features, fold):
    # Predict once. Native class order also preserves sklearn's tie handling.
    native = model.predict_proba(frame[features])
    classes = model.named_steps['model'].classes_
    predicted = classes[native.argmax(axis=1)]
    probabilities = native[:, [list(classes).index(label) for label in LABELS]]
    columns = ['match_id', 'source_row', 'Season', 'Date', 'HomeTeam', 'AwayTeam']
    rows = frame[columns].copy().reset_index(drop=True)
    rows['fold'] = fold
    rows['y_true'] = frame['FTR'].to_numpy()
    rows['y_pred'] = predicted
    for index, label in enumerate(LABELS):
        rows['p_' + label] = probabilities[:, index]
    return rows


def summarize(rows):
    return {**scores(rows.y_true, rows.y_pred),
            **probability_scores(rows.y_true, rows[['p_H', 'p_D', 'p_A']].to_numpy()),
            'classes': class_scores(rows.y_true, rows.y_pred),
            'confusion_matrix': confusion_matrix(rows.y_true, rows.y_pred, labels=LABELS).tolist()}


def run_or_load(root):
    root = Path(root)
    directory = root / 'ai_results'
    protocol_path = root / 'ai_interaction/protocol.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    require(protocol['settings'] == SETTINGS, 'Baseline settings changed.')
    require(protocol['source_sha256'] == digest(Path(__file__)), 'Baseline code changed after freeze.')
    require(protocol['data_sha256'] == digest(root / 'data/processed/premier_league_cleaned.csv'),
            'Personalised data changed after freeze.')
    directory.mkdir(exist_ok=True)
    state_path = directory / 'run_state.json'
    if state_path.exists():
        state = json.loads(state_path.read_text())
        require(state['status'] == 'complete', 'Incomplete baseline run: investigate; no automatic retry.')
        require(state['protocol_sha256'] == digest(protocol_path), 'Protocol changed after run.')
        for name, expected in state['artifacts'].items():
            require(digest(directory / name) == expected, 'Saved baseline evidence changed: ' + name)
        return compare_saved(root)

    inputs = load_inputs(root)
    dev = inputs.development
    folds, fold_table = build_folds(dev)
    features = inputs.config['model_features']
    state = {'status': 'running_cv', 'started_utc': datetime.now(timezone.utc).isoformat(),
             'protocol_sha256': digest(protocol_path), 'planned_cv_fits': 3, 'planned_final_fits': 1,
             'planned_final_prediction_calls': 1, 'completed_fits': 0, 'python': platform.python_version()}
    write_json(state_path, state)
    cv_rows, audits = [], {}
    for fold, (train_index, validation_index) in enumerate(folds, 1):
        train = dev.iloc[train_index]
        validation = dev.iloc[validation_index]
        model = Pipeline([('preprocess', make_preprocessor(inputs.config)),
                          ('model', DecisionTreeClassifier(**SETTINGS))])
        model.fit(train[features], train.FTR)
        state['completed_fits'] += 1
        audits[str(fold)] = preprocessing_audit(model, train, inputs.config)
        cv_rows.append(prediction_rows(model, validation, features, fold))
        write_json(state_path, state)
    pd.concat(cv_rows, ignore_index=True).to_csv(directory / 'cv_predictions.csv', index=False)
    fold_table.to_csv(directory / 'folds.csv', index=False)

    final_model = Pipeline([('preprocess', make_preprocessor(inputs.config)),
                            ('model', DecisionTreeClassifier(**SETTINGS))])
    final_model.fit(dev[features], dev.FTR)
    state['completed_fits'] += 1
    audits['final'] = preprocessing_audit(final_model, dev, inputs.config)
    data = pd.read_csv(root / 'data/processed/premier_league_cleaned.csv')
    data = data.assign(_date=dates(data), match_id=match_ids(data), source_row=np.arange(len(data)))
    test = data.loc[data.Season.eq('2025/26')].sort_values(
        ['_date', 'HomeTeam', 'AwayTeam'], kind='stable').reset_index(drop=True)
    require(test.match_id.tolist() == inputs.test_lock['match_ids'], 'Holdout order changed.')
    state['status'] = 'final_prediction_started'
    write_json(state_path, state)
    prediction_rows(final_model, test, features, 0).to_csv(directory / 'test_predictions.csv', index=False)
    write_json(directory / 'preprocessing_audit.json', audits)
    # Store the exact readable tree used for the final pass, without a pickle.
    from sklearn.tree import export_text
    names = final_model.named_steps['preprocess'].get_feature_names_out().tolist()
    (directory / 'fitted_tree.txt').write_text(export_text(final_model.named_steps['model'],
        feature_names=names, decimals=6), encoding='utf-8')
    artifacts = ['cv_predictions.csv', 'test_predictions.csv', 'folds.csv',
                 'preprocessing_audit.json', 'fitted_tree.txt']
    state.update(status='complete', completed_final_prediction_calls=1,
                 finished_utc=datetime.now(timezone.utc).isoformat(),
                 artifacts={name: digest(directory / name) for name in artifacts})
    write_json(state_path, state)
    return compare_saved(root)


def compare_saved(root):
    root = Path(root)
    directory = root / 'ai_results'
    cv = pd.read_csv(directory / 'cv_predictions.csv')
    test = pd.read_csv(directory / 'test_predictions.csv')
    m2_metrics, m2_predictions, _, _ = load_saved_evaluation(root)
    reference = m2_predictions.loc[m2_predictions.model.eq('LogisticRegression')].reset_index(drop=True)
    require(len(test) == 276 and len(cv) == 869, 'Unexpected prediction counts.')
    for column in ['match_id', 'source_row', 'y_true', 'Season', 'Date', 'HomeTeam', 'AwayTeam']:
        require(test[column].tolist() == reference[column].tolist(), 'Comparison mismatch: ' + column)
    inputs = load_inputs(root)
    folds, _ = build_folds(inputs.development)
    cv_scores = []
    for fold, (_, validation) in enumerate(folds, 1):
        group = cv.loc[cv.fold.eq(fold)]
        expected = inputs.development.iloc[validation]
        require(group.match_id.tolist() == expected.match_id.tolist(), 'CV membership/order mismatch.')
        require(group.y_true.tolist() == expected.FTR.tolist(), 'CV labels changed.')
        cv_scores.append({'fold': fold, **scores(group.y_true, group.y_pred)})
    selected_cv = pd.read_csv(root / 'milestone2/results/development_model_comparison.csv')
    selected_cv = selected_cv.loc[(selected_cv.model == 'LogisticRegression') &
                                 (selected_cv.variant == 'tuned')].iloc[0]
    actual = summarize(test)
    old = m2_metrics.loc[m2_metrics.model.eq('LogisticRegression')].iloc[0]
    comparisons = []
    for name, values, cv_macro in [
        ('Tuned M2 logistic regression', old, float(selected_cv['mean_fold_f1_macro'])),
        ('Fixed AI decision tree', actual, float(np.mean([row['f1_macro'] for row in cv_scores]))),
    ]:
        comparisons.append({'model': name, 'cv_mean_macro_f1': cv_macro,
                            **{key: float(values[key]) for key in
                               ['accuracy', 'f1_macro', 'f1_weighted', 'log_loss', 'brier_multiclass']}})
    correct_m2 = reference.y_pred.eq(reference.y_true)
    correct_ai = test.y_pred.eq(test.y_true)
    paired = {'both_correct': int((correct_m2 & correct_ai).sum()),
              'only_m2_correct': int((correct_m2 & ~correct_ai).sum()),
              'only_ai_correct': int((~correct_m2 & correct_ai).sum()),
              'both_wrong': int((~correct_m2 & ~correct_ai).sum())}
    return {'comparison': comparisons, 'ai_test': actual, 'ai_cv': cv_scores, 'paired': paired}


if __name__ == '__main__':
    print(json.dumps(run_or_load(Path(__file__).resolve().parent), indent=2))
