"""Read-only arithmetic, identity, chronology and source checks.

Print JSON to stdout. No training, searches, predictions, exports or log overwrites.
Run from cleaned_project: python -m audit.verify
"""
from collections import Counter, defaultdict, deque
from pathlib import Path
import ast
import base64
import importlib.metadata
import io
import json
import platform

import joblib
import nbformat
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import ParameterGrid

from data_preparation import personalised_sample, historical_features, cleaned_features
from milestone2 import development
from milestone2.experiment import (SEED, LABELS, KEYS, NUMERIC, CATEGORICAL, HISTORY,
    METRICS, dates, match_ids, digest, require, load_inputs, build_folds, check_evidence,
    model_pipelines, make_preprocessor, search_spaces)
from milestone2.final_evaluation import load_saved_evaluation, probability_scores
from .safety import block_model_calls

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'milestone2/results'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def classification(truth, predicted):
    """Independent count arithmetic; no sklearn metric implementation."""
    require(len(truth) == len(predicted) > 0, 'Empty or mismatched predictions.')
    require(set(truth) <= set(LABELS) and set(predicted) <= set(LABELS), 'Invalid labels.')
    pairs = Counter(zip(truth, predicted))
    matrix = np.array([[pairs[a, b] for b in LABELS] for a in LABELS])
    actual = matrix.sum(axis=1)
    guessed = matrix.sum(axis=0)
    diagonal = matrix.diagonal()
    precision = np.divide(diagonal, guessed, out=np.zeros(3), where=guessed != 0)
    recall = np.divide(diagonal, actual, out=np.zeros(3), where=actual != 0)
    f1 = np.divide(2 * diagonal, actual + guessed, out=np.zeros(3), where=actual + guessed != 0)
    metrics = {'accuracy': diagonal.sum() / actual.sum(), 'f1_macro': f1.mean(),
               'f1_weighted': (f1 * actual).sum() / actual.sum()}
    per_class = dict(precision=precision, recall=recall, f1=f1, support=actual)
    return matrix, metrics, per_class


def verify_sample_and_features():
    source = pd.read_csv(ROOT / 'data/original/premier_league_combined.csv', low_memory=False)
    raw = pd.read_csv(ROOT / 'data/processed/premier_league_personalised.csv', low_memory=False)
    enriched = pd.read_csv(ROOT / 'data/processed/premier_league_personalised_features.csv', low_memory=False)
    clean = pd.read_csv(ROOT / 'data/processed/premier_league_cleaned.csv')
    config = read_json(ROOT / 'data/processed/preprocessing_config.json')
    sample = read_json(ROOT / 'data/processed/sample_manifest.json')
    chosen = personalised_sample(source)
    require(chosen.index.tolist() == sample['source_indices_in_sample_order'], 'Personalised index order changed.')
    pd.testing.assert_frame_equal(chosen.reset_index(drop=True), raw, check_dtype=False)
    pd.testing.assert_frame_equal(enriched[raw.columns], raw, check_dtype=False)
    pd.testing.assert_frame_equal(cleaned_features(enriched, config), clean, check_dtype=False)
    require(config['random_seed'] == sample['random_seed'] == SEED == 202301228, 'Wrong seed.')
    require(len(source) == 1900 and len(clean) == 1425 >= 1000, 'Wrong dataset counts.')
    require(config['target'] == 'FTR' and config['target_labels'] == LABELS, 'Target changed.')
    forbidden = {'Date', 'FTR', 'FTHG', 'FTAG', 'HTHG', 'HTAG', 'HTR', 'HS', 'AS', 'HST', 'AST'}
    require(not forbidden.intersection(config['model_features']), 'Forbidden model input.')
    goals = source[['FTHG', 'FTAG']].to_numpy()
    require(np.isfinite(goals).all() and (goals >= 0).all() and (goals % 1 == 0).all(), 'Invalid source goals.')
    result = np.where(goals[:, 0] > goals[:, 1], 'H', np.where(goals[:, 0] < goals[:, 1], 'A', 'D'))
    require(np.array_equal(result, source.FTR), 'Source target contradicts goals.')
    manifest = read_json(ROOT / 'data/original/source_manifest.json')
    for record in manifest['sources'].values():
        require(digest(ROOT / 'data/original' / record['file']) == record['sha256'], 'Source snapshot changed.')
    return {'seed': SEED, 'source_rows': len(source), 'sample_rows': len(raw),
            'membership_values_and_order': 'exact', 'model_inputs': len(config['model_features'])}


def verify_history():
    """Independent date-batched oracle: update history only after a whole date."""
    source = pd.read_csv(ROOT / 'data/original/premier_league_combined.csv', low_memory=False)
    source = source.copy().assign(_date=dates(source))
    state = defaultdict(lambda: deque(maxlen=5))
    expected = {}
    for _, day in source.sort_values('_date', kind='stable').groupby('_date', sort=False):
        for _, match in day.iterrows():
            values = {}
            for side, team in [('home', match.HomeTeam), ('away', match.AwayTeam)]:
                past = list(state[team])
                values[f'{side}_last5_points'] = sum(item[0] for item in past)
                values[f'{side}_last5_wins'] = sum(item[1] for item in past)
                values[f'{side}_last5_avg_goals_scored'] = sum(item[2] for item in past) / len(past) if past else 0
                values[f'{side}_last5_avg_goals_conceded'] = sum(item[3] for item in past) / len(past) if past else 0
            expected[tuple(match[KEYS])] = [values[column] for column in HISTORY]
        for match in day.itertuples(index=False):
            for team, scored, conceded, label in [(match.HomeTeam, match.FTHG, match.FTAG, 'H'),
                                                  (match.AwayTeam, match.FTAG, match.FTHG, 'A')]:
                won = match.FTR == label
                state[team].append((3 if won else int(match.FTR == 'D'), int(won), scored, conceded))
    saved = pd.read_csv(ROOT / 'data/processed/premier_league_history_features.csv')
    close(saved[HISTORY], [expected[tuple(row)] for row in saved[KEYS].itertuples(index=False, name=None)])
    rebuilt = historical_features(source.drop(columns='_date'))
    pd.testing.assert_frame_equal(rebuilt, saved, check_dtype=False, check_exact=False, atol=1e-12, rtol=0)
    clean = pd.read_csv(ROOT / 'data/processed/premier_league_cleaned.csv')
    close(clean[HISTORY], [expected[tuple(row)] for row in clean[KEYS].itertuples(index=False, name=None)])
    return {'source_feature_values': len(saved) * 8, 'personalised_feature_values': len(clean) * 8,
            'policy': 'strict earlier dates, whole-date updates, last five, cross-season, zero/partial history'}


def verify_development():
    inputs = load_inputs(ROOT)
    dev, config = inputs.development, inputs.config
    folds, table = build_folds(dev)
    pd.testing.assert_frame_equal(table, pd.read_csv(RESULTS / 'chronological_folds.csv'))
    memberships = read_json(RESULTS / 'fold_membership.json')
    predictions = pd.read_csv(RESULTS / 'cv_predictions.csv')
    comparison = pd.read_csv(RESULTS / 'development_model_comparison.csv').set_index(['model', 'variant'])
    scores = pd.read_csv(RESULTS / 'cv_fold_scores.csv').set_index(['model', 'variant', 'fold'])
    reports = pd.read_csv(RESULTS / 'cv_classification_report.csv')
    matrices = read_json(RESULTS / 'cv_confusion_matrices.json')
    require(matrices['class_order'] == LABELS and matrices['rows'] == 'true' and
            matrices['columns'] == 'predicted', 'Development matrix class order/direction changed.')
    for membership, (train, valid) in zip(memberships, folds):
        require(membership['training_match_ids'] == dev.iloc[train].match_id.tolist(), 'Training IDs changed.')
        require(membership['validation_match_ids'] == dev.iloc[valid].match_id.tolist(), 'Validation IDs changed.')
    for (name, variant), group in predictions.groupby(['model', 'variant']):
        require(len(group) == 869 and group.match_id.is_unique, 'Incorrect OOF coverage.')
        fold_metrics = []
        for fold, (_, valid) in enumerate(folds, 1):
            part = group.loc[group.fold.eq(fold)]
            require(part.match_id.tolist() == dev.iloc[valid].match_id.tolist(), 'OOF order/identity changed.')
            for column in KEYS + ['source_row']:
                require(part[column].tolist() == dev.iloc[valid][column].tolist(), 'OOF metadata mismatch.')
            require(part.y_true.tolist() == dev.iloc[valid].FTR.tolist(), 'OOF truth changed.')
            matrix, actual, per_class = classification(part.y_true, part.y_pred)
            close(matrix, matrices['candidates'][f'{name}/{variant}'][str(fold)])
            for metric in METRICS:
                close(scores.loc[(name, variant, fold), metric], actual[metric])
            class_rows = reports.loc[reports.model.eq(name) & reports.variant.eq(variant) &
                                     reports.scope.eq('fold') & reports.fold.eq(fold)].set_index('label').loc[LABELS]
            for metric, values in per_class.items():
                close(class_rows[metric], values)
            fold_metrics.append(actual)
        matrix, pooled, per_class = classification(group.y_true, group.y_pred)
        close(matrix, matrices['candidates'][f'{name}/{variant}']['pooled'])
        row = comparison.loc[(name, variant)]
        for metric in METRICS:
            close(row[f'pooled_oof_{metric}'], pooled[metric])
            close(row[f'mean_fold_{metric}'], np.mean([values[metric] for values in fold_metrics]))
            close(row[f'std_fold_{metric}'], np.std([values[metric] for values in fold_metrics], ddof=0))
        class_rows = reports.loc[reports.model.eq(name) & reports.variant.eq(variant) &
                                 reports.scope.eq('pooled')].set_index('label').loc[LABELS]
        for metric, values in per_class.items():
            close(class_rows[metric], values)
    dummy = comparison.loc[('Dummy', 'default'), 'mean_fold_f1_macro']
    close(comparison.delta_mean_macro_f1_vs_dummy, comparison.mean_fold_f1_macro - dummy)
    close(comparison.rank_development_macro_f1,
          comparison.mean_fold_f1_macro.rank(method='min', ascending=False))
    for audit in read_json(RESULTS / 'preprocessing_fit_audit.json'):
        train = dev.iloc[folds[audit['fold'] - 1][0]]
        require(audit['training_rows'] == len(train), 'Preprocessing row count changed.')
        close(audit['numeric_imputer_medians'], train[NUMERIC].median())
        close(audit['numeric_scaler_means'], train[NUMERIC].mean())
        close(audit['numeric_scaler_variances'], train[NUMERIC].var(ddof=0))
        for column in CATEGORICAL:
            require(set(audit['categorical_vocabularies'][column]) == set(train[column]), 'Vocabulary escaped training.')
        if audit['variant'] == 'kmeans_distances':
            centres = np.asarray(audit['cluster_centers_scaled_training_space'])
            scaled = (train[HISTORY].to_numpy() - train[HISTORY].mean().to_numpy()) / train[HISTORY].std(ddof=0).to_numpy()
            squared = ((scaled[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
            np.testing.assert_allclose(squared.min(axis=1).sum(), audit['cluster_inertia_training_only'], atol=1e-8, rtol=0)
    return {'configurations': len(comparison), 'prediction_rows': len(predictions), 'folds': len(folds),
            'per_class_rows': len(reports), 'all_metrics_matrices_fold_membership_and_training_statistics': 'PASS'}


def verify_search_and_selection():
    searches = pd.read_csv(RESULTS / 'hyperparameter_search_results.csv')
    spaces = search_spaces()
    require(spaces == read_json(RESULTS / 'search_spaces.json'), 'Search definitions changed.')
    best = read_json(RESULTS / 'best_hyperparameters.json')
    for name, space in spaces.items():
        rows = searches.loc[searches.model.eq(name)].reset_index(drop=True)
        require([json.loads(value) for value in rows.params_json] == list(ParameterGrid(space)), 'Search grid/order changed.')
        for metric in METRICS:
            values = rows[[f'split{i}_test_{metric}' for i in range(3)]].to_numpy()
            close(rows[f'mean_test_{metric}'], values.mean(axis=1))
            close(rows[f'std_test_{metric}'], values.std(axis=1, ddof=0))
            close(rows[f'rank_test_{metric}'], rows[f'mean_test_{metric}'].rank(method='min', ascending=False))
        winner = int(np.argmax(rows.mean_test_f1_macro))
        require(rows.loc[rows.selected_by_macro_f1].index.tolist() == [winner], 'Wrong search winner.')
        require(json.loads(rows.iloc[winner].params_json) == best[name]['params'], 'Selected settings changed.')
        close(best[name]['mean_cv_f1_macro'], rows.iloc[winner].mean_test_f1_macro)
        close(best[name]['std_cv_f1_macro'], rows.iloc[winner].std_test_f1_macro)
        close(best[name]['fold_f1_macro'], [rows.iloc[winner][f'split{i}_test_f1_macro'] for i in range(3)])
        require(best[name]['candidate_index'] == winner and best[name]['candidates'] == len(rows) and
                best[name]['fits'] == len(rows) * 3, 'Search counts changed.')
    comparison = pd.read_csv(RESULTS / 'development_model_comparison.csv')
    eligible = comparison.loc[comparison.selection_eligible].sort_values(
        ['mean_fold_f1_macro', 'model', 'variant'], ascending=[False, True, True], kind='stable')
    chosen = eligible.iloc[0]
    selected = read_json(RESULTS / 'selected_model.json')
    require((chosen.model, chosen.variant) == (selected['model'], selected['variant']) ==
            ('LogisticRegression', 'tuned'), 'Development winner changed.')
    close(chosen.mean_fold_f1_macro, selected['score'])
    require(selected['parameters'] == best['LogisticRegression']['params'] ==
            {'model__C': 0.01, 'model__class_weight': 'balanced'}, 'Selected parameters changed.')
    return {'candidates': len(searches), 'historical_search_fits': len(searches) * 3,
            'new_search_fits': 0, 'selected_model': chosen.model}


def verify_final():
    metrics, predictions, report, matrices = load_saved_evaluation(ROOT)
    inputs = load_inputs(ROOT)
    dev = inputs.development
    frozen = read_json(RESULTS / 'experiment_freeze.json')
    fits = read_json(RESULTS / 'final_fit_state.json')
    state = read_json(RESULTS / 'final_evaluation_state.json')
    clean = pd.read_csv(ROOT / 'data/processed/premier_league_cleaned.csv')
    clean = clean.assign(source_row=np.arange(len(clean)), _date=dates(clean), match_id=match_ids(clean))
    test = clean.loc[clean.Season.eq('2025/26')].sort_values(['_date', 'HomeTeam', 'AwayTeam'], kind='stable')
    require(dev.match_id.tolist() == frozen['development_match_ids'] and
            test.match_id.tolist() == frozen['test_match_ids'], 'Frozen sample mismatch.')
    require(not set(dev.match_id) & set(test.match_id) and dev._date.max() < test._date.min(), 'Final boundary overlap.')
    require(fits['status'] == state['status'] == 'complete' and fits['training_rows'] == 1149 and
            fits['test_rows_used_for_fit'] == 0, 'Incomplete/wrong final fit.')
    require(fits['freeze_sha256'] == state['freeze_sha256'] == digest(RESULTS / 'experiment_freeze.json'), 'Wrong freeze hash.')
    require(state['selected_model_before_outcomes'] == state['selected_model_after_outcomes'] == 'LogisticRegression'
            and not state['parameters_changed_after_test'], 'Post-test selection changed.')
    times = [frozen['frozen_at_utc'], fits['started_at_utc'], fits['completed_at_utc'],
             state['started_at_utc'], state['completed_at_utc']]
    require(pd.to_datetime(times, utc=True).is_monotonic_increasing, 'Freeze-fit-test chronology changed.')
    require(fits['preprocessing_audit_sha256'] == digest(RESULTS / 'final_preprocessing_audit.json'), 'Fit audit changed.')
    source_map = read_json(ROOT / 'evidence/source_map.json')
    for original, sha in state['inference_source_hashes'].items():
        require(digest(ROOT / source_map[original]) == sha, 'Historical inference source mismatch.')
    for name, group in predictions.groupby('model', sort=False):
        for column in KEYS + ['source_row', 'match_id']:
            require(group[column].tolist() == test[column].tolist(), 'Final prediction identity/metadata mismatch.')
        require(group.y_true.tolist() == test.FTR.tolist(), 'Final target mismatch.')
        matrix, actual, per_class = classification(group.y_true, group.y_pred)
        close(matrix, matrices[name])
        row = metrics.set_index('model').loc[name]
        for metric, value in actual.items():
            close(row[metric], value)
        classes = report.loc[report.model.eq(name)].set_index('label').loc[LABELS]
        for metric, values in per_class.items():
            close(classes[metric], values)
            close([row[f'{metric}_{label}'] for label in LABELS], values)
        probabilities = group[[f'p_{label}' for label in LABELS]].to_numpy()
        indices = [LABELS.index(label) for label in group.y_true]
        loss = np.mean([-np.log(np.clip(p[i], np.finfo(float).eps, 1 - np.finfo(float).eps))
                        for p, i in zip(probabilities, indices)])
        brier = np.mean([sum((p - int(label == actual)) ** 2 for label, p in zip(LABELS, values))
                         for actual, values in zip(group.y_true, probabilities)])
        close(row.log_loss, loss)
        close(row.brier_multiclass, brier)
        selected_probability = probabilities[np.arange(len(group)), [LABELS.index(label) for label in group.y_pred]]
        close(selected_probability, probabilities.max(axis=1))
        model_record = fits['model_files'][name]
        path = ROOT / 'milestone2' / model_record['relative_path']
        require(digest(path) == model_record['sha256'], 'Saved model changed.')
        model = joblib.load(path)
        require(model.named_steps['model'].get_params(deep=False) == frozen['models'][name]['all_classifier_parameters'],
                'Saved model configuration changed.')
        require(model.feature_names_in_.tolist() == inputs.config['model_features'], 'Fitted feature order changed.')
        prep = model.named_steps['preprocess']
        numeric = prep.named_transformers_['num']
        require(int(numeric['scaler'].n_samples_seen_) == 1149, 'Scaler fit count changed.')
        close(numeric['imputer'].statistics_, dev[NUMERIC].median())
        close(numeric['scaler'].mean_, dev[NUMERIC].mean())
        close(numeric['scaler'].var_, dev[NUMERIC].var(ddof=0))
        categorical = prep.named_transformers_['cat']
        for column, learned, mode in zip(CATEGORICAL, categorical['encoder'].categories_, categorical['imputer'].statistics_):
            require(set(learned) == set(dev[column]) and mode == dev[column].mode().iloc[0], 'Categorical fit escaped development.')
        if name == 'Dummy':
            require(group.y_pred.eq(dev.FTR.mode().iloc[0]).all(), 'Wrong majority baseline.')
    exported = read_json(RESULTS / 'notebook_final_tables.json')
    pd.testing.assert_frame_equal(pd.DataFrame(exported['metrics']), metrics, check_exact=False, atol=1e-12, rtol=0)
    pd.testing.assert_frame_equal(pd.DataFrame(exported['per_class']), report, check_exact=False, atol=1e-12, rtol=0)
    metadata = read_json(RESULTS / 'experiment_metadata.json')
    require(metadata['final_model_configurations'] == frozen['models'], 'Metadata configuration changed.')
    require(metadata['random_seed'] == SEED and metadata['dataset_counts']['development'] == 1149
            and metadata['dataset_counts']['holdout'] == 276, 'Metadata counts or seed changed.')
    for original, sha in metadata['source_hashes'].items():
        require(digest(ROOT / source_map[original]) == sha, 'Historical metadata source mismatch.')
    analysis = pd.read_csv(RESULTS / 'final_analysis_comparison.csv').set_index('model')
    cv = pd.read_csv(RESULTS / 'development_model_comparison.csv').set_index(['model', 'variant'])
    final = metrics.set_index('model')
    for name in final.index:
        reference = cv.loc[(name, 'default' if name == 'Dummy' else 'tuned')]
        row = analysis.loc[name]
        close([row.development_mean_macro_f1, row.development_pooled_macro_f1, row.test_macro_f1,
               row.test_minus_mean_cv_macro_f1, row.test_macro_f1_minus_dummy, row.test_accuracy_minus_dummy],
              [reference.mean_fold_f1_macro, reference.pooled_oof_f1_macro, final.loc[name, 'f1_macro'],
               final.loc[name, 'f1_macro'] - reference.mean_fold_f1_macro,
               final.loc[name, 'f1_macro'] - final.loc['Dummy', 'f1_macro'],
               final.loc[name, 'accuracy'] - final.loc['Dummy', 'accuracy']])
    diagnostics = read_json(RESULTS / 'final_input_diagnostics.json')
    for label in LABELS:
        require(diagnostics['development_class_counts'][label] == int(dev.FTR.eq(label).sum())
                and diagnostics['test_class_counts'][label] == int(test.FTR.eq(label).sum()),
                'Saved class diagnostics differ.')
    for column in CATEGORICAL:
        require(diagnostics['unseen_categorical_values'][column]['unseen_rows'] ==
                int((~test[column].isin(dev[column].unique())).sum()), 'Unseen-category diagnostic differs.')
    return {'models': len(metrics), 'saved_prediction_rows': len(predictions), 'test_matches_per_model': 276,
            'classification_probability_metrics_and_fitted_statistics': 'PASS', 'new_predictions': 0}


def verify_synthetic_and_guards():
    values = probability_scores(['H', 'D', 'A'], np.eye(3))
    close(values['brier_multiclass'], 0)
    close(values['log_loss'], -np.log(1 - np.finfo(float).eps))
    uniform = probability_scores(['A', 'H', 'D'], np.full((3, 3), 1 / 3))
    close(uniform['log_loss'], np.log(3))
    close(uniform['brier_multiclass'], 2 / 3)
    asymmetric = probability_scores(['A'], np.array([[0.1, 0.2, 0.7]]))
    close(asymmetric['log_loss'], -np.log(0.7))
    for invalid in [np.array([[1, 1, 0]]), np.array([[-1, 1, 1]]), np.array([[np.nan, 0, 1]])]:
        try:
            probability_scores(['H'], invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid probabilities accepted.')
    for function, arguments in [(development.evaluate_candidate, [None] * 6),
                                (development.tune_models, [None] * 4)]:
        try:
            function(*arguments)
        except RuntimeError as error:
            require('frozen' in str(error).lower(), 'Wrong guard error.')
        else:
            raise AssertionError('Frozen development call was allowed.')
    # Current/future goal edits cannot affect the first date's form.
    tiny = pd.DataFrame([['2021/22', '01/08/2021', 'X', 'Y', 2, 0, 'H'],
                         ['2021/22', '02/08/2021', 'X', 'Z', 1, 1, 'D'],
                         ['2021/22', '02/08/2021', 'Y', 'X', 0, 3, 'A']],
                        columns=KEYS + ['FTHG', 'FTAG', 'FTR'])
    forms = historical_features(tiny)
    require(forms.loc[0, HISTORY].eq(0).all(), 'Cold-start history should be zero.')
    require(forms.loc[1, 'home_last5_points'] == 3 and forms.loc[2, 'away_last5_points'] == 3,
            'Same-day history was included.')
    changed = tiny.copy()
    changed.loc[1:, ['FTHG', 'FTAG', 'FTR']] = [9, 0, 'H']
    pd.testing.assert_frame_equal(forms, historical_features(changed))
    return {'synthetic_probability_checks': 'PASS', 'frozen_training_and_tuning_refused': True,
            'synthetic_history_boundary_checks': 'PASS', 'fitted_estimators': 0}


def verify_source_notebook_and_dependencies():
    def functions(text):
        return {node.name: ast.dump(node, include_attributes=False) for node in ast.parse(text).body
                if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    original = functions((ROOT / 'evidence/source/milestone2/experiment.py.txt').read_text())
    revised = functions((ROOT / 'milestone2/experiment.py').read_text())
    unchanged = ['validate_config', 'validate_frames', 'dates', 'match_ids', 'validate_development',
                 'build_folds', 'assert_exact_folds', 'make_preprocessor', 'model_pipelines',
                 'search_spaces', 'scores', 'class_scores', 'preprocessing_audit']
    for name in unchanged:
        require(original[name] == revised[name], f'Experiment semantics changed: {name}')
    historical_tree = ast.parse((ROOT / 'evidence/source/milestone2/experiment.py.txt').read_text())
    guarded_tree = ast.parse((ROOT / 'milestone2/development.py').read_text())
    for node in guarded_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ['evaluate_candidate', 'tune_models']:
            guard = node.body.pop(0)
            require(ast.unparse(guard) == 'refuse_frozen_experiment()', 'Missing training freeze guard.')
            old = next(item for item in historical_tree.body if getattr(item, 'name', None) == node.name)
            require(ast.dump(node, include_attributes=False) == ast.dump(old, include_attributes=False),
                    f'Historical training/search logic changed beyond the guard: {node.name}')
    final_original = functions((ROOT / 'evidence/source/milestone2/final_evaluation.py.txt').read_text())
    final_revised = functions((ROOT / 'milestone2/final_evaluation.py').read_text())
    for name in ['validate_probabilities', 'probability_scores', 'tables_from_predictions']:
        require(final_original[name] == final_revised[name], f'Final metric semantics changed: {name}')
    for path in ROOT.rglob('*.py'):
        ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    notebook = nbformat.read(ROOT / 'football_project.ipynb', as_version=4)
    nbformat.validate(notebook)
    code = [cell for cell in notebook.cells if cell.cell_type == 'code']
    for cell in code:
        ast.parse(cell.source)
        require(not any(out.output_type == 'error' for out in cell.outputs), 'Notebook error output.')
    require([cell.execution_count for cell in code] == list(range(1, len(code) + 1)),
            'Review notebook has not completed sequential execution.')
    tables = 0
    with pd.option_context('display.max_columns', 25):
        for cell in code:
            if 'artifact_table' in cell.metadata:
                expected_table = pd.read_csv(RESULTS / cell.metadata['artifact_table'])
                html = [output.data['text/html'] for output in cell.outputs
                        if 'text/html' in output.get('data', {}) and
                        'dataframe' in output.data['text/html']]
                require(len(html) == 1 and html[0] == expected_table._repr_html_(),
                        f"Notebook table differs from artifact: {cell.metadata['artifact_table']}")
                tables += 1
    markdown = '\n'.join(cell.source for cell in notebook.cells if cell.cell_type == 'markdown')
    require(all(text in markdown for text in ['202301228', '1,425', '1,149', '276', '869',
            '0.411239', '0.391564', '0.393232', '42.03%', '43.12%', '48.19%', '48.55%',
            '0.3938', '0.2008', '0.3558', '0.3564', '14 of 73']), 'Notebook numerical claim missing.')
    final = pd.read_csv(RESULTS / 'final_test_metrics.csv').set_index('model')
    for name in final.index:
        require(f"{final.loc[name, 'accuracy'] * 100:.2f}%" in markdown and
                f"{final.loc[name, 'f1_macro']:.4f}" in markdown, 'Markdown final metric differs.')
    dev = pd.read_csv(RESULTS / 'development_model_comparison.csv').set_index(['model', 'variant'])
    for variant in ['default', 'tuned', 'kmeans_distances']:
        require(f"{dev.loc[('LogisticRegression', variant), 'mean_fold_f1_macro']:.6f}" in markdown,
                'Markdown development metric differs.')
    matrix = read_json(RESULTS / 'final_confusion_matrices.json')['matrices']['LogisticRegression']
    require(f'{matrix[1][1]} of {sum(matrix[1])}' in markdown, 'Markdown draw count differs.')
    for path in (ROOT / 'milestone2/results').glob('*.png'):
        with Image.open(path) as image:
            image.verify()
    embedded = 0
    for cell in code:
        for output in cell.outputs:
            if 'image/png' in output.get('data', {}):
                with Image.open(io.BytesIO(base64.b64decode(output.data['image/png']))) as image:
                    image.verify()
                embedded += 1
    packages = {}
    for line in (ROOT / 'requirements.txt').read_text().splitlines():
        if line and not line.startswith('#'):
            name, version = line.split('==')
            actual = importlib.metadata.version(name)
            require(actual == version, f'Environment differs: {name} {actual}, expected {version}')
            packages[name] = actual
    config = read_json(ROOT / 'data/processed/preprocessing_config.json')
    for pipeline in model_pipelines(config).values():
        require(not hasattr(pipeline, 'classes_'), 'Pipeline specification unexpectedly fitted.')
    require(make_preprocessor(config, clusters=True).transformers[-1][1]['kmeans'].get_params()['n_clusters'] == 3,
            'K-Means definition changed.')
    return {'unchanged_core_function_asts': len(unchanged) + 3, 'python_sources': 'parse successfully',
            'notebook_code_cells': len(code), 'artifact_tables_checked': tables, 'embedded_pngs': embedded,
            'python': platform.python_version(), 'packages': packages}


def run_checks():
    results = []
    with block_model_calls():
        for name, function in [
            ('Copied frozen evidence', lambda: {'unchanged_files': check_evidence(ROOT)}),
            ('Exact personalised sample and feature exports', verify_sample_and_features),
            ('Independent historical feature oracle', verify_history),
            ('Development predictions, folds and preprocessing', verify_development),
            ('Search arithmetic and model selection', verify_search_and_selection),
            ('Final predictions, metrics, model settings and chronology', verify_final),
            ('Isolated synthetic checks and freeze guards', verify_synthetic_and_guards),
            ('Source equivalence, notebook and dependencies', verify_source_notebook_and_dependencies),
        ]:
            try:
                results.append({'check': name, 'status': 'PASS', 'detail': function()})
            except Exception as error:
                results.append({'check': name, 'status': 'FAIL', 'error': f'{type(error).__name__}: {error}'})
    return {'success': all(row['status'] == 'PASS' for row in results), 'checks': results,
            'training_searches_and_new_predictions': 0,
            'scope': 'Saved-evidence arithmetic, static inspection and synthetic checks; not a fresh experiment.'}


if __name__ == '__main__':
    result = run_checks()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['success'] else 1)
