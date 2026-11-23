"""Cross-validation and tuning used by the main M2 project.

The fit/search logic is retained for explanation; review.py never calls it.
"""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, ParameterGrid
from threadpoolctl import threadpool_limits
from .experiment import (LABELS, KEYS, METRICS, assert_exact_folds, class_scores,
                         preprocessing_audit, scores, search_spaces, check_evidence, require)


def refuse_frozen_experiment():
    root = Path(__file__).resolve().parents[1]
    check_evidence(root)
    if (root / 'milestone2/results/experiment_freeze.json').exists():
        raise RuntimeError('Experiment frozen. Review saved predictions; no training or tuning is allowed.')


@dataclass
class CVResult:
    model: str
    variant: str
    fold_metrics: pd.DataFrame
    predictions: pd.DataFrame
    class_metrics: pd.DataFrame
    confusion: dict
    audits: list
    comparison: dict


def evaluate_candidate(pipeline, model, variant, development, folds, config):
    """Fit a fresh copy on each earlier-season fold and collect its predictions."""
    refuse_frozen_experiment()
    assert_exact_folds(development, folds)
    require(pipeline.named_steps['preprocess'].transformers[0][2] == config['numeric_features'],
            'Unexpected preprocessing inputs.')
    features = development[config['model_features']]
    target = development['FTR']
    fold_rows, predictions, reports, audits = [], [], [], []
    matrices = {}
    for fold, (train_rows, validation_rows) in enumerate(folds, start=1):
        fold_model = clone(pipeline)
        start = perf_counter()
        with threadpool_limits(limits=1):
            fold_model.fit(features.iloc[train_rows], target.iloc[train_rows])
        fit_seconds = perf_counter() - start
        start = perf_counter()
        predicted = fold_model.predict(features.iloc[validation_rows])
        predict_seconds = perf_counter() - start
        audit = preprocessing_audit(fold_model, features.iloc[train_rows], config)
        audit.update(model=model, variant=variant, fold=fold)
        audits.append(audit)
        true = target.iloc[validation_rows]
        row = {'model': model, 'variant': variant, 'fold': fold,
               'train_rows': len(train_rows), 'validation_rows': len(validation_rows),
               **scores(true, predicted), 'fit_seconds': fit_seconds, 'predict_seconds': predict_seconds}
        fold_rows.append(row)
        record = development.iloc[validation_rows][['match_id', 'source_row'] + KEYS].copy()
        record.insert(0, 'fold', fold)
        record.insert(0, 'variant', variant)
        record.insert(0, 'model', model)
        record['y_true'], record['y_pred'] = true.to_numpy(), predicted
        predictions.append(record)
        reports.extend({'model': model, 'variant': variant, 'scope': 'fold', 'fold': fold, **r}
                       for r in class_scores(true, predicted))
        matrices[str(fold)] = confusion_matrix(true, predicted, labels=LABELS).tolist()
    out_of_fold = pd.concat(predictions, ignore_index=True)
    require(len(out_of_fold) == 869 and out_of_fold['match_id'].is_unique,
            'Invalid out-of-fold prediction coverage.')
    pooled = scores(out_of_fold['y_true'], out_of_fold['y_pred'])
    matrices['pooled'] = confusion_matrix(out_of_fold['y_true'], out_of_fold['y_pred'], labels=LABELS).tolist()
    reports.extend({'model': model, 'variant': variant, 'scope': 'pooled', 'fold': 0, **r}
                   for r in class_scores(out_of_fold['y_true'], out_of_fold['y_pred']))
    fold_metrics = pd.DataFrame(fold_rows)
    comparison = {'model': model, 'variant': variant, 'folds': 3, 'oof_rows': len(out_of_fold),
                  'selection_eligible': model != 'Dummy'}
    for metric in METRICS:
        comparison[f'mean_fold_{metric}'] = float(fold_metrics[metric].mean())
        comparison[f'std_fold_{metric}'] = float(fold_metrics[metric].std(ddof=0))
        comparison[f'pooled_oof_{metric}'] = pooled[metric]
    comparison['total_fit_seconds'] = float(fold_metrics['fit_seconds'].sum())
    return CVResult(model, variant, fold_metrics, out_of_fold, pd.DataFrame(reports), matrices, audits, comparison)


def tune_models(pipelines, development, folds, config, progress=print):
    """Compare the saved grids on development folds, without a final refit."""
    refuse_frozen_experiment()
    assert_exact_folds(development, folds)
    features = development[config['model_features']]
    target = development['FTR']
    # Explicit pos_label=None avoids a binary positive-label default with string
    # multiclass labels in sklearn 1.8; macro/weighted F1 have no positive class.
    scorer = {'f1_macro': make_scorer(f1_score, labels=LABELS, average='macro', zero_division=0, pos_label=None),
              'accuracy': 'accuracy',
              'f1_weighted': make_scorer(f1_score, labels=LABELS, average='weighted', zero_division=0, pos_label=None)}
    result_frames, selected = [], {}
    for name, space in search_spaces().items():
        progress(f'Searching {name}: {len(list(ParameterGrid(space)))} candidates x 3 chronological folds')
        # No refit: no unnecessary full-development fit, and no final-test access.
        search = GridSearchCV(clone(pipelines[name]), space, scoring=scorer, refit=False,
                              cv=folds, n_jobs=1, error_score='raise', return_train_score=False)
        started = perf_counter()
        with threadpool_limits(limits=1):
            search.fit(features, target)
        elapsed = perf_counter() - started
        cv = pd.DataFrame(search.cv_results_)
        require(np.isfinite(cv['mean_test_f1_macro']).all(), f'Non-finite search scores: {name}.')
        best = int(np.argmax(cv['mean_test_f1_macro'].to_numpy()))
        selected[name] = {
            'params': search.cv_results_['params'][best],
            'mean_cv_f1_macro': float(cv.iloc[best]['mean_test_f1_macro']),
            'std_cv_f1_macro': float(cv.iloc[best]['std_test_f1_macro']),
            'fold_f1_macro': [float(cv.iloc[best][f'split{i}_test_f1_macro']) for i in range(3)],
            'candidate_index': best, 'search_seconds': elapsed,
            'candidates': len(cv), 'fits': len(cv) * 3,
        }
        cv.insert(0, 'model', name)
        cv.insert(1, 'candidate_index', np.arange(len(cv)))
        cv['selected_by_macro_f1'] = cv['candidate_index'].eq(best)
        cv['params_json'] = [json.dumps(p, sort_keys=True) for p in search.cv_results_['params']]
        cv = cv.drop(columns=['params'])
        # JSON params are authoritative; param__ columns remain convenient to inspect.
        cv['search_elapsed_seconds'] = elapsed
        result_frames.append(cv)
        progress(f'{name}: selected mean macro-F1 {selected[name]["mean_cv_f1_macro"]:.6f}')
    return pd.concat(result_frames, ignore_index=True), selected


if __name__ == '__main__':
    refuse_frozen_experiment()
