"""Recalculate final metrics from saved predictions. No fit or predict path."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from .experiment import LABELS, require, scores, class_scores, check_evidence, digest

MODEL_ORDER = ['Dummy', 'LogisticRegression', 'RandomForest', 'GradientBoosting']


def validate_probabilities(probabilities):
    require(probabilities.ndim == 2 and probabilities.shape[1] == 3 and
            np.isfinite(probabilities).all() and (probabilities >= 0).all() and
            (probabilities <= 1).all(), 'Probabilities must be finite values in [0, 1] for three classes.')
    require(np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12),
            'Predicted probability rows do not sum to one.')


def probability_scores(y_true, probabilities):
    """Calculate log loss and Brier score with columns in H,D,A order."""
    validate_probabilities(probabilities)
    truth = np.asarray(y_true)
    require(len(truth) == len(probabilities) and np.isin(truth, LABELS).all(), 'Invalid probability truth labels.')
    one_hot = np.column_stack([truth == label for label in LABELS]).astype(float)
    clipped = np.clip(probabilities, np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps)
    loss = -np.sum(one_hot * np.log(clipped), axis=1).mean()
    brier = np.sum((probabilities - one_hot) ** 2, axis=1).mean()
    return {'log_loss': float(loss), 'brier_multiclass': float(brier)}


def tables_from_predictions(predictions, frozen):
    require(set(predictions['model']) == set(MODEL_ORDER) and len(predictions) == 4 * 276,
            'Expected four predeclared models x 276 holdout predictions.')
    require(not predictions.duplicated(['model', 'match_id']).any(), 'Duplicate holdout prediction keys.')
    metrics, per_class, matrices = [], [], {}
    for name in MODEL_ORDER:
        group = predictions.loc[predictions['model'].eq(name)]
        require(group['match_id'].tolist() == frozen['test_match_ids'], 'Holdout membership/order changed.')
        probabilities = group[[f'p_{label}' for label in LABELS]].to_numpy()
        require(group['y_true'].isin(LABELS).all() and group['y_pred'].isin(LABELS).all(),
                'Invalid saved holdout labels.')
        row = {'model': name, 'variant': frozen['models'][name]['variant'], 'test_rows': len(group),
               'preselected_on_development': name == frozen['selected_model']['model'],
               **scores(group['y_true'], group['y_pred']),
               **probability_scores(group['y_true'], probabilities)}
        for values in class_scores(group['y_true'], group['y_pred']):
            per_class.append({'model': name, **values})
            label = values['label']
            for key in ['precision', 'recall', 'f1', 'support']:
                row[f'{key}_{label}'] = values[key]
        matrices[name] = confusion_matrix(group['y_true'], group['y_pred'], labels=LABELS).tolist()
        metrics.append(row)
    return pd.DataFrame(metrics), pd.DataFrame(per_class), matrices


def load_saved_evaluation(root):
    """Read saved predictions and check that their reported scores are correct."""
    check_evidence(root)
    directory = Path(root) / 'milestone2/results'
    frozen = json.loads((directory / 'experiment_freeze.json').read_text(encoding='utf-8'))
    state = json.loads((directory / 'final_evaluation_state.json').read_text(encoding='utf-8'))
    require(state['status'] == 'complete' and state['planned_evaluation_passes'] == 1,
            'Final evidence is incomplete. Restore the original evidence; never retry predictions.')
    require(state['freeze_sha256'] == digest(directory / 'experiment_freeze.json'), 'Freeze changed.')
    predictions = pd.read_csv(directory / 'final_test_predictions.csv')
    expected, expected_report, expected_matrices = tables_from_predictions(predictions, frozen)
    metrics = pd.read_csv(directory / 'final_test_metrics.csv')
    report = pd.read_csv(directory / 'final_classification_report.csv')
    matrices = json.loads((directory / 'final_confusion_matrices.json').read_text())['matrices']
    pd.testing.assert_frame_equal(metrics, expected, check_exact=False, atol=1e-12, rtol=0)
    pd.testing.assert_frame_equal(report, expected_report, check_exact=False, atol=1e-12, rtol=0)
    require(matrices == expected_matrices, 'Final confusion matrices differ from saved predictions.')
    return metrics, predictions, report, matrices
