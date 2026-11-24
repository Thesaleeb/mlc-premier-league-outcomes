"""Independent saved-evidence checks. Never fit or predict."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import nbformat
from audit.safety import block_model_calls
from audit import verify as historical
from ai_baseline import run_or_load


def matrix_metrics(rows):
    labels = ['H', 'D', 'A']
    matrix = np.array([[sum((rows.y_true == true) & (rows.y_pred == predicted))
                        for predicted in labels] for true in labels])
    total = matrix.sum()
    supports = matrix.sum(axis=1)
    denominator = supports + matrix.sum(axis=0)
    f1 = np.divide(2*np.diag(matrix), denominator, out=np.zeros(3), where=denominator != 0)
    return matrix, dict(accuracy=float(np.trace(matrix)/total), f1_macro=float(f1.mean()),
                        f1_weighted=float(np.dot(f1, supports)/total))


def verify(root):
    root = Path(root).resolve()
    checks = []
    # The first seven M2 audit groups do not assume the old 14-cell notebook.
    historical.ROOT = root
    historical.RESULTS = root / 'milestone2/results'
    with block_model_calls():
        for function in [historical.verify_sample_and_features, historical.verify_history,
                         historical.verify_development, historical.verify_search_and_selection,
                         historical.verify_final, historical.verify_synthetic_and_guards]:
            function()
            checks.append(function.__name__)
        frozen = json.loads((root / 'evidence/copied_artifacts.json').read_text())
        for name, expected in frozen.items():
            assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
        checks.append(f'{len(frozen)} unchanged M2 frozen artifacts')
        # All sklearn fitting and predicting is blocked: this must use only the cache.
        actual = run_or_load(root)
    saved = json.loads((root / 'ai_results/comparison.json').read_text())
    assert actual == saved, 'Written comparison differs from reconstructed result'
    test = pd.read_csv(root / 'ai_results/test_predictions.csv')
    cv = pd.read_csv(root / 'ai_results/cv_predictions.csv')
    for rows, recorded in [(test, saved['ai_test'])] + [
        (cv.loc[cv.fold.eq(row['fold'])], row) for row in saved['ai_cv']]:
        matrix, values = matrix_metrics(rows)
        for key, value in values.items():
            assert abs(value-recorded[key]) < 1e-12, key
    assert matrix_metrics(test)[0].tolist() == saved['ai_test']['confusion_matrix']
    probability = test[['p_H','p_D','p_A']].to_numpy()
    assert np.isfinite(probability).all() and (probability >= 0).all() and (probability <= 1).all()
    assert np.allclose(probability.sum(axis=1), 1, rtol=0, atol=1e-12)
    onehot = np.array([[int(value == label) for label in ['H','D','A']] for value in test.y_true])
    assert abs(np.square(onehot-probability).sum(axis=1).mean()-saved['ai_test']['brier_multiclass']) < 1e-12
    clipped = probability.clip(np.finfo(float).eps, 1-np.finfo(float).eps)
    assert abs(-(onehot*np.log(clipped)).sum(axis=1).mean()-saved['ai_test']['log_loss']) < 1e-12
    checks.extend(['independent integer-confusion arithmetic', 'independent probability metrics',
                   'cached replay with all model calls blocked'])
    protocol = json.loads((root / 'ai_interaction/protocol.json').read_text())
    for name, key in [('actual_user_request.txt','prompt_sha256'),('initial_ai_response.txt','response_sha256')]:
        assert hashlib.sha256((root/'ai_interaction'/name).read_bytes()).hexdigest() == protocol[key]
    response = (root / 'ai_interaction/initial_ai_response.txt').read_text(encoding='utf-8')
    assert (root / 'ai_baseline.py').read_text(encoding='utf-8') in response
    checks.append('full generated baseline source matches pre-run response')
    notebook_paths = list(root.rglob('*.ipynb'))
    assert notebook_paths == [root / 'football_project.ipynb'], notebook_paths
    notebook = nbformat.read(notebook_paths[0], 4)
    code = [cell for cell in notebook.cells if cell.cell_type == 'code']
    assert [cell.execution_count for cell in code] == list(range(1, len(code)+1))
    assert not any(output.output_type == 'error' for cell in code for output in cell.outputs)
    checks.append(f'{len(code)} sequentially executed notebook cells without errors')
    assert sum(saved['paired'].values()) == 276
    assert saved['paired']['both_correct'] + saved['paired']['only_ai_correct'] == int(test.y_true.eq(test.y_pred).sum())
    return {'success': True, 'checks': checks, 'fresh_model_calls_during_verification': 0,
            'report_status': 'Numerical and execution checks passed; report review is separate',
            'viva_attendance_and_video': 'not verified'}


if __name__ == '__main__':
    result = verify(Path(__file__).resolve().parent)
    print(json.dumps(result, indent=2))
    (Path(__file__).resolve().parent/'M3_VERIFICATION.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
