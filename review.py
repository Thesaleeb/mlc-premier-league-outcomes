"""Safe entry point: validate inputs and read the completed experiment."""
from pathlib import Path
import json
from milestone2.experiment import load_inputs, build_folds
from milestone2.final_evaluation import load_saved_evaluation

ROOT = Path(__file__).resolve().parent


def review():
    inputs = load_inputs(ROOT)
    _, folds = build_folds(inputs.development)
    metrics, _, _, _ = load_saved_evaluation(ROOT)
    selected = json.loads((ROOT / 'milestone2/results/selected_model.json').read_text())
    print('Saved experiment review; no models fitted or asked for predictions.')
    print('Seed: 202301228 | personalised: 1,425 | development: 1,149 | historical test: 276')
    print('Development-selected model:', selected['model'], selected['parameters'])
    print('\nChronological folds:')
    print(folds.to_string(index=False))
    print('\nSaved final historical test metrics:')
    print(metrics[['model', 'accuracy', 'f1_macro', 'f1_weighted', 'log_loss',
                   'brier_multiclass']].to_string(index=False))
    return metrics


if __name__ == '__main__':
    review()
