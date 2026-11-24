"""Tables, figures and factual critique from saved predictions only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from milestone2.experiment import LABELS


def critique_text(result):
    ai = result['ai_test']
    old, new = result['comparison']
    draw = ai['confusion_matrix'][1][1]
    return (
        f"Tuned M2 logistic regression: accuracy {old['accuracy']:.2%}, macro-F1 {old['f1_macro']:.4f}. "
        f"Fixed AI tree: accuracy {new['accuracy']:.2%}, macro-F1 {new['f1_macro']:.4f}. "
        f"AI minus M2: {(new['accuracy']-old['accuracy'])*100:+.2f} accuracy percentage points and "
        f"{new['f1_macro']-old['f1_macro']:+.4f} macro-F1. The AI tree recognised {draw}/73 draws; "
        "M2 recognised 14/73. See the paired counts for which fixtures differed.\n\n"
        "No invented dataset columns, unsupported factual claims or current-match score inputs "
        "were found in the generated baseline. Reusing the validated pipeline avoids a random "
        "split and preprocessing leakage. However, depth 5 and leaf size 10 were arbitrary, "
        "balanced weights do not guarantee good draw predictions, and the tree was not tuned. "
        "Scaling and constant Div add no useful split information for this tree; Season and "
        "exact Time may encode unstable patterns. Zero-probability leaves can hurt log loss. "
        "A single shallow tree may miss interactions, and there is no calibration or uncertainty "
        "analysis. These are limitations, not evidence that additional tuning would improve it.\n\n"
        "The comparison holds sample, features, folds and metrics constant, but model family and "
        "tuning effort differ. The generator knew the M2 scores, "
        "and historical EDA/personalisation included the eventual test. Therefore these scores "
        "do not establish human superiority, statistical significance or future betting value. "
        "The student's stated preference is accuracy even with few draw predictions; that is "
        "a different objective from the frozen macro-F1 selection. Validate a revised objective "
        "on new later data before changing the selected model."
    )


def save_analysis(root, result):
    root = Path(root)
    directory = root / 'ai_results'
    (directory / 'comparison.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    pd.DataFrame(result['comparison']).to_csv(directory / 'comparison.csv', index=False)
    (directory / 'critique_evidence.txt').write_text(critique_text(result), encoding='utf-8')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    sample = pd.read_csv(root / 'data/processed/premier_league_cleaned.csv')
    counts = sample.FTR.value_counts().reindex(LABELS)
    fig, ax = plt.subplots(figsize=(7, 2.6), constrained_layout=True)
    ax.bar(['H: home win', 'D: draw', 'A: away win'], counts, color=['#225b82','#c46e25','#4c8c70'])
    ax.set(title='Personalised sample: 1,425 matches (seed 202301228)', ylabel='Match count', ylim=(0,750))
    for i, count in enumerate(counts):
        ax.text(i, count+15, f'{count} ({count/len(sample):.2%})', ha='center')
    fig.savefig(directory / 'data_profile.png', dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    rows = result['comparison']
    colors = ['#225b82', '#c46e25']
    for ax, key, title in zip(axes, ['cv_mean_macro_f1', 'f1_macro', 'accuracy'],
                              ['Development mean-fold macro-F1', 'Test macro-F1 (276 matches)', 'Test accuracy (276 matches)']):
        values = [row[key] for row in rows]
        ax.bar(['Tuned M2 LR', 'Fixed AI tree'], values, color=colors, width=.6)
        ax.set(title=title, ylim=(0, 1), ylabel='Score')
        for i, value in enumerate(values):
            ax.text(i, value+.025, f'{value:.4f}', ha='center')
    for extension in ['png', 'pdf']:
        fig.savefig(directory / ('comparison.' + extension), dpi=200)
    plt.close(fig)
    old = pd.read_csv(root / 'milestone2/results/final_test_predictions.csv')
    old = old.loc[old.model.eq('LogisticRegression')]
    matrices = [confusion_matrix(old.y_true, old.y_pred, labels=LABELS),
                np.array(result['ai_test']['confusion_matrix'])]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), constrained_layout=True)
    for ax, matrix, title in zip(axes, matrices, ['Tuned M2 logistic regression', 'Fixed AI decision tree']):
        image = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=max(m.max() for m in matrices))
        ax.set(xticks=range(3), yticks=range(3), xticklabels=LABELS, yticklabels=LABELS,
               xlabel='Predicted outcome', ylabel='True outcome', title=title)
        for row in range(3):
            for column in range(3):
                ax.text(column, row, str(matrix[row, column]), ha='center', va='center',
                        color='white' if matrix[row, column] > max(m.max() for m in matrices)/2 else 'black')
    fig.colorbar(image, ax=axes, label='Match count', shrink=.8)
    for extension in ['png', 'pdf']:
        fig.savefig(directory / ('confusion.' + extension), dpi=200)
    plt.close(fig)
