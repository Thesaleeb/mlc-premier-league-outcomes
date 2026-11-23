# MLC Milestone 2

Start with **MS2Report.pdf** and **football_project.ipynb**. Keep this whole folder
together: the notebook needs its helper modules, data and saved results.

## Run the notebook

Use Python 3.13.6 and the pinned environment in `requirements.txt`. If needed:

```powershell
python -m pip install -r requirements.txt
```

Open the extracted `MLC_Milestone2` folder in VS Code or Jupyter, select that kernel,
and run all cells in `football_project.ipynb`. The working directory must be this
folder. No installation or download is performed by the notebook.

**Run All reviews the completed experiment.** It validates data, recomputes metrics
from saved predictions and displays recorded results. It does not refit models or
repeat the historical test. Model fitting and prediction methods are blocked in the
review kernel. Missing or changed evidence raises an error rather than triggering
a new experiment. Saving the notebook changes only its own review outputs.

The notebook includes complete historical source in Section 12. Those source blocks
are text for inspection, not executable cells. All original code-cell source,
execution counts and output payloads are also in `evidence/notebook_outputs.json`.
The exact source files under `evidence/source/` explain the recorded training,
tuning and final evaluation. They retain their original hashes and messages.

For a short terminal review, run `python review.py`. For the optional read-only
audit, run `python -m audit.verify`. These commands do not train or predict.

## Files

| Path | Purpose |
|---|---|
| `MS2Report.pdf` | Implementation, tuning, results and limitations |
| `football_project.ipynb` | Executed review with historical source reference |
| `data_preparation.py` | Sampling, historical form and cleaning helpers |
| `milestone2/experiment.py` | Validated inputs, folds and unfitted model definitions |
| `milestone2/development.py` | CV/search logic with frozen-state guards |
| `milestone2/final_evaluation.py` | Recalculate and validate saved final metrics |
| `data/` | Exact source snapshots and personalised feature exports |
| `milestone2/models/` | Four unchanged fitted pipelines |
| `milestone2/results/` | Unchanged predictions, metrics, plots and receipts |
| `evidence/` | Original source and notebook outputs |
| `audit/` | Optional arithmetic, provenance and synthetic checks |

Personalisation uses seed **202301228** and 75% FTR-stratified sampling: 1,425 of
1,900 matches. Development has 1,149 matches; the 2025/26 historical test has 276.
Three expanding seasonal folds give 869 validation matches per configuration.
Tuned logistic regression was selected by mean development macro-F1 0.411239.
Its historical-test macro-F1 is 0.3938 and accuracy is 42.03%.

This is rolling pre-match evaluation. Earlier completed fixtures may update form;
model weights and fitted preprocessing remain fixed within each evaluated season.
The report and notebook retain the retrospective-sampling and availability limits.

## Dataset sources

Archive: https://www.football-data.co.uk/englandm.php

Column definitions: https://www.football-data.co.uk/notes.txt

- 2021/22: https://www.football-data.co.uk/mmz4281/2122/E0.csv
- 2022/23: https://www.football-data.co.uk/mmz4281/2223/E0.csv
- 2023/24: https://www.football-data.co.uk/mmz4281/2324/E0.csv
- 2024/25: https://www.football-data.co.uk/mmz4281/2425/E0.csv
- 2025/26: https://www.football-data.co.uk/mmz4281/2526/E0.csv

The included snapshots are pinned by hashes; the review does not fetch current data.
