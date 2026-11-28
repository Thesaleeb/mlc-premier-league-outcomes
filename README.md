# MLC Premier League outcome classification

MLC final implementation - Milestones 1-3
Student ID / deterministic seed: 202301228
Task: full-time outcome classification H/D/A, not exact football scores.

Open football_project.ipynb from this folder, with Python 3.13.6 and the pinned
requirements.txt environment. Keep all subfolders together. Run all 16 code cells.
No notebook cell installs packages, downloads data or calls an external service.

Sections 1-11 review the frozen M1/M2 results. Sections 12-14 check and explain
the separate completed AI baseline. All 16 code cells run with model fitting and
prediction blocked. The last cell confirms that the call count is zero.
Missing or inconsistent evidence stops execution; restore the original files.
The baseline's original implementation remains available for inspection.

The notebook includes the historical training source as text references. The
exact original notebook outputs and code are in evidence/. There is one final
.ipynb file; no draft notebooks. The original M2 submission ZIP outside this
folder was not modified. Old M2 packaging receipts describe that earlier stage.

Run the read-only independent checks from this folder:
    python -B verify_m3.py
The checks recalculate metrics, compare match identities and folds, verify
training-only preprocessing, and check the original baseline log. They review
saved experiments; they do not create a new experiment.

Actual results, on exactly the same 276 historical test matches:
    Tuned M2 LR: accuracy 42.03%, macro-F1 .3938, weighted-F1 .4140
    Fixed AI tree: accuracy 46.38%, macro-F1 .3998, weighted-F1 .4301
Tree gets 128 correct versus LR 116, but recognises 9/73 draws versus LR 14/73.
Its probability scores are worse. It was not tuned or revised after scoring.
The tree had lower mean-fold development macro-F1 (.371267 versus .411239).
This retrospective comparison is not evidence of human-versus-AI superiority.

Important files:
- football_project.ipynb: the final notebook with executed outputs.
- data_preparation.py and milestone2/: the main project helpers and model setup.
- ai_baseline.py: the fixed generated baseline code, unchanged since scoring.
- ai_analysis.py: comparison tables, figures and factual critique.
- ai_interaction/: the actual request, full response and pre-run protocol.
- ai_results/: baseline predictions, comparison and original run receipt.
- milestone2/results/: the original M2 scores and predictions.
- data/: the exact used datasets, manifests and source links.
- MLC_Milestone_3_Submission.pdf: the complete report and Appendices A-C.
- MLC_Milestone_3_Submission.docx: the editable version of the same report.
- REPORT_BODY.txt: the report body text.
- APPENDIX_B_INDEX.json: included source files and their hashes.
- REQUIREMENTS_CHECKLIST.csv: requirements, evidence and remaining personal steps.
- M3_VERIFICATION.json: results of the independent technical checks.
- VIVA_GUIDE.txt: a five-minute demonstration outline and practice questions.
- READABILITY_NOTES.txt: the readability changes and preserved evidence.

For later edits, open the Word copy. Keep the code in Appendix B and the genuine
AI interaction in Appendix C intact. After reviewing the report,
use one complete Word or PDF document for the report upload, as the brief asks.

Repository: https://github.com/Thesaleeb/mlc-premier-league-outcomes
The student requested that all repositories be private. This repository therefore
does not satisfy anonymous examiner access. The brief requests a public GitHub
repository or accepted shared TKH OneDrive alternative. Resolve access with the
module team before submission; no collaborator was added by this workflow.
The student has said they will arrange approved private-repository access.

The stated preference is higher accuracy even if draws are rarely predicted.
A revised objective needs fresh future validation rather than a post-hoc
change to M2's frozen selection.
Viva attendance, any requested demonstration video, Moodle upload and any late
submission arrangements are student actions, not verified by these files.

Dataset sources (pinned snapshots included, no fresh download required):
Archive: https://www.football-data.co.uk/englandm.php
Definitions: https://www.football-data.co.uk/notes.txt
2021/22: https://www.football-data.co.uk/mmz4281/2122/E0.csv
2022/23: https://www.football-data.co.uk/mmz4281/2223/E0.csv
2023/24: https://www.football-data.co.uk/mmz4281/2324/E0.csv
2024/25: https://www.football-data.co.uk/mmz4281/2425/E0.csv
2025/26: https://www.football-data.co.uk/mmz4281/2526/E0.csv

Data definitions and technical references:
https://scikit-learn.org/stable/common_pitfalls.html#data-leakage
https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
