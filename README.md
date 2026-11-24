# MLC Premier League outcome classification

MLC final implementation - Milestones 1-3
Student ID / deterministic seed: 202301228
Task: full-time outcome classification H/D/A, not exact football scores.

Open football_project.ipynb from this folder, with Python 3.13.6 and the pinned
requirements.txt environment. Keep all subfolders together. Run all 16 code cells.
No notebook cell installs packages, downloads data or calls an external service.

Sections 1-11 review M1/M2 frozen results with fitting/prediction blocked. Section
12 performs only the new fixed AI-tree experiment if its evidence is absent.
With the included evidence, Run All verifies and loads saved results instead.
It does not train the M2 models or repeat any historical holdout predictions.
An incomplete baseline run raises an error; never delete its receipt to retry.

The notebook includes the historical training source as text references. The
exact original notebook outputs and code are in evidence/. There is one final
.ipynb file; no draft notebooks. The original M2 submission ZIP outside this
folder was not modified. Old M2 packaging receipts describe that earlier stage.

Run the read-only independent checks from this folder:
    python -B verify_m3.py
Do not use the legacy full M2 audit as a check of the new notebook cell count;
its first-stage assumptions describe the original 14-cell review notebook.
verify_m3.py reuses its applicable data/model checks and adds the M3 checks.

Actual results, on exactly the same 276 historical test matches:
    Tuned M2 LR: accuracy 42.03%, macro-F1 .3938, weighted-F1 .4140
    Fixed AI tree: accuracy 46.38%, macro-F1 .3998, weighted-F1 .4301
Tree gets 128 correct versus LR 116, but recognises 9/73 draws versus LR 14/73.
Its probability scores are worse. It was not tuned or revised after scoring.
The tree had lower mean-fold development macro-F1 (.371267 versus .411239).
This retrospective comparison is not evidence of human-versus-AI superiority.

Important files:
    ai_baseline.py                    fixed code hashed before the run
    ai_analysis.py                    results, charts and factual critique
    ai_interaction/                   genuine request, full response, protocol
    ai_results/                       predictions, comparisons and run receipt
    milestone2/results/               unchanged original scores/predictions
    data/                             exact used datasets, manifests and sources
    MLC_Milestone_3_Report_Clean.pdf         complete report with Appendices A-C
    MLC_Milestone_3_Report_Clean.docx        editable report with the same code and AI log
    REPORT_BODY.txt              final AI-assisted report body
    APPENDIX_B_INDEX.json             complete source index and hashes
    REQUIREMENTS_CHECKLIST.csv         requirement coverage and personal steps
    VIVA_GUIDE.txt                     five-minute demonstration preparation
    READABILITY_NOTES.txt             main-code and wording changes

For later edits, open the Word copy. Keep the code in Appendix B and the genuine
AI interaction in Appendix C intact. After finalising your own report analysis,
use one complete Word or PDF document for the report upload, as the brief asks.

Repository: https://github.com/Thesaleeb/mlc-premier-league-outcomes
The student requested that all repositories be private. This repository therefore
does not satisfy anonymous examiner access. The brief requests a public GitHub
repository or accepted shared TKH OneDrive alternative. Resolve access with the
module team before submission; no collaborator was added by this workflow.
The student has said they will arrange approved private-repository access.

The report explicitly discloses AI assistance, including report wording. The brief requires the student's
own report text and analysis. Finalise that personally; do not submit this draft
as independently written analysis. The student's stated preference is higher
accuracy even if draws are rarely predicted; a revised objective needs fresh
future validation rather than a post-hoc change to M2's frozen selection.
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
