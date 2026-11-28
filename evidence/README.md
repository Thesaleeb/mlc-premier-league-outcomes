# Historical evidence

Data, fitted models and `milestone2/results/` are byte-for-byte copies. Their paths
are retained so existing dataset and model references remain usable. The original
project, including backups, draft notebooks, teaching materials, report drafts and
audit programs, remains outside this candidate and is unchanged.

Written reports are excluded from this GitHub distribution. The archived M2
metadata still records the original package inventory; its report is kept locally.

`copied_artifacts.json` records the original bytes copied into this candidate.
`source_map.json` maps original implementation paths to exact `.py.txt` snapshots.
Historical freeze/metadata receipts reference the original source hashes, not the
edited modules. Those receipts have not been updated to imply a new experiment.
Some inventory paths in historical metadata refer to archives retained only in the
original project; they are provenance, not current execution instructions.

`notebook_outputs.json` preserves every original code cell's source, execution count
and output payload from the two active notebooks. These are saved historical outputs,
not new execution evidence. The combined notebook replays selected output payloads
under that label. All original payloads remain here, including old path/status messages.
`source/m1_notebook_code.py.txt` and `source/m2_notebook_code.py.txt` preserve notebook
source as text without adding draft notebooks to the candidate.

`prior_checks/` contains selected previous audit receipts, not fresh verification.
Fresh candidate checks are printed by `python -m audit.verify` and recorded in
`CLEANUP_VERIFICATION.json` after the cleanup. They never overwrite historical logs.
