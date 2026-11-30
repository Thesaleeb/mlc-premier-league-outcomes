# Premier League outcome prediction

Open this folder in VS Code or Jupyter, select Python 3.13 and Run All in football_project.ipynb.
Install the versions in requirements.txt if needed. The notebook actually prepares features,
fits preprocessing, trains and tunes models, and evaluates the fixed M3 tree.
It creates results/ during execution. Saved results are not its input.

Seed: 202301228. Task: home win, draw or away win. The 2025/26 test has been seen before;
this is a reproduction, not new unseen-test evidence. Section 12 records the new M3-only baseline prompt and its generated code.
Appendix C of the report supplied separately records this same new interaction. Reports are not included in this repository.

Data: https://www.football-data.co.uk/englandm.php
Column definitions: https://www.football-data.co.uk/notes.txt
Original snapshots: https://www.football-data.co.uk/mmz4281/2122/E0.csv,
https://www.football-data.co.uk/mmz4281/2223/E0.csv,
https://www.football-data.co.uk/mmz4281/2324/E0.csv,
https://www.football-data.co.uk/mmz4281/2425/E0.csv,
https://www.football-data.co.uk/mmz4281/2526/E0.csv.

Separate milestone versions:
https://github.com/Thesaleeb/mlc-premier-league-outcomes/tree/milestone1-revised
https://github.com/Thesaleeb/mlc-premier-league-outcomes/tree/milestone2-revised
