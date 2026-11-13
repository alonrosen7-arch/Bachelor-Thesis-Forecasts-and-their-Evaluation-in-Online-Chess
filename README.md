# Forecasts and their Evaluation in Online Chess — replication code

Code for the Bachelor thesis *Forecasts and their Evaluation in Online Chess*
(Goethe University Frankfurt, Chair of Econometrics, supervisor Prof. Dr. Timo Dimitriadis).

The thesis evaluates the expected score implied by Lichess ratings as a forecast of game
outcomes (calibration, Brier score, CORP reliability diagrams) and tests whether the result
of a player's previous game predicts the forecast error in the next game.

Comments in the code are written in English. The names of files, functions and variables
and the messages printed in the terminal are German (for example `niederlage_vorher` =
loss in the previous game, `wertung` = rating, `partie` = game, `spieler` = player).

## Data

All data are public. The Lichess Open Database publishes every rated game under the CC0
licence. The scripts read the Parquet copy on Hugging Face
(`Lichess/standard-chess-games`). Reading it needs a free Hugging Face access token, which
is passed as an environment variable and is **not** part of this repository:

```powershell
$env:HF_TOKEN = "hf_..."
```

Downloaded data are not stored in the repository (several hundred MB per month).

## Setup

Python 3.13 with the packages in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

## Reproducing the results

Run the scripts from this folder, in this order.

| Step | Command | Produces | Thesis |
|---|---|---|---|
| 1 | `python daten_vorbereiten.py 2025 3` | `analysedaten_2025-03.parquet` (exploration sample, March 2025) | Ch. 3 |
| 1b | `python daten_vorbereiten.py 2025 4 50 10 10` | `analysedaten_2025-04.parquet` (confirmation sample, April 2025) | Ch. 3, 5 |
| 2 | `python analyse.py analysedaten_2025-03.parquet` | descriptive statistics, Brier scores, CORP diagrams, regressions, robustness (`figures/2025-03`, `tables/2025-03`) | Ch. 3, 5, App. C, D |
| 2b | `python analyse.py analysedaten_2025-04.parquet` | the same for April (confirmatory tests) | Ch. 5 |
| 3 | `python konstante_abbildung.py analysedaten_2025-03.parquet` | re-estimated Elo scale constant | App. B |
| 4 | `python simulation.py` | Monte Carlo study (seed 2026) | App. A |
| 5 | `python sessions_abbildung.py` | time between games and session lengths | App. D |

`corp.py` is a helper module (CORP reliability diagrams and the CORP decomposition of the
Brier score, Dimitriadis, Gneiting and Jordan 2021) used by steps 2 and 3; it is not run on
its own.

Step 1 downloads only the needed columns and can be restarted if it is interrupted;
finished parts are skipped. All random choices (side per game, 10 % player sample,
simulation) are fixed, so every number in the thesis can be reproduced exactly.

## Exploration and confirmation

All specifications were developed on March 2025. The hypothesis tests on April 2025 follow
a test plan that was fixed before any April result was computed (see the thesis,
Section 3.3).

The two samples contain different players. Every user name is assigned by a hash to one of
100 groups. March uses groups 0-9 (the default), April groups 10-19 (the last argument `10`
in step 1b), so no player of the exploration sample is in the confirmation sample.
