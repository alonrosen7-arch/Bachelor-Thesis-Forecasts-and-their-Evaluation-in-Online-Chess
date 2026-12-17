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

## Sample

Only normal rated blitz and bullet games are used (Lichess events `Rated Blitz game` and
`Rated Bullet game`; no arena or Swiss tournaments). A game is analysed only if neither
the player nor the opponent played an arena or Swiss game in that time control during the
month. `daten_vorbereiten.py` marks such players (column `turnier_spieler`), and
`analyse.py` drops them from the main sample; the robustness row "Incl. tournament
players" keeps them. Details are in Chapter 3 and Appendix E.2 of the thesis.

Further filters (same for every month):

- **Active players.** Both the player and the opponent must have played at least 50 rated
  games in the time control during the month (player: `daten_vorbereiten.py`; opponent:
  `analyse.py`, column `n_partien_geg`).
- **Short breaks.** The player's previous game must have started at most 30 minutes before
  the current game (player only; the opponent's previous loss is a control variable).
- **Previous game finished.** The current rating must equal the rating before the previous
  game plus its rating change (column `vorige_beendet`). Otherwise the previous game was
  still running when the current game started, and its result was not yet known; these
  games are dropped.
- **Rating floor.** Both ratings at least 1000 (robustness row "Incl. low ratings" without
  this filter).
- **Robustness row "Rating change <= 15".** Keeps only games in which the ratings of both
  players changed by at most 15 points in their previous game (columns
  `e_vorher_wertung` and `r_aenderung_vorher_geg`), to leave out new accounts.

## Reproducing the results

Run the scripts from this folder, in this order.

| Step | Command | Produces | Thesis |
|---|---|---|---|
| 1 | `python daten_vorbereiten.py 2025 3` | `analysedaten_2025-03.parquet` (exploration sample, March 2025) | Ch. 3 |
| 1b | *confirmation month: added with the final run* | confirmation sample (different players, see below) | Ch. 3, 5 |
| 2 | `python analyse.py analysedaten_2025-03.parquet` | descriptive statistics, Brier scores, CORP diagrams, regressions, robustness checks, all numbers as `tables/<month>/zahlen.tex` | Ch. 3, 5, App. C, D |
| 2b | `python analyse.py <confirmation sample>` | the same for the confirmation month (confirmatory tests) | Ch. 5 |
| 3 | `python uebernehmen.py 2025-03` (and the confirmation month) | copies `zahlen.tex` and the CORP diagrams into the thesis | all chapters |
| 4 | `python konstante_abbildung.py analysedaten_2025-03.parquet` | re-estimated Elo scale constant | App. B |
| 5 | `python sessions_abbildung.py` | time between games and session lengths | App. E.1 |
| 6 | `python daten_vorbereiten.py 2025 3 --nur-bauen --alle-pausen` | `analysedaten_2025-03_alle_pausen.parquet`: the same sample without the 30-minute limit (parts from step 1 are reused) | Ch. 5 |
| 7 | `python zeit_abbildung.py analysedaten_2025-03_alle_pausen.parquet` | effect of a loss by time since the start of the previous game (pause windows), figures `figures/<month>/zeit_*.pdf` | Ch. 5 |
| 8 | `python steigung_pruefung.py analysedaten_2025-03.parquet` | slope b of the simple Mincer-Zarnowitz regression for other forecasts and subgroups (why the forecast is too extreme) | Ch. 5 |
| 9 | `python elo_kurve_abbildung.py analysedaten_2025-03.parquet` | Elo curve against the actual mean score by rating difference, `../figures/elo_kurve_*.pdf` | App. B |
| 10 | `python filter_steigung.py analysedaten_2025-03.parquet` | slope b for all normal rated games of the month (from the parts of step 1) and with the filters of the main sample added one at a time (is the flat slope caused by the filters?) | Ch. 5 |

`corp.py` is a helper module (CORP reliability diagrams and the CORP decomposition of the
Brier score, Dimitriadis, Gneiting and Jordan 2021) used by steps 2 and 4; it is not run on
its own. `farbe_check.py` is a check of the colour assignment during development.
`simulation.py` (a Monte Carlo study) belonged to an earlier draft and is not used in the
thesis.

Besides the two tests fixed in advance, `analyse.py` reports: the position of the player's
average rating in the month between the current and the lagged rating (section 6), an
exploratory regression with the mean score in the five games before the previous game
(section 7), and the regression of the recalibrated surprise S - E_hat (section 8).

Step 1 downloads only the needed columns and can be restarted if it is interrupted;
finished parts are skipped. All random choices (side per game, 10 % player sample) are
fixed, so every number in the thesis can be reproduced exactly.

## Exploration and confirmation

All specifications were developed on March 2025. The hypothesis tests are run once on a
confirmation month that is analysed only after the specification is fixed (see the thesis,
Section 3.3).

The two samples contain different players. Every user name is assigned by a hash to one of
100 groups. March uses groups 0-9 (the default); the confirmation sample uses other groups
(the last argument of `daten_vorbereiten.py`), so no player of the exploration sample is in
the confirmation sample.
