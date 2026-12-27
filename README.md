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

**Exact version of the data.** By default the newest version of the Hugging Face data set
is used. The thesis used the version (revision)
`de4e636eddf568a9394cc01fb0b9e1da04a6babf` (the data set has not changed since
16 Oct 2025; the files of March and May 2025 not since June 2025). To download exactly
this version, add `--revision de4e636eddf568a9394cc01fb0b9e1da04a6babf` to the commands
of steps 1 and 2. The version used is printed and stored in
`daten/spalten/<month>/REVISION.txt`.

## Setup

Python 3.13 with the packages in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

## Sample

Only normal rated blitz and bullet games are used (Lichess events `Rated Blitz game` and
`Rated Bullet game`; no arena or Swiss tournaments, no UltraBullet), with the results 1-0,
0-1 or 1/2-1/2 and without accounts that have the title `BOT`. Every filter on the player
is also applied to the opponent, except the 30-minute limit. Details are in Chapter 3 and
Appendix E.2 of the thesis.

| Filter | Player | Opponent | Where |
|---|---|---|---|
| no arena or Swiss game in the time control during the month | yes | yes | column `turnier_spieler` (`daten_vorbereiten.py`), dropped in `analyse.py` |
| at least 50 rated games in the time control during the month | yes | yes | `daten_vorbereiten.py` (player), `analyse.py` (`n_partien_geg`) |
| rating at least 1000 | yes | yes | `analyse.py` |
| previous game (same time control, same month) known | yes | yes | `daten_vorbereiten.py` |
| previous game had ended when the current game started: the current rating equals the rating before the previous game plus its rating change | yes | yes | columns `vorige_beendet`, `vorige_beendet_geg` |
| rating change of the previous game recorded | yes | yes | `analyse.py` (`e_vorher_wertung`, `r_aenderung_vorher_geg`) |
| previous game started at most 30 minutes (1800 seconds) before the current game | yes | no | `daten_vorbereiten.py`; the opponent's previous result is only a control variable |

Robustness rows in `analyse.py`: without draws; rating change <= 15 for both players
(leaves out new accounts); without rematches (previous game of the player or of the opponent against each other,
column `revanche`); including ratings below 1000; including tournament players.

All standard errors are clustered by player and by opponent (two-way clustering, as in
Tubul and Heller 2026; decided 20 Dec 2026).

## Reproducing the results

Run the scripts from this folder, in this order.

| Step | Command | Produces | Thesis |
|---|---|---|---|
| 1 | `python daten_vorbereiten.py 2025 3` | `analysedaten_2025-03.parquet` (exploration sample, March 2025, hash groups 0-9) | App. B, D |
| 2 | `python daten_vorbereiten.py 2025 5 50 10 20` | `analysedaten_2025-05.parquet` (confirmation sample, May 2025, hash groups 20-29) | Ch. 3, 5, App. C, E |
| 3 | `python daten_vorbereiten.py 2025 5 50 10 20 --nur-bauen --alle-pausen` | `analysedaten_2025-05_alle_pausen.parquet`: the same sample without the 30-minute limit (parts from step 2 are reused) | Ch. 5 |
| 4 | `python analyse.py analysedaten_2025-03.parquet` | descriptive statistics, Brier scores, CORP diagrams, regressions, robustness checks for March, all numbers as `tables/2025-03/zahlen.tex` | App. D |
| 5 | `python analyse.py analysedaten_2025-05.parquet` | the same for May, including the two confirmatory tests (`TESTPLAN_2025-05.md`) | Ch. 3, 5, App. C, E |
| 6 | `python zeit_abbildung.py analysedaten_2025-05_alle_pausen.parquet` | effect of a loss by time since the start of the previous game (pause windows) | Ch. 5 |
| 7 | `python uebernehmen.py 2025-03` and `python uebernehmen.py 2025-05` (after steps 8-10) | **thesis helper, not part of the analysis:** copies the numbers and figures into the author's thesis files; only works inside the thesis project | all chapters |
| 8 | `python konstante_abbildung.py analysedaten_2025-03.parquet` | re-estimated Elo scale constant | App. B |
| 9 | `python elo_kurve_abbildung.py analysedaten_2025-03.parquet` | Elo curve against the actual mean score by rating difference | App. B |
| 10 | `python sessions_abbildung.py . --monat 2025-05` (`.` = this folder, where the data are) | time between games and session lengths (players of the main sample) | App. E.1 |
| 11 | `python steigung_pruefung.py analysedaten_2025-05.parquet` | slope b of the simple Mincer-Zarnowitz regression for other forecasts and subgroups (why the forecast is too extreme) | Ch. 5 |
| 12 | `python filter_steigung.py analysedaten_2025-05.parquet` | slope b for all normal rated games of the month and with the filters of the main sample added one at a time | Ch. 5 |
| 13 | `python zusatz_zahlen.py analysedaten_2025-03.parquet analysedaten_2025-05.parquet` | a few numbers the other scripts do not print: median number of games per player, share of games with a rating difference of at most 100 points, effect of a loss with the re-estimated Elo constant | App. A, B |

`corp.py` is a helper module (CORP reliability diagrams and the CORP decomposition of the
Brier score, Dimitriadis, Gneiting and Jordan 2021) used by `analyse.py`; it is not run on
its own.

Besides the two tests fixed in advance, `analyse.py` reports: the position of the player's
average rating in the month between the current and the lagged rating (section 6), an
exploratory regression with the mean score in the five games before the previous game
(section 7), and the regression of the recalibrated surprise S - E_hat (section 8).

Step 1 downloads only the needed columns and can be restarted if it is interrupted;
finished parts are skipped. All random choices (side per game, 10 % player sample) are
fixed, so the results of the scripts can be reproduced exactly with the same data version
and the package versions in `requirements.txt` (the random draws use the hash function of
DuckDB, which may differ between DuckDB versions).

All outputs are written into this folder: data sets as `analysedaten_<month>.parquet`, raw
columns in `daten/`, tables in `tables/<month>/` and figures in `figures/<month>/` (none of
them is stored in the repository).

## Frozen code

The code of the confirmatory analysis was frozen with the tag `bestaetigung-2025-05`
before the May data set was built (`TESTPLAN_2025-05.md`). Frozen are the analysis
scripts: `daten_vorbereiten.py`, `analyse.py`, `corp.py`, `zeit_abbildung.py`,
`konstante_abbildung.py`, `elo_kurve_abbildung.py`, `sessions_abbildung.py`,
`steigung_pruefung.py`, `filter_steigung.py` and `requirements.txt`. Not frozen are this
README, `uebernehmen.py` (thesis helper), the execution record in the test plan and
`zusatz_zahlen.py`, which was added on 27 December 2026, after the confirmation run (it only
prints additional numbers for the appendices and is not part of the tests). Whether
the frozen files were changed after the tag can be checked with

```bash
git diff bestaetigung-2025-05 -- daten_vorbereiten.py analyse.py corp.py zeit_abbildung.py konstante_abbildung.py elo_kurve_abbildung.py sessions_abbildung.py steigung_pruefung.py filter_steigung.py requirements.txt
```

(no output = unchanged).

## Exploration and confirmation

All specifications were developed on March 2025 and April 2025. The hypothesis tests are
run once on May 2025, which is analysed only after the specification was fixed in
`TESTPLAN_2025-05.md` (committed and tagged before the May data set was built; the raw
columns of May were downloaded before, but not opened; see the thesis, Section 3.3).

April 2025 was originally planned as the confirmation month and was tested once on 13 November
2026 (H1 and H2 were supported in both time controls). After that, the sample filters were still
changed. April therefore counts as exploration, and May 2025 is the new confirmation month. The
changes since then are listed in the change log of `TESTPLAN_2025-05.md`.

The samples contain different players. Every user name is assigned by a hash to one of
100 groups: March uses groups 0-9 (the default), April 10-19 and May 20-29 (the last
argument of `daten_vorbereiten.py`), so no player of the exploration months is in the
confirmation sample. Opponents are not restricted.
