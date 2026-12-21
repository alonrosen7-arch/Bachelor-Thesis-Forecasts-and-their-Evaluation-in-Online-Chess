# Test plan: confirmatory sample May 2025

Written on 19 Dec 2026, **before** any data of May 2025 was downloaded or looked at.
Nothing in this plan may be changed after the freeze (tag `bestaetigung-2025-05`). To save
time, the raw columns of May may be downloaded before the freeze (`--nur-laden`); they are
not opened, and the data set is only built after the tag. The time of the download is
recorded under "Execution record".

This plan replaces the earlier plan for April 2025 (`TESTPLAN_2025-04.md` in the thesis
project, run once on 13 Nov 2026 with the code tagged `april-test-2026-11-13`). After that
run, the sample filters were still developed further on the data of March and April
(see the change log below). April 2025 is therefore treated as part of the exploration,
and May 2025 is the new confirmation month.

## Split

| Sample | Data | Purpose |
|---|---|---|
| Exploration | March 2025 (and April 2025) | choose variables, filters, model and hypotheses |
| Confirmation | May 2025 | the two tests below, run once; all other May results are descriptive |

## Code and data (frozen)

- **Code:** the commit of this repository that adds this file (tag `bestaetigung-2025-05`),
  run without uncommitted changes. Frozen are the analysis scripts `daten_vorbereiten.py`,
  `analyse.py`, `corp.py`, `zeit_abbildung.py`, `konstante_abbildung.py`,
  `elo_kurve_abbildung.py`, `sessions_abbildung.py`, `steigung_pruefung.py`,
  `filter_steigung.py`, the package versions in `requirements.txt` and the sections of this
  plan above "Execution record". After the tag, only the README, the thesis helper
  `uebernehmen.py` (copies results into the thesis files, computes nothing) and the
  execution record may be changed; `git diff bestaetigung-2025-05 -- <frozen files>` must
  stay empty (apart from corrections under the error rule below).
- **Data:** Lichess Open Database, Hugging Face copy (`Lichess/standard-chess-games`),
  month 2025-05:
  `python daten_vorbereiten.py 2025 5 50 10 20` (or in two steps: `2025 5 --nur-laden`,
  then `2025 5 50 10 20 --nur-bauen`), and for the time analysis
  `python daten_vorbereiten.py 2025 5 50 10 20 --nur-bauen --alle-pausen`. Version of the
  data set: revision `de4e636eddf568a9394cc01fb0b9e1da04a6babf` (newest version when the
  May columns were downloaded; the May files have not changed since 11 Jun 2025). It can be
  requested exactly with `--revision`.
- **Players:** user names are hashed into 100 groups. March uses groups 0-9, April 10-19,
  May **20-29**. No player of the March or April sample is in the May sample; this is
  checked after the build: the intersection of the column `spieler` of
  `analysedaten_2025-05.parquet` with that of `analysedaten_2025-03.parquet` and of
  `analysedaten_2025-04.parquet` must be empty. Opponents are not restricted.

## Sample (identical for every month)

Game level: normal rated blitz and bullet games only (events `Rated Blitz game` and
`Rated Bullet game`; no arena or Swiss games, no UltraBullet), results 1-0, 0-1 or
1/2-1/2, no account with the title `BOT` on either side. One side per game is chosen at
random (hash of the game id).

Every filter on the player is also applied to the opponent, except the 30-minute limit:

| Filter | Player | Opponent |
|---|---|---|
| no arena or Swiss game in the time control during the month | yes | yes |
| at least 50 rated games (normal or arena, not Swiss) in the time control during the month | yes | yes |
| rating at least 1000 | yes | yes |
| previous game (same time control, same month) known | yes | yes |
| previous game had ended when the current game started (current rating = rating before the previous game + its rating change) | yes | yes |
| rating change of the previous game recorded | yes | yes |
| previous game started at most 30 minutes (1800 seconds) before the current game | yes | no |

The 30-minute limit applies only to the player, because the opponent's previous result
enters the model only as a control variable.

## Model and primary tests (confirmatory)

Model (1), estimated separately for blitz and bullet by OLS, standard errors clustered by
player and by opponent (two-way clustering, as in Tubul and Heller 2026, who cluster by the
White and the Black player). The same opponent can appear in many games of different
players, so the errors may also be correlated within an opponent. All other clustered
standard errors in the analysis use the same two-way clustering:

S = a + b E + c Loss(t-1) + c2 Draw(t-1) + d OppLoss(t-1) + f White + u

E is the Elo expected score (scale constant 400) from the ratings of both players before
game t. A win in the previous game is the reference category.

| Hypothesis | Null | Test | Decision |
|---|---|---|---|
| H1 (efficiency) | c = c2 = 0 | joint Wald (F) test in model (1) | reject if p < 0.025 |
| H2 (lower score after a loss than after a win) | c >= 0 | one-sided test of c in model (1) | reject if p < 0.025 |

The level is 5 % per hypothesis, divided equally between blitz and bullet (Bonferroni), so
each of the four tests uses 0.025. `analyse.py` prints the tests as "HAUPTTEST H1" and
"HAUPTTEST H2". Model and hypotheses are unchanged since 13 Nov 2026; the standard errors were changed on 20 Dec 2026 (change 7).

**Decision per time control.** The tests are decided and reported separately for blitz and
bullet. A hypothesis is confirmed for a time control if its test there has p < 0.025.
Because the level is divided between the two time controls, the probability of wrongly
rejecting the null hypothesis of H1 (or of H2) in at least one of the two time controls is
at most 5 %. If a null hypothesis is rejected in only one time control, this is reported as
such; no overall statement beyond the two separate results is made.

**Reporting.** The results of the two tests are reported whatever they are. No further
specification (other filters, variables or models) is tried on the May data. Anything
computed on May that is not listed in this plan is labelled as exploratory.

## Secondary results (May, descriptive)

- Model (2) with the player's rating before the previous game; effect size as the interval
  [c from model (2), c from model (1)] with 95 % confidence intervals, converted to rating
  points with the empirical slope b of S = a + b E.
- Simple Mincer-Zarnowitz regression S = a + b E with the F test of a = 0, b = 1; Brier
  scores and the Brier difference test; CORP reliability diagrams with the CORP
  decomposition; coefficients d and f.
- Robustness: without draws; rating change <= 15 (both players); without rematches
  (the previous game of the player or of the opponent was against each other); including
  ratings below 1000; including tournament players; position of the
  average rating in the month (check of the assumption); several games (exploratory);
  recalibrated forecast S - E_hat.
- Time since the previous game (exploratory).
- Slope diagnosis: slope for all normal rated games and with the filters of the main
  sample added one at a time (`filter_steigung.py`); by rating level, by size of the
  rating changes, by experience, and with the monthly average rating
  (`steigung_pruefung.py`).
- Figure on the time between games and the length of sessions.

## Results taken from March (exploration month)

- Comparison regression (thesis, Appendix D).
- Elo scale constant and Elo curve (thesis, Appendix B).

## Execution

1. Commit this plan together with the final code, tag it and push it, before the May
   data set is built (the raw columns may already be downloaded, see the top).
2. Check that all part files of May are present (no `.tmp` file left), build the May data
   set (see above) and check that no player of March or April is in it. The build prints
   checks that must all be 0: games that do not appear exactly twice (once per player),
   duplicate games, games against oneself, games without the opponent's row. `analyse.py`
   prints the number of games in the main sample whose previous game has the same start
   time (expected 0; in March 0). A non-zero value is treated as an error (see below).
3. Run `python analyse.py analysedaten_2025-05.parquet` once and store the complete
   terminal output as `tables/ausgabe_2025-05.txt`. Record the run below.
4. Run the remaining scripts as listed in `README.md`.

**Errors found after the run.** If an error in the code is found after the run, it is
corrected, the correction is recorded under "Execution record" with the date and the
commit, and the results before and after the correction are both reported.

## Change log since the April plan (13 Nov 2026)

All changes were made on the basis of March and April. Changes 1-5 were made before any May
data were downloaded; changes 6 to 8 were made after the raw May columns had been
downloaded, but before any May file was opened.

1. 30 Nov 2026: only normal rated games; games with a player or an opponent who played an
   arena or Swiss game in the time control during the month are excluded (the robustness
   row "including tournament players" keeps them).
2. 3 Dec 2026: the player's previous game must have ended when the current game started.
3. 4 Dec 2026: the opponent must also have played at least 50 games; the robustness row
   "rating change <= 15" applies to both players; standard errors clustered by player and
   opponent as a robustness check.
4. 19 Dec 2026: the opponent's previous game must also be known and must have ended, and
   the rating change of the previous game must be recorded for both players; the pause is
   measured exactly in seconds (before: number of minute boundaries, so that "at most
   30 minutes" could mean up to 30:59); robustness row "without rematches".
5. Secondary results added since 13 Nov 2026: recalibrated forecast, several games,
   position of the average rating, time since the previous game, slope diagnosis.
6. 20 Dec 2026: the robustness row "without rematches" also drops games in which the
   opponent's previous game was against the player (before: only the player's previous
   game against the opponent).
7. 20 Dec 2026 (after an independent review of this plan; raw May columns downloaded but
   not opened): (a) all standard errors, including those of the two primary tests, are
   clustered by player and opponent (before: by player, two-way only as a robustness
   check; in March both give the same standard errors, ratio 1.00); (b) the activity
   threshold counts rated games only (before: Swiss games were counted as well, which only
   affected the robustness row "including tournament players"); (c) checks of the data set
   printed during the build (see "Execution").
8. 21 Dec 2026 (reproducibility, no change to any result): option `--revision` to download a
   fixed version of the data; `konstante_abbildung.py`, `elo_kurve_abbildung.py` and
   `sessions_abbildung.py` write their output into the repository (`figures/<month>/`,
   `tables/<month>/`) instead of the thesis folder; list of the frozen files. In March the
   table of the Elo constant is identical before and after the change.

## Known limitations

- Opponents are not restricted: a player of the March or April sample can appear as an
  opponent in May.
- The previous game is the previous rated game in the same time control; games in other
  time controls are not considered.
- Activity (at least 50 games) is counted over the whole month, including games after the
  observed game.
- Model (2) replaces only the player's rating by the rating before the previous game; for
  the opponent it uses the current rating. This mainly affects the coefficient d.
- Games against BOT accounts and games without a valid result are not in the sequence of
  games. If such a rated game lies between two games, the observed previous game is not the
  actual previous game; the check "previous game had ended" then usually fails (the rating
  no longer matches), so that the game is dropped. The check is indirect (it compares
  ratings, not the end time of the previous game).

## Execution record

(Filled in after the run.)

- Raw columns of May downloaded (`--nur-laden`): 19 Dec 2026, 13:16-14:48; 67 of 67 part files, no unfinished `.tmp` files (3.1 GB, only the columns and Bullet/Blitz games). The files were not opened.
- Freeze (commit, tag `bestaetigung-2025-05`, push): 21 Dec 2026, 11:30 (commit
  `ead4905c700a8ddb60fcb258c89c68132d5e5c97`), pushed to GitHub before the May data set was built.
- Data set built: 21 Dec 2026, 11:31-11:53 (main data set: 5,283,054 games before the
  filters of `analyse.py`; main sample 1,466,507 blitz / 1,444,565 bullet games), data set
  without the 30-minute limit 11:53-12:11 (6,989,101 games). Overlap check: 0 players of
  March and 0 players of April in the May sample.
- `analyse.py` run: once, 21 Dec 2026, 12:11-12:15, with the frozen code (no difference
  to the tag); complete output in `tables/ausgabe_2025-05.txt` (copied to the thesis
  project). Result: H1 and H2 rejected in blitz and in bullet (blitz: F = 54.77,
  p = 1.8e-24; t = -10.23, p = 7.2e-25; bullet: F = 21.64, p = 4.1e-10; t = -5.18,
  p = 1.1e-07).
- Software: Python 3.13.14; duckdb 2.0.0, pandas 3.1.0, numpy 2.5.4, scipy 1.18.1,
  statsmodels 0.15.0 (as in `requirements.txt`).
- Raw data: Hugging Face `Lichess/standard-chess-games`, revision
  `de4e636eddf568a9394cc01fb0b9e1da04a6babf` (checked on 21 Dec 2026: newest version, last
  change of the data set 16 Oct 2025, of the May files 11 Jun 2025; stored in
  `daten/spalten/2025-05/REVISION.txt`)
- Checks of the build: games not exactly twice 0, duplicate games 0, games against oneself
  0, games without the opponent's row 0 (both data sets); previous game with the same start
  time: 7 in the whole data set, 0 in the main sample (blitz and bullet).
