"""
Step 1: build the analysis data set for a WHOLE month.

Procedure:
  a) For every part file of the month only the required columns (without the moves) are
     read from Hugging Face and stored as a small file in the folder "daten/spalten/YYYY-MM".
     If the download breaks off: just start again, finished parts are skipped.
  b) The analysis data set is built from all parts:
     - normal rated bullet and blitz games only ('Rated Blitz game', 'Rated Bullet game'),
       without UltraBullet (own rating) and without BOTs; only games between two players
       who played no arena tournament or Swiss game in the time control during the month
     - active players: at least MIN_GAMES games in the month (per time control)
     - per game: result, forecast, ratings, result of the previous game etc.; the previous
       game must be known for the player AND the opponent, and for the player it must have
       started at most 30 minutes (1800 seconds) before the current game
     - random sample of the active players (STICHPROBE_PROZENT), so that the analysis
       runs on a laptop
     Result: analysedaten_YYYY-MM.parquet

Run (set the token first: $env:HF_TOKEN = "hf_..."):
    python daten_vorbereiten.py 2025 3            # all of March 2025, at least 50 games
    python daten_vorbereiten.py 2025 3 50 10      # ... at least 50 games, 10 % of the players
    python daten_vorbereiten.py 2025 3 --nur-bauen  # only rebuild the data set (parts already downloaded)
    python daten_vorbereiten.py 2025 5 --nur-laden  # only download the parts, do not build the data set
    python daten_vorbereiten.py 2025 5 50 10 20 --revision de4e636eddf568a9394cc01fb0b9e1da04a6babf  # fixed version of the data
    python daten_vorbereiten.py 2025 4 50 10 10   # April 2025: another 10 % of the players (groups 10-19)
    python daten_vorbereiten.py 2025 3 --nur-bauen --alle-pausen  # without the 30-minute limit
"""

import os
import sys
import time
from pathlib import Path

import duckdb
from huggingface_hub import HfApi

NUR_BAUEN = "--nur-bauen" in sys.argv          # only step b), without download and without token
NUR_LADEN = "--nur-laden" in sys.argv          # only step a), download without building (added 19 Dec 2026)
# Added 16 Dec 2026 (supervisor: time since the previous game): keep games after ANY pause, not
# only after at most 30 minutes, and write them to a separate file. The main data set and the
# main analysis are unchanged; analyse.py restricts the main sample by pause_min itself.
ALLE_PAUSEN = "--alle-pausen" in sys.argv
# Optional (added 21 Dec 2026, reproducibility): '--revision <commit>' downloads the parts of a
# fixed version of the Hugging Face data set instead of the newest one. The thesis used the
# revision de4e636eddf568a9394cc01fb0b9e1da04a6babf (see README). Without the option the
# newest version is used, as before.
REVISION = None
if "--revision" in sys.argv:
    _i = sys.argv.index("--revision")
    REVISION = sys.argv[_i + 1]
    del sys.argv[_i:_i + 2]
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
YEAR = int(ARGS[0]) if len(ARGS) > 0 else 2025
MONTH = int(ARGS[1]) if len(ARGS) > 1 else 3
MIN_GAMES = int(ARGS[2]) if len(ARGS) > 2 else 50
STICHPROBE_PROZENT = int(ARGS[3]) if len(ARGS) > 3 else 10
# The players are assigned to 100 groups (0-99) by a hash. The sample consists of the
# groups STICHPROBE_START to STICHPROBE_START + STICHPROBE_PROZENT - 1.
# March 2025 (exploration): start 0, i.e. groups 0-9.
# April 2025 (confirmation): start 10, i.e. groups 10-19 -> DIFFERENT players than in March.
STICHPROBE_START = int(ARGS[4]) if len(ARGS) > 4 else 0
MAX_PAUSE_MIN = 30  # the previous game only counts if it started at most 30 minutes earlier
# Multi-game tilt (exploratory): number of games BEFORE the previous game that are averaged
# (games t-2 ... t-(SERIE+1)); all games of the sequence must lie in one session.
SERIE = 5

REPO = "Lichess/standard-chess-games"
ORDNER = Path(__file__).resolve().parent
MONAT = f"{YEAR}-{MONTH:02d}"
SPALTEN_DIR = ORDNER / "daten" / "spalten" / MONAT
# folder for large intermediate results; can be changed with the environment variable DUCKDB_TMP
TMP_DIR = Path(os.environ.get("DUCKDB_TMP", ORDNER / "daten" / "tmp"))
OUT = ORDNER / (f"analysedaten_{MONAT}_alle_pausen.parquet" if ALLE_PAUSEN else f"analysedaten_{MONAT}.parquet")

SPALTEN = ("Site, White, Black, Result, WhiteElo, BlackElo, WhiteRatingDiff, BlackRatingDiff, "
           "UTCDate, UTCTime, Event, WhiteTitle, BlackTitle")


def pfad(p):
    return str(p).replace("\\", "/")


def verbindung():
    con = duckdb.connect()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    con.sql(f"SET temp_directory = '{pfad(TMP_DIR)}'")  # large intermediate results go to disk
    return con


def quelle(name):
    rev = f"@{REVISION}" if REVISION else ""
    return f"hf://datasets/{REPO}{rev}/{name}"


def lade_spalten():
    """Reads only the required columns of each part file and stores them locally (resumable)."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit('Kein Token gefunden. Bitte zuerst eingeben:  $env:HF_TOKEN = "hf_..."')
    prefix = f"data/year={YEAR}/month={MONTH:02d}/"
    api = HfApi()
    alle = api.list_repo_files(REPO, repo_type="dataset", revision=REVISION)
    # record the version of the data set that was used (added 21 Dec 2026)
    sha = api.dataset_info(REPO, revision=REVISION).sha
    print(f"{MONAT}: Version des Datensatzes (Revision) {sha}")
    teile = sorted(f for f in alle if f.startswith(prefix) and f.endswith(".parquet"))
    if not teile:
        sys.exit(f"Keine Dateien fuer {MONAT} gefunden.")
    SPALTEN_DIR.mkdir(parents=True, exist_ok=True)
    (SPALTEN_DIR / "REVISION.txt").write_text(f"{REPO}@{sha}\n", encoding="utf-8")

    con = verbindung()
    con.sql("INSTALL httpfs; LOAD httpfs;")
    con.sql(f"CREATE SECRET hf_token (TYPE huggingface, TOKEN '{token}')")

    print(f"{MONAT}: {len(teile)} Teildateien. Lade nur die noetigen Spalten ...")
    for i, name in enumerate(teile, 1):
        ziel = SPALTEN_DIR / Path(name).name
        if ziel.exists():
            continue  # already done
        for versuch in range(1, 6):
            try:
                tmp = ziel.with_suffix(".tmp")
                con.sql(f"""
                    COPY (SELECT {SPALTEN} FROM read_parquet('{quelle(name)}')
                          WHERE Event ILIKE '%Bullet%' OR Event ILIKE '%Blitz%')
                    TO '{pfad(tmp)}' (FORMAT parquet)
                """)
                tmp.rename(ziel)
                break
            except Exception as fehler:  # e.g. 429 Too Many Requests
                warte = 60 * versuch
                print(f"  Fehler bei {Path(name).name} (Versuch {versuch}): {str(fehler)[:120]}")
                print(f"  Warte {warte} Sekunden ...")
                time.sleep(warte)
        else:
            sys.exit("Zu viele Fehler. Bitte spaeter erneut starten, fertige Teile bleiben erhalten.")
        print(f"  {i}/{len(teile)} fertig")
    return [SPALTEN_DIR / Path(n).name for n in teile]


def baue_datensatz(dateien):
    con = verbindung()
    liste = ", ".join(f"'{pfad(p)}'" for p in dateien)
    print("\nBaue den Analysedatensatz (kann einige Minuten dauern) ...")

    con.sql(f"""
        CREATE TABLE games AS
        SELECT Site AS partie, White, Black, Result, WhiteElo, BlackElo,
               WhiteRatingDiff, BlackRatingDiff,
               UTCDate + UTCTime AS zeit,
               CASE WHEN Event ILIKE '%Bullet%' THEN 'Bullet' ELSE 'Blitz' END AS tempo,
               -- normal rated game (no arena tournament, no Swiss); changed 30 Nov 2026
               CASE WHEN Event IN ('Rated Blitz game', 'Rated Bullet game') THEN 1 ELSE 0 END AS normal,
               -- rated (normal or arena); Swiss events do not start with 'Rated'
               CASE WHEN Event ILIKE 'Rated%' THEN 1 ELSE 0 END AS gewertet
        FROM read_parquet([{liste}])
        -- tournament (arena) and Swiss games are read as well, but ONLY to find the players
        -- who played them (they are removed below) and for the opponents' previous game
        WHERE (Event ILIKE 'Rated%' OR Event ILIKE '%swiss%')
          -- UltraBullet has its OWN rating on Lichess and does not belong to bullet
          -- (the download filter '%Bullet%' also matches it; corrected on 13 Nov 2026)
          AND Event NOT ILIKE '%UltraBullet%'
          AND Result IN ('1-0', '0-1', '1/2-1/2')
          AND coalesce(WhiteTitle, '') <> 'BOT' AND coalesce(BlackTitle, '') <> 'BOT'
    """)

    # Every game from the perspective of both players
    con.sql("""
        CREATE TABLE lang AS
        SELECT partie, tempo, zeit, 'weiss' AS farbe,
               White AS spieler, Black AS gegner, WhiteElo AS r, BlackElo AS r_geg,
               CASE Result WHEN '1-0' THEN 1.0 WHEN '0-1' THEN 0.0 ELSE 0.5 END AS s,
               WhiteRatingDiff AS r_aenderung, normal, gewertet
        FROM games
        UNION ALL
        SELECT partie, tempo, zeit, 'schwarz',
               Black, White, BlackElo, WhiteElo,
               CASE Result WHEN '0-1' THEN 1.0 WHEN '1-0' THEN 0.0 ELSE 0.5 END,
               BlackRatingDiff, normal, gewertet
        FROM games
    """)
    con.sql("DROP TABLE games")

    # Previous game of every player and number of games in the month (per time control).
    # Added 30 Nov 2026 (multi-game tilt, exploratory): the games t-2 ... t-(SERIE+1) before
    # the current game t. These columns are only ADDED; the existing columns are unchanged.
    #   punkte_serie: mean score in games t-2 ... t-(SERIE+1)
    #   n_serie:      number of these games that exist
    #   max_pause_serie: longest pause (minutes) between consecutive games from t-(SERIE+1) to t
    #   r_vor_serie:  own rating before game t-(SERIE+1), i.e. before the whole sequence
    con.sql(f"""
        CREATE TABLE seq AS
        SELECT *,
               LAG(s)           OVER w AS s_vorher,
               LAG(zeit)        OVER w AS zeit_vorher,
               LAG(r_aenderung) OVER w AS r_aenderung_vorher,
               LAG(r)           OVER w AS r_vorher,
               LAG(gegner)      OVER w AS gegner_vorher,
               -- number of RATED games (normal and arena) in the time control in the month;
               -- since 20 Dec 2026 without Swiss games (before: COUNT(*), i.e. Swiss games were
               -- counted as well; this only affected the robustness row with tournament
               -- players, since the main sample has no players with arena or Swiss games)
               SUM(gewertet) OVER (PARTITION BY spieler, tempo) AS n_partien,
               SUM(1 - normal) OVER (PARTITION BY spieler, tempo) AS n_turnier,
               AVG(s)   OVER (w ROWS BETWEEN {SERIE + 1} PRECEDING AND 2 PRECEDING) AS punkte_serie,
               COUNT(s) OVER (w ROWS BETWEEN {SERIE + 1} PRECEDING AND 2 PRECEDING) AS n_serie,
               MAX(pause) OVER (w ROWS BETWEEN {SERIE} PRECEDING AND CURRENT ROW) AS max_pause_serie,
               LAG(r, {SERIE + 1}) OVER w AS r_vor_serie
        FROM (SELECT *,
                     -- pause in whole minutes, rounded UP from the exact number of seconds
                     -- (changed 19 Dec 2026; before: number of minute boundaries, so that '<= 30'
                     -- could mean up to 30:59), i.e. pause <= 30 means at most 1800 seconds
                     CAST(ceil(date_diff('second', LAG(zeit) OVER (PARTITION BY spieler, tempo ORDER BY zeit, partie), zeit) / 60.0) AS INTEGER) AS pause
              FROM lang)
        -- 'partie' breaks ties: a player can have two games with the same start time;
        -- without it the order (and so the previous game) could differ between runs
        WINDOW w AS (PARTITION BY spieler, tempo ORDER BY zeit, partie)
    """)
    # Check (added 20 Dec 2026, peer review): every game must appear exactly twice in 'lang'
    # (once per player); otherwise the opponent's row could be missing or duplicated
    n_falsch = con.sql("SELECT COUNT(*) FROM (SELECT partie FROM lang GROUP BY partie "
                       "HAVING COUNT(*) <> 2)").fetchall()[0][0]
    print(f"Kontrolle: Partien, die nicht genau zweimal vorkommen: {n_falsch:,}")
    con.sql("DROP TABLE lang")

    con.sql(f"""
        CREATE TABLE auswertung AS
        SELECT a.partie, a.spieler, a.tempo, a.farbe, a.zeit, a.n_partien,
               a.r, a.r_geg, a.s,
               1.0 / (1 + power(10, -(a.r - a.r_geg) / 400.0)) AS e,
               -- adjusted forecast: own rating BEFORE the previous game
               1.0 / (1 + power(10, -((a.r - a.r_aenderung_vorher) - a.r_geg) / 400.0)) AS e_vorher_wertung,
               CASE WHEN a.s_vorher = 0   THEN 1 ELSE 0 END AS niederlage_vorher,
               CASE WHEN a.s_vorher = 0.5 THEN 1 ELSE 0 END AS remis_vorher,
               CASE WHEN g.s_vorher = 0   THEN 1 ELSE 0 END AS gegner_niederlage_vorher,
               -- whole minutes rounded up (19 Dec 2026): pause_min <= 5 means at most 300 seconds
               CAST(ceil(date_diff('second', a.zeit_vorher, a.zeit) / 60.0) AS INTEGER) AS pause_min,
               -- 1 if the previous game was against the same opponent (rematch); added 19 Dec
               -- 2026, only for a robustness row in analyse.py. Symmetric since 20 Dec 2026: also
               -- 1 if the OPPONENT's previous game was against the player (the player may have
               -- played someone else in between)
               CASE WHEN a.gegner_vorher = a.gegner OR g.gegner_vorher = a.spieler
                    THEN 1 ELSE 0 END AS revanche,
               CASE WHEN a.farbe = 'weiss' THEN 1 ELSE 0 END AS weiss,
               -- multi-game tilt (exploratory, added 30 Nov 2026)
               a.punkte_serie,
               CASE WHEN a.n_serie = {SERIE} AND a.max_pause_serie <= {MAX_PAUSE_MIN}
                    THEN 1 ELSE 0 END AS serie_ok,
               1.0 / (1 + power(10, -(a.r_vor_serie - a.r_geg) / 400.0)) AS e_vor_serie,
               -- 1 if the previous game had already ended when the current game started
               -- (added 3 Dec 2026): Lichess updates the rating only after a game has ended, so
               -- the current rating must equal the rating before the previous game plus its
               -- rating change. If not (e.g. overlapping games), the previous result may not
               -- have been known at the start; analyse.py drops these games.
               -- NULL if the rating change of the previous game is unknown (cannot be checked)
               CASE WHEN a.r_aenderung_vorher IS NULL OR a.r_vorher IS NULL THEN NULL
                    WHEN a.r = a.r_vorher + a.r_aenderung_vorher THEN 1 ELSE 0 END AS vorige_beendet,
               -- the same check for the OPPONENT (added 19 Dec 2026, filters symmetric): 1 if the
               -- opponent's previous game had ended when the current game started, so that the
               -- opponent's previous result (variable d) was known; NULL if it cannot be checked
               CASE WHEN g.r_aenderung_vorher IS NULL OR g.r_vorher IS NULL THEN NULL
                    WHEN g.r = g.r_vorher + g.r_aenderung_vorher THEN 1 ELSE 0 END AS vorige_beendet_geg,
               -- 1 if the player or the opponent played a tournament or Swiss game in this time
               -- control during the month; analyse.py uses only games with 0 (main sample) and
               -- all rated games for the robustness row (added 30 Nov 2026)
               CASE WHEN a.n_turnier = 0 AND coalesce(g.n_turnier, 1) = 0 THEN 0 ELSE 1 END
                    AS turnier_spieler,
               -- opponent's activity and rating change before this game (added 4 Dec 2026), so
               -- that analyse.py can apply the >= 50 games filter and the robustness row
               -- "rating change <= 15" to both players
               g.n_partien AS n_partien_geg,
               g.r_aenderung_vorher AS r_aenderung_vorher_geg,
               -- opponent's account name (added 4 Dec 2026), only for the robustness check
               -- with standard errors clustered by player AND opponent
               a.gegner
        FROM seq a
        LEFT JOIN seq g ON g.partie = a.partie AND g.spieler = a.gegner
        WHERE a.n_partien >= {MIN_GAMES}
          -- the current game must be rated (normal or arena). The main sample keeps only
          -- games between two players without any tournament or Swiss game in this time
          -- control in the month (turnier_spieler = 0, decided 30 Nov 2026); this is done in
          -- analyse.py so that the robustness check can include these players
          AND a.gewertet = 1
          AND a.s_vorher IS NOT NULL
          -- the opponent's previous game must be known as well (added 19 Dec 2026, filters
          -- symmetric): otherwise 'opponent lost the previous game' would be coded 0 although
          -- the opponent's previous result is unknown (e.g. the opponent's first game of the month)
          AND g.s_vorher IS NOT NULL
          AND ({1 if ALLE_PAUSEN else 0} = 1 OR date_diff('second', a.zeit_vorher, a.zeit) <= {MAX_PAUSE_MIN * 60})
          -- every game only once: White or Black chosen at random (reproducibly)
          AND ((hash(a.partie) % 2 = 0) = (a.farbe = 'weiss'))
          -- random sample of the players (reproducible)
          AND hash(a.spieler || 'stichprobe') % 100 >= {STICHPROBE_START}
          AND hash(a.spieler || 'stichprobe') % 100 < {STICHPROBE_START + STICHPROBE_PROZENT}
    """)

    # Checks (added 20 Dec 2026, peer review); they only print, they do not change the data.
    # Expected: 0 in every line (the analysis drops games without an opponent match through
    # the opponent filters; games with the same start time as the previous game are checked
    # again for the main sample in analyse.py)
    k = con.sql("""
        SELECT COUNT(*) - COUNT(DISTINCT partie)               AS doppelte_partien,
               SUM(CASE WHEN spieler = gegner THEN 1 ELSE 0 END) AS gegen_sich_selbst,
               SUM(CASE WHEN n_partien_geg IS NULL THEN 1 ELSE 0 END) AS ohne_gegnerzeile,
               SUM(CASE WHEN pause_min = 0 THEN 1 ELSE 0 END)   AS gleiche_startzeit
        FROM auswertung""").df().iloc[0]
    print("Kontrolle: " + ", ".join(f"{name} = {int(wert):,}" for name, wert in k.items()))
    con.sql(f"COPY auswertung TO '{pfad(OUT)}' (FORMAT parquet)")
    n = con.sql("SELECT COUNT(*) FROM auswertung").fetchall()[0][0]
    print(f"\nFertig: {n:,} Partien gespeichert in {OUT.name}")
    print(con.sql("""
        SELECT tempo, COUNT(*) AS partien, COUNT(DISTINCT spieler) AS spieler,
               MIN(zeit)::VARCHAR AS von, MAX(zeit)::VARCHAR AS bis
        FROM auswertung GROUP BY 1 ORDER BY 1
    """).df().to_string(index=False))


if __name__ == "__main__":
    if NUR_LADEN:
        teile = lade_spalten()
        print(f"{MONAT}: {len(teile)} Teile heruntergeladen. Datensatz NICHT gebaut (--nur-laden).")
    elif NUR_BAUEN:
        dateien = sorted(SPALTEN_DIR.glob("*.parquet"))
        if not dateien:
            sys.exit(f"Keine heruntergeladenen Teile in {SPALTEN_DIR}.")
        print(f"{MONAT}: baue nur den Datensatz aus {len(dateien)} vorhandenen Teilen.")
        baue_datensatz(dateien)
    else:
        baue_datensatz(lade_spalten())
