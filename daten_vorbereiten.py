"""
Schritt 1: Analysedatensatz fuer einen GANZEN Monat bauen.

Ablauf:
  a) Fuer jede Teildatei des Monats werden nur die benoetigten Spalten (ohne die Zuege)
     von Hugging Face gelesen und als kleine Datei im Ordner "daten/spalten/JJJJ-MM" gespeichert.
     Bricht der Download ab: einfach neu starten, fertige Teile werden uebersprungen.
  b) Aus allen Teilen wird der Analysedatensatz gebaut:
     - nur gewertete Bullet- und Blitzpartien, ohne UltraBullet (eigene Wertung) und ohne BOTs
     - aktive Spieler: mindestens MIN_GAMES Partien im Monat (je Tempo)
     - pro Partie: Ergebnis, Prognose, Wertungen, Ergebnis der vorigen Partie usw.
     - Zufallsstichprobe der aktiven Spieler (STICHPROBE_PROZENT), damit die Analyse
       auf dem Laptop laeuft
     Ergebnis: analysedaten_JJJJ-MM.parquet

Starten (im Ordner Bachelorarbeit, vorher Token setzen: $env:HF_TOKEN = "hf_..."):
    python daten_vorbereiten.py 2025 3            # ganzer Maerz 2025, mind. 50 Partien
    python daten_vorbereiten.py 2025 3 50 10      # ... mind. 50 Partien, 10 % der Spieler
    python daten_vorbereiten.py 2025 3 --nur-bauen  # nur Datensatz neu bauen (Teile schon geladen)
    python daten_vorbereiten.py 2025 4 50 10 10   # April 2025: andere 10 % der Spieler (Gruppen 10-19)
"""

import os
import sys
import time
from pathlib import Path

import duckdb
from huggingface_hub import HfApi

NUR_BAUEN = "--nur-bauen" in sys.argv          # nur Schritt b), ohne Download und ohne Token
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
YEAR = int(ARGS[0]) if len(ARGS) > 0 else 2025
MONTH = int(ARGS[1]) if len(ARGS) > 1 else 3
MIN_GAMES = int(ARGS[2]) if len(ARGS) > 2 else 50
STICHPROBE_PROZENT = int(ARGS[3]) if len(ARGS) > 3 else 10
# Die Spieler werden per Hash in 100 Gruppen (0-99) eingeteilt. Die Stichprobe sind die
# Gruppen STICHPROBE_START bis STICHPROBE_START + STICHPROBE_PROZENT - 1.
# Maerz 2025 (Exploration): Start 0, also Gruppen 0-9.
# April 2025 (Bestaetigung): Start 10, also Gruppen 10-19 -> ANDERE Spieler als im Maerz.
STICHPROBE_START = int(ARGS[4]) if len(ARGS) > 4 else 0
MAX_PAUSE_MIN = 30  # vorige Partie zaehlt nur, wenn sie hoechstens 30 Minuten her ist

REPO = "Lichess/standard-chess-games"
ORDNER = Path(__file__).resolve().parent
MONAT = f"{YEAR}-{MONTH:02d}"
SPALTEN_DIR = ORDNER / "daten" / "spalten" / MONAT
# Ordner fuer grosse Zwischenergebnisse; per Umgebungsvariable DUCKDB_TMP aenderbar
TMP_DIR = Path(os.environ.get("DUCKDB_TMP", ORDNER / "daten" / "tmp"))
OUT = ORDNER / f"analysedaten_{MONAT}.parquet"

SPALTEN = ("Site, White, Black, Result, WhiteElo, BlackElo, WhiteRatingDiff, BlackRatingDiff, "
           "UTCDate, UTCTime, Event, WhiteTitle, BlackTitle")


def pfad(p):
    return str(p).replace("\\", "/")


def verbindung():
    con = duckdb.connect()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    con.sql(f"SET temp_directory = '{pfad(TMP_DIR)}'")  # grosse Zwischenergebnisse auf die Festplatte
    return con


def quelle(name):
    return f"hf://datasets/{REPO}/{name}"


def lade_spalten():
    """Liest je Teildatei nur die noetigen Spalten und speichert sie lokal (fortsetzbar)."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit('Kein Token gefunden. Bitte zuerst eingeben:  $env:HF_TOKEN = "hf_..."')
    prefix = f"data/year={YEAR}/month={MONTH:02d}/"
    alle = HfApi().list_repo_files(REPO, repo_type="dataset")
    teile = sorted(f for f in alle if f.startswith(prefix) and f.endswith(".parquet"))
    if not teile:
        sys.exit(f"Keine Dateien fuer {MONAT} gefunden.")
    SPALTEN_DIR.mkdir(parents=True, exist_ok=True)

    con = verbindung()
    con.sql("INSTALL httpfs; LOAD httpfs;")
    con.sql(f"CREATE SECRET hf_token (TYPE huggingface, TOKEN '{token}')")

    print(f"{MONAT}: {len(teile)} Teildateien. Lade nur die noetigen Spalten ...")
    for i, name in enumerate(teile, 1):
        ziel = SPALTEN_DIR / Path(name).name
        if ziel.exists():
            continue  # schon erledigt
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
            except Exception as fehler:  # z. B. 429 Too Many Requests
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
               CASE WHEN Event ILIKE '%Bullet%' THEN 'Bullet' ELSE 'Blitz' END AS tempo
        FROM read_parquet([{liste}])
        WHERE Event ILIKE 'Rated%'
          -- UltraBullet hat bei Lichess eine EIGENE Wertung und gehoert nicht zu Bullet
          -- (der Download-Filter '%Bullet%' erfasst es mit; korrigiert am 13.11.2026)
          AND Event NOT ILIKE '%UltraBullet%'
          AND Result IN ('1-0', '0-1', '1/2-1/2')
          AND coalesce(WhiteTitle, '') <> 'BOT' AND coalesce(BlackTitle, '') <> 'BOT'
    """)

    # Jede Partie aus Sicht beider Spieler
    con.sql("""
        CREATE TABLE lang AS
        SELECT partie, tempo, zeit, 'weiss' AS farbe,
               White AS spieler, Black AS gegner, WhiteElo AS r, BlackElo AS r_geg,
               CASE Result WHEN '1-0' THEN 1.0 WHEN '0-1' THEN 0.0 ELSE 0.5 END AS s,
               WhiteRatingDiff AS r_aenderung
        FROM games
        UNION ALL
        SELECT partie, tempo, zeit, 'schwarz',
               Black, White, BlackElo, WhiteElo,
               CASE Result WHEN '0-1' THEN 1.0 WHEN '1-0' THEN 0.0 ELSE 0.5 END,
               BlackRatingDiff
        FROM games
    """)
    con.sql("DROP TABLE games")

    # Vorige Partie jedes Spielers und Zahl der Partien im Monat (je Tempo)
    con.sql("""
        CREATE TABLE seq AS
        SELECT *,
               LAG(s)           OVER w AS s_vorher,
               LAG(zeit)        OVER w AS zeit_vorher,
               LAG(r_aenderung) OVER w AS r_aenderung_vorher,
               COUNT(*) OVER (PARTITION BY spieler, tempo) AS n_partien
        FROM lang
        WINDOW w AS (PARTITION BY spieler, tempo ORDER BY zeit)
    """)
    con.sql("DROP TABLE lang")

    con.sql(f"""
        CREATE TABLE auswertung AS
        SELECT a.partie, a.spieler, a.tempo, a.farbe, a.zeit, a.n_partien,
               a.r, a.r_geg, a.s,
               1.0 / (1 + power(10, -(a.r - a.r_geg) / 400.0)) AS e,
               -- bereinigte Prognose: eigene Wertung VOR der vorigen Partie
               1.0 / (1 + power(10, -((a.r - a.r_aenderung_vorher) - a.r_geg) / 400.0)) AS e_vorher_wertung,
               CASE WHEN a.s_vorher = 0   THEN 1 ELSE 0 END AS niederlage_vorher,
               CASE WHEN a.s_vorher = 0.5 THEN 1 ELSE 0 END AS remis_vorher,
               CASE WHEN g.s_vorher = 0   THEN 1 ELSE 0 END AS gegner_niederlage_vorher,
               date_diff('minute', a.zeit_vorher, a.zeit) AS pause_min,
               CASE WHEN a.farbe = 'weiss' THEN 1 ELSE 0 END AS weiss
        FROM seq a
        LEFT JOIN seq g ON g.partie = a.partie AND g.spieler = a.gegner
        WHERE a.n_partien >= {MIN_GAMES}
          AND a.s_vorher IS NOT NULL
          AND date_diff('minute', a.zeit_vorher, a.zeit) <= {MAX_PAUSE_MIN}
          -- jede Partie nur einmal: per Zufall (reproduzierbar) Weiss oder Schwarz
          AND ((hash(a.partie) % 2 = 0) = (a.farbe = 'weiss'))
          -- Zufallsstichprobe der Spieler (reproduzierbar)
          AND hash(a.spieler || 'stichprobe') % 100 >= {STICHPROBE_START}
          AND hash(a.spieler || 'stichprobe') % 100 < {STICHPROBE_START + STICHPROBE_PROZENT}
    """)

    con.sql(f"COPY auswertung TO '{pfad(OUT)}' (FORMAT parquet)")
    n = con.sql("SELECT COUNT(*) FROM auswertung").fetchall()[0][0]
    print(f"\nFertig: {n:,} Partien gespeichert in {OUT.name}")
    print(con.sql("""
        SELECT tempo, COUNT(*) AS partien, COUNT(DISTINCT spieler) AS spieler,
               MIN(zeit)::VARCHAR AS von, MAX(zeit)::VARCHAR AS bis
        FROM auswertung GROUP BY 1 ORDER BY 1
    """).df().to_string(index=False))


if __name__ == "__main__":
    if NUR_BAUEN:
        dateien = sorted(SPALTEN_DIR.glob("*.parquet"))
        if not dateien:
            sys.exit(f"Keine heruntergeladenen Teile in {SPALTEN_DIR}.")
        print(f"{MONAT}: baue nur den Datensatz aus {len(dateien)} vorhandenen Teilen.")
        baue_datensatz(dateien)
    else:
        baue_datensatz(lade_spalten())
