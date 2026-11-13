"""
Abbildung: Zeit zwischen aufeinanderfolgenden Partien und Laenge der Sessions.

Idee nach Gee et al. (2026), Figure 2, mit den eigenen Daten (Maerz 2025).

Datengrundlage:
  - Rohspalten aus daten_vorbereiten.py (Ordner daten/spalten/2025-03)
  - Spielerstichprobe aus analysedaten_2025-03.parquet (gleiche Spieler wie in der Analyse)

Definitionen (wie in der Analyse):
  - nur gewertete Bullet- und Blitzpartien (ohne UltraBullet), ohne BOTs
  - Abstand = Zeit zwischen dem Start der vorigen und dem Start der aktuellen Partie
    desselben Spielers im selben Tempo
  - Session = Folge von Partien mit hoechstens 30 Minuten Abstand

Starten (im Ordner Bachelorarbeit):
    python sessions_abbildung.py
Ergebnis: figures/sessions.pdf und Kennzahlen in der Konsole
"""

import sys
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATEN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else DATEN / "figures" / "sessions.pdf"
SPALTEN = DATEN / "daten" / "spalten" / "2025-03" / "*.parquet"
ANALYSE = DATEN / "analysedaten_2025-03.parquet"
MAX_PAUSE_MIN = 30


def pfad(p):
    return str(p).replace("\\", "/")


con = duckdb.connect()
con.sql(f"""
    CREATE TABLE spieler AS
    SELECT DISTINCT spieler, tempo FROM read_parquet('{pfad(ANALYSE)}')
""")
con.sql(f"""
    CREATE TABLE lang AS
    WITH g AS (
        SELECT White, Black, UTCDate + UTCTime AS zeit,
               CASE WHEN Event ILIKE '%Bullet%' THEN 'Bullet' ELSE 'Blitz' END AS tempo
        FROM read_parquet('{pfad(SPALTEN)}')
        WHERE Event ILIKE 'Rated%'
          AND Event NOT ILIKE '%UltraBullet%'   -- eigene Wertung, wie in daten_vorbereiten.py
          AND Result IN ('1-0', '0-1', '1/2-1/2')
          AND coalesce(WhiteTitle, '') <> 'BOT' AND coalesce(BlackTitle, '') <> 'BOT'
    )
    SELECT White AS spieler, tempo, zeit FROM g
    UNION ALL
    SELECT Black, tempo, zeit FROM g
""")
con.sql("""
    CREATE TABLE abstaende AS
    SELECT l.spieler, l.tempo, l.zeit,
           date_diff('second', LAG(l.zeit) OVER w, l.zeit) AS abstand_s
    FROM lang l JOIN spieler s USING (spieler, tempo)
    WINDOW w AS (PARTITION BY l.spieler, l.tempo ORDER BY l.zeit)
""")
con.sql(f"""
    CREATE TABLE sessions AS
    WITH m AS (
        SELECT *, CASE WHEN abstand_s IS NULL OR abstand_s > {MAX_PAUSE_MIN * 60}
                       THEN 1 ELSE 0 END AS neu
        FROM abstaende
    ), n AS (
        SELECT *, SUM(neu) OVER (PARTITION BY spieler, tempo ORDER BY zeit) AS session_nr
        FROM m
    )
    SELECT spieler, tempo, session_nr, COUNT(*) AS partien
    FROM n GROUP BY 1, 2, 3
""")

print("Kennzahlen (Spieler der Analysestichprobe, alle ihre Partien im Maerz 2025):")
print(con.sql(f"""
    SELECT tempo,
           COUNT(*) AS abstaende,
           ROUND(100 * AVG(CASE WHEN abstand_s <= 300 THEN 1 ELSE 0 END), 1) AS proz_bis_5min,
           ROUND(100 * AVG(CASE WHEN abstand_s <= {MAX_PAUSE_MIN * 60} THEN 1 ELSE 0 END), 1)
               AS proz_bis_30min,
           MEDIAN(abstand_s) AS median_s
    FROM abstaende WHERE abstand_s IS NOT NULL GROUP BY 1 ORDER BY 1
""").df().to_string(index=False))
print(con.sql("""
    SELECT tempo, COUNT(*) AS sessions, MEDIAN(partien) AS median_partien,
           ROUND(AVG(partien), 1) AS mittel_partien,
           ROUND(100 * AVG(CASE WHEN partien > 1 THEN 1 ELSE 0 END), 1) AS proz_mehr_als_1,
           ROUND(100 * AVG(CASE WHEN partien > 10 THEN 1 ELSE 0 END), 1) AS proz_mehr_als_10,
           MAX(partien) AS max_partien
    FROM sessions GROUP BY 1 ORDER BY 1
""").df().to_string(index=False))

# ---------------- Abbildung ----------------
plt.rcParams.update({"font.size": 9, "font.family": "serif"})
fig, ax = plt.subplots(2, 2, figsize=(6.3, 4.6))
for spalte, tempo in enumerate(["Blitz", "Bullet"]):
    a = con.sql(f"SELECT abstand_s FROM abstaende WHERE tempo = '{tempo}' "
                "AND abstand_s > 0").fetchnumpy()["abstand_s"].astype(float)
    bins = np.logspace(np.log10(10), np.log10(31 * 24 * 3600), 45)
    ax[0, spalte].hist(a, bins=bins, color="0.3")
    ax[0, spalte].set_xscale("log")
    ax[0, spalte].axvline(MAX_PAUSE_MIN * 60, color="#c0392b", lw=1)
    ax[0, spalte].set_xticks([60, 3600, 3600 * 24])
    ax[0, spalte].set_xticklabels(["1 min", "1 hour", "1 day"])
    ax[0, spalte].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[0, spalte].set_title(tempo)
    ax[0, spalte].set_xlabel("Time between game starts (log scale)")

    p = con.sql(f"SELECT partien FROM sessions WHERE tempo = '{tempo}'"
                ).fetchnumpy()["partien"].astype(float)
    # Klassengrenzen auf halben Zahlen, damit jede Klasse ganze Partienzahlen enthaelt
    bins = np.unique(np.round(np.logspace(0, np.log10(p.max() + 1), 30))) - 0.5
    bins = np.append(bins, p.max() + 0.5)
    ax[1, spalte].hist(p, bins=bins, color="0.3")
    ax[1, spalte].set_xscale("log")
    ax[1, spalte].set_xticks([1, 10, 100])
    ax[1, spalte].set_xticklabels(["1", "10", "100"])
    ax[1, spalte].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[1, spalte].set_xlabel("Games per session (log scale)")

for a_ in ax.flat:
    a_.ticklabel_format(axis="y", style="plain")
    a_.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a_.spines[["top", "right"]].set_visible(False)
ax[0, 0].set_ylabel("Number of games")
ax[1, 0].set_ylabel("Number of sessions")
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
if len(sys.argv) > 3:  # optional: zusaetzliche PNG-Vorschau
    fig.savefig(sys.argv[3], dpi=130)
print(f"\nAbbildung gespeichert: {OUT}")
