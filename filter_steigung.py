"""
Is the flat slope caused by our filters? Check added 17 Dec 2026 (exploration month only).

Slope b of the simple Mincer-Zarnowitz regression S = a + b E (OLS slope, no standard errors;
the samples have millions of games) for
  A) ALL normal rated blitz and bullet games of the month (only BOTs removed), from the
     downloaded columns of step 1 (daten/spalten/YYYY-MM), seen from White;
  B) as A, with both ratings >= 1000, and with a rating difference of at most 300;
  C) - G) the analysis data set, adding the filters of the main sample one at a time;
  H) the main filters without the 30-minute limit (file from step 6), if it exists.
If b is about the same in A and in the main sample, the flat slope is a property of all
Lichess games and not a result of the filters.

Run (from the folder with the data):
    python filter_steigung.py analysedaten_2025-03.parquet
"""

import re
import sys
from pathlib import Path

import duckdb

ORDNER = Path(__file__).resolve().parent

E_ROH = "1.0 / (1 + power(10, -(WhiteElo - BlackElo) / 400.0))"
S_ROH = "CASE Result WHEN '1-0' THEN 1.0 WHEN '0-1' THEN 0.0 ELSE 0.5 END"
TEMPO_ROH = "CASE WHEN Event ILIKE '%Bullet%' THEN 'Bullet' ELSE 'Blitz' END"
# same definition of a normal rated game as in daten_vorbereiten.py (UltraBullet has
# different event names and is therefore not included)
GRUND_ROH = """Event IN ('Rated Blitz game', 'Rated Bullet game')
               AND Result IN ('1-0', '0-1', '1/2-1/2')
               AND coalesce(WhiteTitle, '') <> 'BOT' AND coalesce(BlackTitle, '') <> 'BOT'"""

# filters of the main sample, added one at a time (as in analyse.py)
SCHRITTE = [
    ("C) analysis data set without the analysis filters "
     "(player >= 50 games, pause <= 30 min, 10 % of the players)", []),
    ("D) + opponent >= 50 games", ["n_partien_geg >= 50"]),
    ("E) + no tournament players", ["turnier_spieler = 0"]),
    ("F) + both ratings >= 1000", ["r >= 1000", "r_geg >= 1000"]),
    ("G) + previous game finished, lagged rating known (= main sample)",
     ["coalesce(vorige_beendet, 1) != 0", "coalesce(vorige_beendet_geg, 1) != 0",
      "e_vorher_wertung IS NOT NULL", "r_aenderung_vorher_geg IS NOT NULL"]),
]


def zeige(con, titel, sql):
    print(f"\n{titel}")
    print(con.sql(sql).df().to_string(index=False))


def main():
    pfad = ORDNER / (sys.argv[1] if len(sys.argv) > 1 else "analysedaten_2025-03.parquet")
    monat = re.search(r"\d{4}-\d{2}", pfad.name).group(0)
    roh_ordner = pfad.parent / "daten" / "spalten" / monat
    con = duckdb.connect()

    if any(roh_ordner.glob("*.parquet")):
        roh = f"read_parquet('{(roh_ordner / '*.parquet').as_posix()}')"
        zeige(con, "A) all normal rated games (without BOTs), seen from White", f"""
            SELECT {TEMPO_ROH} AS tempo, count(*) AS games,
                   round(regr_slope({S_ROH}, {E_ROH}), 3) AS b,
                   round(stddev(WhiteElo)) AS sd_rating,
                   round(stddev(WhiteElo - BlackElo)) AS sd_difference
            FROM {roh} WHERE {GRUND_ROH} GROUP BY 1 ORDER BY 1""")
        for titel, bedingung in [("B) as A, both ratings >= 1000", "WhiteElo >= 1000 AND BlackElo >= 1000"),
                                 ("B2) as A, rating difference <= 300", "abs(WhiteElo - BlackElo) <= 300")]:
            zeige(con, titel, f"""
                SELECT {TEMPO_ROH} AS tempo, count(*) AS games,
                       round(regr_slope({S_ROH}, {E_ROH}), 3) AS b
                FROM {roh} WHERE {GRUND_ROH} AND {bedingung} GROUP BY 1 ORDER BY 1""")
    else:
        print(f"No downloaded parts in {roh_ordner}: rows A and B are skipped.")

    bedingungen = []
    for titel, neu in SCHRITTE:
        bedingungen += neu
        wo = " AND ".join(bedingungen) or "TRUE"
        zeige(con, titel, f"""
            SELECT tempo, count(*) AS games, round(regr_slope(s, e), 3) AS b
            FROM read_parquet('{pfad.as_posix()}') WHERE {wo} GROUP BY 1 ORDER BY 1""")

    pausen = pfad.with_name(pfad.stem + "_alle_pausen.parquet")
    if pausen.exists():
        zeige(con, "H) main filters, but any pause (file from step 6)", f"""
            SELECT tempo, count(*) AS games, round(regr_slope(s, e), 3) AS b
            FROM read_parquet('{pausen.as_posix()}') WHERE {" AND ".join(bedingungen)}
            GROUP BY 1 ORDER BY 1""")


if __name__ == "__main__":
    main()
