"""
Additional numbers in the appendices that the other scripts do not print
(added 27 Dec 2026, after the confirmation run; not part of the frozen code and of the tests).

  1. Appendix A: median number of games per player in the main sample (May 2025).
  2. Appendix B: share of games with a rating difference of at most 100 points (March 2025).
  3. Appendix B: coefficient of a loss in the previous game with the Elo constant 400 and with
     the re-estimated constant (March 2025; current rating, same regression as in analyse.py).

Same main sample as in analyse.py. The constant is estimated with the functions of
konstante_abbildung.py. The numbers are only printed; no file is written.

Run:
    python zusatz_zahlen.py analysedaten_2025-03.parquet analysedaten_2025-05.parquet
"""

import sys
from pathlib import Path

import duckdb
import numpy as np

from konstante_abbildung import MIN_PARTIEN, MIN_WERTUNG, brier, minimiere, prognose

ORDNER = Path(__file__).resolve().parent
FILTER = f"""turnier_spieler = 0 AND r >= {MIN_WERTUNG} AND r_geg >= {MIN_WERTUNG}
    AND n_partien_geg >= {MIN_PARTIEN} AND coalesce(vorige_beendet, 1) != 0
    AND coalesce(vorige_beendet_geg, 1) != 0 AND e_vorher_wertung IS NOT NULL
    AND r_aenderung_vorher_geg IS NOT NULL"""


def main():
    maerz = ORDNER / (sys.argv[1] if len(sys.argv) > 1 else "analysedaten_2025-03.parquet")
    mai = ORDNER / (sys.argv[2] if len(sys.argv) > 2 else "analysedaten_2025-05.parquet")

    print(f"=== 1. Games per player, main sample ({mai.stem}) ===")
    print(duckdb.sql(f"""
        SELECT tempo, COUNT(*) AS players, SUM(n) AS games, MEDIAN(n) AS median_games
        FROM (SELECT tempo, spieler, COUNT(*) AS n FROM read_parquet('{mai.as_posix()}')
              WHERE {FILTER} GROUP BY 1, 2)
        GROUP BY 1 ORDER BY 1""").df().to_string(index=False))

    df = duckdb.sql(f"""
        SELECT tempo, CAST(s AS DOUBLE) AS s, CAST(r - r_geg AS DOUBLE) AS d,
               niederlage_vorher, remis_vorher, gegner_niederlage_vorher, weiss
        FROM read_parquet('{maerz.as_posix()}') WHERE {FILTER}""").df()
    print(f"\n=== 2. and 3. ({maerz.stem}) ===")
    for tempo, g in df.groupby("tempo"):
        d, s = g["d"].to_numpy(), g["s"].to_numpy()
        print(f"{tempo}: {len(g):,} games, {100 * np.mean(np.abs(d) <= 100):.1f} % with a "
              "rating difference of at most 100 points")
        kontrollen = g[["niederlage_vorher", "remis_vorher", "gegner_niederlage_vorher",
                        "weiss"]].to_numpy(dtype=float)
        for c in (400.0, minimiere(lambda k: brier(d, s, k))):
            X = np.column_stack([np.ones(len(g)), prognose(d, c), kontrollen])
            koef = np.linalg.lstsq(X, s, rcond=None)[0]
            print(f"  constant {c:.0f}: coefficient of a loss = {koef[2]:.4f}")


if __name__ == "__main__":
    main()
