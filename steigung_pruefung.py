"""
Why is the forecast too extreme (slope b < 1)? Checks added 16 Dec 2026 (supervisor).

Simple Mincer-Zarnowitz slope b of S = a + b E on the main sample (as in analyse.py),
for different forecasts and subgroups:
  1. Forecast from the players' AVERAGE rating in the month instead of the current rating.
     If b moves towards 1, noise in the current rating explains part of the flat slope.
     (The average also uses later games, so this is a diagnosis, not a usable forecast.)
  2. Size of the rating changes as a stand-in for the rating deviation (RD), which is not
     in the data: in a game between equal players the change is roughly proportional to the
     player's K factor, which grows with the RD. Games are split into thirds of the larger of
     the two players' last absolute rating changes.
  3. Rating level: thirds of the mean rating of the two players.
  4. Experience: thirds of the player's number of games in the month.

Run:
    python steigung_pruefung.py analysedaten_2025-03.parquet
"""

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm

ORDNER = Path(__file__).resolve().parent


def steigung(d, prognose="e"):
    X = sm.add_constant(d[[prognose]])
    m = sm.OLS(d["s"], X).fit(cov_type="cluster", cov_kwds={"groups": np.column_stack([pd.factorize(d["spieler"])[0], pd.factorize(d["gegner"])[0]])})
    return m.params[prognose], m.bse[prognose], len(d)


def elo(d):
    return 1 / (1 + 10 ** (-d / 400))


def main():
    pfad = ORDNER / (sys.argv[1] if len(sys.argv) > 1 else "analysedaten_2025-03.parquet")
    df = duckdb.sql(f"""
        SELECT tempo, spieler, gegner, s, e, e_vorher_wertung, r, r_geg, n_partien,
               r_aenderung_vorher_geg
        FROM read_parquet('{pfad.as_posix()}')
        WHERE turnier_spieler = 0 AND r >= 1000 AND r_geg >= 1000
          AND n_partien_geg >= 50 AND coalesce(vorige_beendet, 1) != 0
          AND coalesce(vorige_beendet_geg, 1) != 0  -- opponent as well (19 Dec 2026)
          AND e_vorher_wertung IS NOT NULL  -- same games as the regressions in analyse.py
          AND r_aenderung_vorher_geg IS NOT NULL  -- opponent's as well (19 Dec 2026)
    """).df()
    # average rating in the month per player (and for the opponent, computed from the opponents'
    # own games where they appear as 'spieler'; otherwise from the games where they are opponents)
    mittel_sp = df.groupby(["spieler", "tempo"])["r"].mean()
    mittel_geg = df.groupby(["gegner", "tempo"])["r_geg"].mean()
    df["r_mittel"] = df.set_index(["spieler", "tempo"]).index.map(mittel_sp)
    idx = df.set_index(["gegner", "tempo"]).index
    df["r_geg_mittel"] = idx.map(mittel_sp.rename_axis(["gegner", "tempo"])).astype(float)
    fehlt = df["r_geg_mittel"].isna()
    df.loc[fehlt, "r_geg_mittel"] = idx[fehlt.to_numpy()].map(mittel_geg)
    df["e_mittel"] = elo(df["r_mittel"] - df["r_geg_mittel"])
    ev = df["e_vorher_wertung"].clip(1e-9, 1 - 1e-9)
    df["aend_sp"] = (df["r"] - (df["r_geg"] + 400 * np.log10(ev / (1 - ev)))).abs()
    df["aend_max"] = np.maximum(df["aend_sp"], df["r_aenderung_vorher_geg"].abs())
    df["niveau"] = (df["r"] + df["r_geg"]) / 2

    zeilen = []
    for tempo, d in df.groupby("tempo"):
        def neu(gruppe, teil, dd, prognose="e"):
            b, se, n = steigung(dd, prognose)
            zeilen.append({"Time control": tempo, "Check": gruppe, "Group": teil,
                           "Games": n, "b": b, "SE": se})
        neu("forecast", "current rating", d)
        neu("forecast", "lagged rating", d, "e_vorher_wertung")
        neu("forecast", "average rating in month", d, "e_mittel")
        for spalte, name in [("aend_max", "size of rating change (RD stand-in)"),
                             ("niveau", "rating level"), ("n_partien", "games in month")]:
            dd = d.dropna(subset=[spalte])
            # thirds by rank (the rating changes take only a few integer values)
            q = pd.qcut(dd[spalte].rank(method="first"), 3, labels=False)
            grenzen = dd.groupby(q)[spalte].agg(["min", "max"])
            for teil, g in dd.groupby(q, observed=True):
                neu(name, f"{grenzen.loc[teil, 'min']:.0f} to {grenzen.loc[teil, 'max']:.0f}", g)
    t = pd.DataFrame(zeilen)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
