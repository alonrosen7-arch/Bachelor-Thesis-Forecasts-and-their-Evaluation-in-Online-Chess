"""
Addition to Appendix B: the Elo curve against the actual score.

For every 25-point bin of the rating difference D = own rating - opponent rating, the mean
score is plotted together with the Elo formula E = 1 / (1 + 10^(-D/c)) for c = 400 and for
the constant c that minimises the Brier score (as in konstante_abbildung.py).

Same main sample as in analyse.py: no tournament players, both ratings >= 1000, opponent
with at least 50 games in the month, previous game finished before the current one, rating
before the previous game known (the same games as in konstante_abbildung.py).

Run:
    python elo_kurve_abbildung.py analysedaten_2025-03.parquet

Result: figures/<month>/elo_kurve_blitz.pdf, figures/<month>/elo_kurve_bullet.pdf (and .png)
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import duckdb
import numpy as np
from scipy.optimize import minimize_scalar

plt.rcParams["font.family"] = "DejaVu Sans"   # as in the other figures

ORDNER = Path(__file__).resolve().parent
MIN_WERTUNG = 1000
MIN_PARTIEN = 50
GRENZEN = (300, 1000)   # search range for the constant, as in konstante_abbildung.py
BREITE = 25             # width of the rating-difference bins
MIN_BIN = 300           # bins with fewer games are not drawn
D_MAX = 600             # range of the x-axis


def prognose(d, c):
    return 1 / (1 + 10 ** (-d / c))


def main():
    pfad = ORDNER / (sys.argv[1] if len(sys.argv) > 1 else "analysedaten_2025-03.parquet")
    df = duckdb.sql(f"""
        SELECT tempo, CAST(s AS DOUBLE) AS s, r, r_geg
        FROM read_parquet('{pfad.as_posix()}')
        WHERE turnier_spieler = 0 AND r >= {MIN_WERTUNG} AND r_geg >= {MIN_WERTUNG}
          AND n_partien_geg >= {MIN_PARTIEN} AND coalesce(vorige_beendet, 1) != 0
          AND coalesce(vorige_beendet_geg, 1) != 0  -- opponent as well (19 Dec 2026)
          AND e_vorher_wertung IS NOT NULL
          AND r_aenderung_vorher_geg IS NOT NULL  -- opponent's as well (19 Dec 2026)
    """).df()
    df["d"] = df["r"].astype(float) - df["r_geg"].astype(float)
    # output in the repository, in a folder per month (changed 21 Dec 2026, see
    # konstante_abbildung.py); uebernehmen.py copies the files into the thesis
    FIG = ORDNER / "figures" / pfad.stem.replace("analysedaten_", "")
    FIG.mkdir(parents=True, exist_ok=True)

    for tempo, g in df.groupby("tempo"):
        d, s = g["d"].to_numpy(), g["s"].to_numpy()
        c_brier = minimize_scalar(lambda c: np.mean((s - prognose(d, c)) ** 2),
                                  bounds=GRENZEN, method="bounded").x
        innen = 100 * np.mean(np.abs(d) <= 200)
        print(f"{tempo}: {len(g):,} games, best constant {c_brier:.0f}, "
              f"share with |D| <= 200: {innen:.1f} %")

        mitte = np.floor(d / BREITE) * BREITE + BREITE / 2
        b = g.assign(mitte=mitte).groupby("mitte")["s"].agg(["mean", "size"]).reset_index()
        b = b[(b["size"] >= MIN_BIN) & (b["mitte"].abs() <= D_MAX)]

        x = np.linspace(-D_MAX, D_MAX, 400)
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.axvspan(-200, 200, color="#eeeeee", zorder=0)
        ax.plot(x, prognose(x, 400), color="#c0392b", linewidth=1.5, label="constant 400 (Elo)")
        ax.plot(x, prognose(x, c_brier), color="#2471a3", linewidth=1.5, linestyle="--",
                label=f"constant {c_brier:.0f} (best fit)")
        ax.scatter(b["mitte"], b["mean"], s=np.clip(b["size"] / 2000, 8, 60), color="black",
                   edgecolor="white", linewidth=0.5, zorder=3, label="mean score (25-point bins)")
        ax.text(0, 0.04, f"{innen:.1f} % of games\nwithin ±200", ha="center", fontsize=8, color="grey")
        ax.set_xlabel("Rating difference (own rating − opponent's rating)")
        ax.set_ylabel("Score")
        ax.set_title(f"Elo curve and actual score, {tempo}")
        ax.set_xlim(-D_MAX, D_MAX)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        for endung in ["pdf", "png"]:
            fig.savefig(FIG / f"elo_kurve_{tempo.lower()}.{endung}")
        plt.close(fig)


if __name__ == "__main__":
    main()
