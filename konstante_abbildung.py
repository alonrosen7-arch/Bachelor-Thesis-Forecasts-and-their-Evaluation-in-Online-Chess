"""
Addition: how good would the forecast be with a different Elo constant?

The Elo formula E = 1 / (1 + 10^(-d/c)) uses the constant c = 400.
This script
  1. finds the constant c that minimises the Brier score (per time control),
  2. finds c by maximum likelihood for comparison (as in Ostasiewicz 2024),
  3. checks c out of sample (c estimated on 1-15 March, tested on 16-31 March),
  4. draws a CORP reliability diagram per time control: forecast with c = 400 vs. with the
     best constant (same format as the diagrams from analyse.py, see corp.py),
  5. writes a LaTeX table.

Same games as in the Brier-score table of analyse.py: main sample (no tournament players,
both ratings >= 1000, opponent with at least 50 games in the month, previous game finished
before the current one) and only games with a known rating before the previous game.
(Until 16 Dec 2026 the script used only the rating floor, i.e. a larger sample.)

Run:
    python konstante_abbildung.py analysedaten_2025-03.parquet

Result: figures/<month>/konstante_blitz.pdf, figures/<month>/konstante_bullet.pdf (and .png),
tables/<month>/konstante.tex
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from corp import diagramm_rahmen, histogramm, zeichne_corp, zerlegung_text

plt.rcParams["font.family"] = "DejaVu Sans"   # as in the other figures

ORDNER = Path(__file__).resolve().parent
MIN_WERTUNG = 1000
MIN_PARTIEN = 50                                 # opponent activity, as in analyse.py
GRENZEN = (300, 1000)                            # search range for the constant
TEILUNG = pd.Timestamp("2025-03-16", tz="UTC")  # start of the test half


def prognose(d, c):
    """Elo forecast for the rating difference d and the constant c."""
    return np.clip(1 / (1 + 10 ** (-d / c)), 1e-12, 1 - 1e-12)


def brier(d, s, c):
    return np.mean((s - prognose(d, c)) ** 2)


def neg_loglik(d, s, c):
    """Negative (quasi-)log-likelihood per game; draws count as s = 0.5."""
    e = prognose(d, c)
    return -np.mean(s * np.log(e) + (1 - s) * np.log(1 - e))


def minimiere(f):
    return minimize_scalar(f, bounds=GRENZEN, method="bounded").x


def mincer_zarnowitz(e, s):
    """Intercept and slope of the regression of S on E."""
    X = np.column_stack([np.ones_like(e), e])
    a, b = np.linalg.lstsq(X, s, rcond=None)[0]
    return a, b


def main():
    pfad = ORDNER / (sys.argv[1] if len(sys.argv) > 1 else "analysedaten_2025-03.parquet")
    df = duckdb.sql(f"""
        SELECT tempo, zeit, r, r_geg, CAST(s AS DOUBLE) AS s
        FROM read_parquet('{pfad.as_posix()}')
        WHERE turnier_spieler = 0 AND r >= {MIN_WERTUNG} AND r_geg >= {MIN_WERTUNG}
          AND n_partien_geg >= {MIN_PARTIEN} AND coalesce(vorige_beendet, 1) != 0
          AND coalesce(vorige_beendet_geg, 1) != 0  -- opponent as well (19 Dec 2026)
          AND e_vorher_wertung IS NOT NULL
          AND r_aenderung_vorher_geg IS NOT NULL  -- opponent's as well (19 Dec 2026)
    """).df()
    df["d"] = df["r"].astype(float) - df["r_geg"].astype(float)
    # output in the repository, in a folder per month like analyse.py (changed 21 Dec 2026;
    # before: directly into the thesis folder ../figures and ../tables, which only worked in
    # the author's folder structure). uebernehmen.py copies the files into the thesis.
    monat = pfad.stem.replace("analysedaten_", "")
    FIG = ORDNER / "figures" / monat
    TAB = ORDNER / "tables" / monat
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    zeilen = []
    for tempo, g in df.groupby("tempo"):
        d, s = g["d"].to_numpy(), g["s"].to_numpy()
        c_brier = minimiere(lambda c: brier(d, s, c))
        c_ml = minimiere(lambda c: neg_loglik(d, s, c))

        # out of sample: estimate c on the first half of the month only
        erste = (g["zeit"] < TEILUNG).to_numpy()
        c_erste = minimiere(lambda c: brier(d[erste], s[erste], c))

        a400, b400 = mincer_zarnowitz(prognose(d, 400), s)
        abest, bbest = mincer_zarnowitz(prognose(d, c_brier), s)
        zeilen.append({
            "tempo": tempo, "c_brier": c_brier, "c_ml": c_ml, "c_erste": c_erste,
            "brier_400": brier(d, s, 400), "brier_best": brier(d, s, c_brier),
            "oos_400": brier(d[~erste], s[~erste], 400), "oos_best": brier(d[~erste], s[~erste], c_erste),
            "a_400": a400, "b_400": b400, "a_best": abest, "b_best": bbest,
        })

        # CORP reliability diagram in the format of analyse.py (see corp.py)
        c_rund = int(round(c_brier))
        fig, ax = plt.subplots(figsize=(5, 5))
        diagramm_rahmen(ax, f"Elo scale constant, {tempo}")
        zerlegungen = []
        for c, farbe, label in [(400, "#c0392b", "constant 400 (Elo)"),
                                (c_brier, "#2471a3", f"constant {c_rund} (best fit)")]:
            zerlegungen.append((f"c = {int(round(c))}", zeichne_corp(ax, prognose(d, c), s, farbe, label)))
        zerlegung_text(ax, zerlegungen)
        histogramm(ax, prognose(d, 400))
        ax.legend(loc="upper left", bbox_to_anchor=(0, 0.9), fontsize=8)
        fig.tight_layout()
        for endung in ["pdf", "png"]:
            fig.savefig(FIG / f"konstante_{tempo.lower()}.{endung}")
        plt.close(fig)

    t = pd.DataFrame(zeilen)
    print("\n=== Elo-Konstante ===")
    print(t.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # LaTeX table
    z = [r"\begin{table}[htbp]", r"  \centering", r"  \small",
         r"  \caption{Forecast with the standard Elo constant 400 and with a re-estimated constant,",
         r"  exploration sample (March 2025)}",
         r"  \label{tab:constant}", r"  \begin{tabular}{lrr}", r"    \toprule",
         r"    & Blitz & Bullet \\", r"    \midrule"]
    bl, bu = t.set_index("tempo").loc["Blitz"], t.set_index("tempo").loc["Bullet"]
    def zeile(name, x, y, fmt):
        z.append(f"    {name} & {fmt.format(x)} & {fmt.format(y)} \\\\")
    zeile("Constant minimising the Brier score", bl.c_brier, bu.c_brier, "{:.0f}")
    zeile("Constant by maximum likelihood", bl.c_ml, bu.c_ml, "{:.0f}")
    z.append(r"    \addlinespace")
    zeile("Brier score, constant 400", bl.brier_400, bu.brier_400, "{:.4f}")
    zeile("Brier score, re-estimated constant", bl.brier_best, bu.brier_best, "{:.4f}")
    zeile("Mincer--Zarnowitz slope, constant 400", bl.b_400, bu.b_400, "{:.3f}")
    zeile("Mincer--Zarnowitz slope, re-estimated constant", bl.b_best, bu.b_best, "{:.3f}")
    zeile("Mincer--Zarnowitz intercept, constant 400", bl.a_400, bu.a_400, "{:.3f}")
    zeile("Mincer--Zarnowitz intercept, re-estimated constant", bl.a_best, bu.a_best, "{:.3f}")
    z.append(r"    \addlinespace")
    zeile("Constant estimated on 1--15 March", bl.c_erste, bu.c_erste, "{:.0f}")
    zeile("Brier score 16--31 March, constant 400", bl.oos_400, bu.oos_400, "{:.4f}")
    zeile("Brier score 16--31 March, constant from 1--15 March", bl.oos_best, bu.oos_best, "{:.4f}")
    z += [r"    \bottomrule", r"  \end{tabular}", "", r"  \medskip",
          r"  \footnotesize Note: Rated Lichess games, March 2025, same games as in "
          r"Table~\ref{tab:regression-march}. The re-estimated constant minimises the Brier score; "
          r"the maximum-likelihood constant maximises the (quasi-)log-likelihood with draws counted as 0.5.",
          r"\end{table}"]
    (TAB / "konstante.tex").write_text("\n".join(z), encoding="utf-8")
    print(f"\nGespeichert: figures/{monat}/konstante_blitz.pdf, figures/{monat}/konstante_bullet.pdf, tables/{monat}/konstante.tex")


if __name__ == "__main__":
    main()
