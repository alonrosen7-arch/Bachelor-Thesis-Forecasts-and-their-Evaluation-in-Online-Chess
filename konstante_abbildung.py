"""
Zusatz: Wie gut waere die Prognose mit einer anderen Elo-Konstante?

Die Elo-Formel E = 1 / (1 + 10^(-d/c)) nutzt die Konstante c = 400.
Dieses Skript
  1. bestimmt die Konstante c, die den Brier-Score minimiert (je Tempo),
  2. bestimmt c zum Vergleich per Maximum Likelihood (wie Ostasiewicz 2024),
  3. prueft c ausserhalb der Stichprobe (c auf 1.-15.3. bestimmt, auf 16.-31.3. getestet),
  4. zeichnet je Tempo ein CORP-Reliability-Diagramm: Prognose mit c = 400 vs. mit der
     besten Konstante (gleiches Format wie die Diagramme aus analyse.py, siehe corp.py),
  5. schreibt eine LaTeX-Tabelle.

Gleiche Stichprobe wie in analyse.py (beide Wertungen >= 1000, nur Partien mit
bekannter Wertung vor der vorigen Partie).

Starten:
    python konstante_abbildung.py analysedaten_2025-03.parquet

Ergebnis: figures/konstante_blitz.pdf, figures/konstante_bullet.pdf, tables/konstante.tex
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

plt.rcParams["font.family"] = "DejaVu Sans"   # wie die uebrigen Abbildungen

ORDNER = Path(__file__).resolve().parent
FIG = ORDNER.parent / "figures"
TAB = ORDNER.parent / "tables"
MIN_WERTUNG = 1000
GRENZEN = (300, 1000)                            # Suchbereich fuer die Konstante
TEILUNG = pd.Timestamp("2025-03-16", tz="UTC")  # Beginn der Testhaelfte


def prognose(d, c):
    """Elo-Prognose fuer Wertungsdifferenz d und Konstante c."""
    return np.clip(1 / (1 + 10 ** (-d / c)), 1e-12, 1 - 1e-12)


def brier(d, s, c):
    return np.mean((s - prognose(d, c)) ** 2)


def neg_loglik(d, s, c):
    """Negative (Quasi-)Log-Likelihood je Partie; Remis zaehlen als s = 0.5."""
    e = prognose(d, c)
    return -np.mean(s * np.log(e) + (1 - s) * np.log(1 - e))


def minimiere(f):
    return minimize_scalar(f, bounds=GRENZEN, method="bounded").x


def mincer_zarnowitz(e, s):
    """Achsenabschnitt und Steigung der Regression von S auf E."""
    X = np.column_stack([np.ones_like(e), e])
    a, b = np.linalg.lstsq(X, s, rcond=None)[0]
    return a, b


def main():
    pfad = ORDNER / (sys.argv[1] if len(sys.argv) > 1 else "analysedaten_2025-03.parquet")
    df = duckdb.sql(f"""
        SELECT tempo, zeit, r, r_geg, CAST(s AS DOUBLE) AS s
        FROM read_parquet('{pfad.as_posix()}')
        WHERE r >= {MIN_WERTUNG} AND r_geg >= {MIN_WERTUNG} AND e_vorher_wertung IS NOT NULL
    """).df()
    df["d"] = df["r"].astype(float) - df["r_geg"].astype(float)
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)

    zeilen = []
    for tempo, g in df.groupby("tempo"):
        d, s = g["d"].to_numpy(), g["s"].to_numpy()
        c_brier = minimiere(lambda c: brier(d, s, c))
        c_ml = minimiere(lambda c: neg_loglik(d, s, c))

        # ausserhalb der Stichprobe: c nur auf der ersten Monatshaelfte bestimmen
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

        # CORP-Reliability-Diagramm im Format von analyse.py (siehe corp.py)
        c_rund = int(round(c_brier))
        fig, ax = plt.subplots(figsize=(5, 5))
        diagramm_rahmen(ax, f"Elo scale constant, {tempo}")
        zerlegungen = []
        for c, farbe, label in [(400, "#c0392b", "constant 400 (Elo)"),
                                (c_brier, "#1e8449", f"constant {c_rund} (best fit)")]:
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

    # LaTeX-Tabelle
    z = [r"\begin{table}[htbp]", r"  \centering", r"  \small",
         r"  \caption{Forecast with the standard Elo constant 400 and with a re-estimated constant}",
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
          r"  \footnotesize Note: Same games as in Table~\ref{tab:brier}. The re-estimated constant "
          r"minimises the Brier score; the maximum-likelihood constant maximises the "
          r"(quasi-)log-likelihood with draws counted as 0.5.",
          r"\end{table}"]
    (TAB / "konstante.tex").write_text("\n".join(z), encoding="utf-8")
    print("\nGespeichert: figures/konstante_blitz.pdf, figures/konstante_bullet.pdf, tables/konstante.tex")


if __name__ == "__main__":
    main()
