"""
CORP reliability diagrams and the CORP decomposition of the Brier score.

CORP = Consistent, Optimally binned, Reproducible, PAV-based
(Dimitriadis, Gneiting and Jordan 2021, PNAS). Instead of sorting the forecasts into fixed
groups (e.g. 10 bins), the outcome S is regressed on the forecast E with isotonic
regression (pool-adjacent-violators algorithm, PAV). The result is a non-decreasing step
function: the "recalibrated" forecast E_hat. The groups follow from the data, so there is
no choice of bins.

Because S can also be 0.5 (draw), the isotonic regression estimates the conditional mean
E[S | E]. For the mean (and therefore for the Brier score) CORP works in the same way as
for 0/1 outcomes (Gneiting and Resin 2023).

Decomposition of the Brier score (BS) into three parts:
    BS = MCB - DSC + UNC
    MCB (miscalibration)  = BS(E)     - BS(E_hat)   >= 0, smaller = better calibrated
    DSC (discrimination)  = BS(S_bar) - BS(E_hat)   >= 0, larger = separates better
    UNC (uncertainty)     = BS(S_bar)                  Brier score of the constant forecast
with S_bar = mean of S (the "climatology").

Imported by analyse.py and konstante_abbildung.py.
"""

import numpy as np
from scipy.optimize import isotonic_regression


def corp_kurve(e, s):
    """Isotonic regression of s on e (PAV).

    Equal forecast values (ties) are pooled first: for each unique value of e the mean of
    s, weighted by the number of games.

    Returns:
        x      unique forecast values, sorted in ascending order
        y      recalibrated forecast at these values (non-decreasing)
        n      number of games per forecast value
        e_hat  recalibrated forecast for every single game (same order as e)
    """
    e = np.asarray(e, dtype=float)
    s = np.asarray(s, dtype=float)
    x, index, n = np.unique(e, return_inverse=True, return_counts=True)
    s_mittel = np.bincount(index, weights=s) / n          # mean outcome per forecast value
    y = isotonic_regression(s_mittel, weights=n, increasing=True).x
    return x, y, n, y[index]


def corp_zerlegung(e, s):
    """Brier score and its CORP decomposition (MCB, DSC, UNC) as a dictionary."""
    e = np.asarray(e, dtype=float)
    s = np.asarray(s, dtype=float)
    _, _, _, e_hat = corp_kurve(e, s)
    bs = np.mean((s - e) ** 2)
    bs_hat = np.mean((s - e_hat) ** 2)
    unc = np.mean((s - s.mean()) ** 2)
    return {"BS": bs, "MCB": bs - bs_hat, "DSC": unc - bs_hat, "UNC": unc}


def zeichne_corp(ax, e, s, farbe, label):
    """Draws the CORP curve as a step function and returns the decomposition."""
    x, y, _, _ = corp_kurve(e, s)
    ax.step(x, y, where="post", color=farbe, linewidth=1.5, label=label)
    return corp_zerlegung(e, s)


def diagramm_rahmen(ax, titel):
    """45-degree line, axes and title, as in all reliability diagrams of the thesis."""
    # zorder 3: the diagonal is drawn on top of the CORP curves, so it stays visible where the
    # curves lie on it (changed 10 Dec 2026)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="perfect calibration",
            zorder=3)
    ax.set_xlabel("Forecast (expected score)")
    ax.set_ylabel("Conditional mean score (CORP)")
    ax.set_title(titel)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


def histogramm(ax, e):
    """Small histogram of the forecasts at the bottom right (shows where most games are)."""
    innen = ax.inset_axes([0.58, 0.06, 0.38, 0.2])
    innen.hist(e, bins=50, range=(0, 1), color="grey")
    innen.set_xlim(0, 1)
    innen.set_yticks([])
    innen.tick_params(labelsize=6)


def zerlegung_text(ax, zeilen):
    """Writes the decomposition at the top left of the diagram. zeilen: list of (name, decomposition)."""
    text = "\n".join(f"{name}: MCB {z['MCB']:.4f}, DSC {z['DSC']:.4f}, UNC {z['UNC']:.4f}"
                     for name, z in zeilen)
    ax.text(0.02, 0.98, text, transform=ax.transAxes, fontsize=6.5, va="top", family="monospace")
