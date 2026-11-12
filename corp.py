"""
CORP-Reliability-Diagramme und CORP-Zerlegung des Brier-Scores.

CORP = Consistent, Optimally binned, Reproducible, PAV-based
(Dimitriadis, Gneiting und Jordan 2021, PNAS). Statt die Prognosen in feste Gruppen
(z. B. 10 Bins) einzuteilen, wird das Ergebnis S per isotoner Regression
(Pool-Adjacent-Violators-Algorithmus, PAV) auf die Prognose E regressiert. Das Ergebnis
ist eine monoton steigende Treppenfunktion: die "rekalibrierte" Prognose E_hat.
Die Gruppen ergeben sich damit automatisch aus den Daten; es gibt keine Wahl der Bins.

Da S hier auch 0.5 (Remis) sein kann, schaetzt die isotone Regression den bedingten
Mittelwert E[S | E]. Fuer den Mittelwert (und damit den Brier-Score) funktioniert CORP
genauso wie fuer 0/1-Ergebnisse (Gneiting und Resin 2023).

Zerlegung des Brier-Scores (BS) in drei Teile:
    BS = MCB - DSC + UNC
    MCB (miscalibration)  = BS(E)     - BS(E_hat)   >= 0, kleiner = besser kalibriert
    DSC (discrimination)  = BS(S_bar) - BS(E_hat)   >= 0, groesser = trennt besser
    UNC (uncertainty)     = BS(S_bar)                  Brier-Score der konstanten Prognose
mit S_bar = Mittelwert von S (die "Klimatologie").

Wird von analyse.py und konstante_abbildung.py importiert.
"""

import numpy as np
from scipy.optimize import isotonic_regression


def corp_kurve(e, s):
    """Isotone Regression von s auf e (PAV).

    Gleiche Prognosewerte (Ties) werden vorher zusammengefasst: je eindeutigem Wert von e
    der Mittelwert von s, gewichtet mit der Zahl der Partien.

    Rueckgabe:
        x      eindeutige Prognosewerte, aufsteigend sortiert
        y      rekalibrierte Prognose an diesen Stellen (monoton steigend)
        n      Zahl der Partien je Prognosewert
        e_hat  rekalibrierte Prognose fuer jede einzelne Partie (gleiche Reihenfolge wie e)
    """
    e = np.asarray(e, dtype=float)
    s = np.asarray(s, dtype=float)
    x, index, n = np.unique(e, return_inverse=True, return_counts=True)
    s_mittel = np.bincount(index, weights=s) / n          # mittleres Ergebnis je Prognosewert
    y = isotonic_regression(s_mittel, weights=n, increasing=True).x
    return x, y, n, y[index]


def corp_zerlegung(e, s):
    """Brier-Score und seine CORP-Zerlegung (MCB, DSC, UNC) als Dictionary."""
    e = np.asarray(e, dtype=float)
    s = np.asarray(s, dtype=float)
    _, _, _, e_hat = corp_kurve(e, s)
    bs = np.mean((s - e) ** 2)
    bs_hat = np.mean((s - e_hat) ** 2)
    unc = np.mean((s - s.mean()) ** 2)
    return {"BS": bs, "MCB": bs - bs_hat, "DSC": unc - bs_hat, "UNC": unc}


def zeichne_corp(ax, e, s, farbe, label):
    """Zeichnet die CORP-Kurve als Treppenfunktion und gibt die Zerlegung zurueck."""
    x, y, _, _ = corp_kurve(e, s)
    ax.step(x, y, where="post", color=farbe, linewidth=1.5, label=label)
    return corp_zerlegung(e, s)


def diagramm_rahmen(ax, titel):
    """45-Grad-Linie, Achsen und Titel, wie in allen Reliability Diagrams der Arbeit."""
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="perfect calibration")
    ax.set_xlabel("Forecast (expected score)")
    ax.set_ylabel("Conditional mean score (CORP)")
    ax.set_title(titel)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


def histogramm(ax, e):
    """Kleines Histogramm der Prognosen unten rechts (zeigt, wo die meisten Partien liegen)."""
    innen = ax.inset_axes([0.58, 0.06, 0.38, 0.2])
    innen.hist(e, bins=50, range=(0, 1), color="grey")
    innen.set_xlim(0, 1)
    innen.set_yticks([])
    innen.tick_params(labelsize=6)


def zerlegung_text(ax, zeilen):
    """Schreibt die Zerlegung oben links ins Diagramm. zeilen: Liste (Name, Zerlegung)."""
    text = "\n".join(f"{name}: MCB {z['MCB']:.4f}, DSC {z['DSC']:.4f}, UNC {z['UNC']:.4f}"
                     for name, z in zeilen)
    ax.text(0.02, 0.98, text, transform=ax.transAxes, fontsize=6.5, va="top", family="monospace")
