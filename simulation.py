"""
Monte Carlo simulation: does the method find a post-loss effect that was built in on purpose?

Idea:
  - Players are invented with a TRUE strength that is known.
  - They play against each other; the rating is updated after every game as in Elo.
  - The size of the post-loss shift ("tilt") is set by hand (e.g. 0 or 30 rating points).
  - The effect is then estimated with three methods to see which one recovers the true value.
  - All of this is repeated R times (Monte Carlo). Reported are the mean, the spread,
    the bias (mean minus true value) and the RMSE of the estimates.

Run:
    python simulation.py          (takes a few minutes, depending on the computer)
Result: output in the terminal and LaTeX table tables/simulation.tex

Packages: numpy, pandas
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------- Settings -----------------------------------------
R = 100                 # number of replications
TILT_WERTE = [0, 30]    # built-in shift in rating points
N_SPIELER = 300
N_PARTIEN = 80_000      # of these, the first BURN_IN are not evaluated
BURN_IN = 20_000        # burn-in phase until the ratings have settled
K = 20                  # Elo update factor
REMIS = 0.05            # probability of a draw
STAERKE_SD = 200        # standard deviation of the true strength
START_FEHLER_SD = 100   # how wrong the starting ratings are
SEED = 2026
# ----------------------------------------------------------------------------

ORDNER = Path(__file__).resolve().parent
TAB = ORDNER / "tables"
TAB.mkdir(exist_ok=True)


def erwartung(diff):
    """Elo formula: expected score for the rating difference diff."""
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


def simuliere(tilt, rng):
    """Simulates one season. Returns a table with two rows per game
    (row 2k = player a, row 2k+1 = player b), in chronological order."""
    staerke = rng.normal(1500, STAERKE_SD, N_SPIELER).tolist()
    wertung = (np.array(staerke) + rng.normal(0, START_FEHLER_SD, N_SPIELER)).tolist()
    verloren = [False] * N_SPIELER  # did the player lose the last game?

    a_idx = rng.integers(0, N_SPIELER, N_PARTIEN)
    b_idx = ((a_idx + rng.integers(1, N_SPIELER, N_PARTIEN)) % N_SPIELER).tolist()  # opponent != player
    a_idx = a_idx.tolist()
    u = rng.random(N_PARTIEN).tolist()

    spieler, s_l, r_l, rg_l, d_l, wahr_l = [], [], [], [], [], []
    for k in range(N_PARTIEN):
        a, b = a_idx[k], b_idx[k]
        ta = tilt if verloren[a] else 0.0
        tb = tilt if verloren[b] else 0.0
        # true expectation with the shift (whoever lost the previous game plays weaker)
        pa = erwartung(staerke[a] - ta - staerke[b] + tb)
        # true effect for a and for b: expectation with minus without the player's own shift
        wa = pa - erwartung(staerke[a] - staerke[b] + tb)
        wb = (1 - pa) - erwartung(staerke[b] - staerke[a] + ta)
        # draw the result: the expectation stays pa, draw with a fixed probability
        sieg = max(pa - REMIS / 2, 0.0)
        s = 1.0 if u[k] < sieg else (0.5 if u[k] < sieg + REMIS else 0.0)
        # Elo update
        d = round(K * (s - erwartung(wertung[a] - wertung[b])))
        spieler += [a, b]; s_l += [s, 1 - s]; r_l += [wertung[a], wertung[b]]
        rg_l += [wertung[b], wertung[a]]; d_l += [d, -d]; wahr_l += [wa, wb]
        wertung[a] += d
        wertung[b] -= d
        verloren[a] = s == 0.0
        verloren[b] = s == 1.0
    return pd.DataFrame({"partie": np.repeat(np.arange(N_PARTIEN), 2), "spieler": spieler, "s": s_l,
                         "r": r_l, "r_geg": rg_l, "r_aenderung": d_l, "wahr": wahr_l})


def baue_variablen(lang, rng):
    """The same steps as in daten_vorbereiten.py, but in pandas."""
    g = lang.groupby("spieler")  # rows are already in chronological order
    lang["s_vorher"] = g["s"].shift(1)
    lang["r_aenderung_vorher"] = g["r_aenderung"].shift(1)
    # the opponent of a row is the neighbouring row of the same game (2k <-> 2k+1)
    idx = np.arange(len(lang))
    lang["gegner_s_vorher"] = lang["s_vorher"].to_numpy()[idx ^ 1]
    # every game only once: one of the two perspectives at random
    wahl = rng.random(N_PARTIEN) < 0.5
    lang = lang[((idx % 2) == 0) == wahl[lang["partie"].to_numpy()]]
    lang = lang[(lang["partie"] >= BURN_IN) & lang["s_vorher"].notna()].copy()

    lang["e"] = erwartung(lang["r"] - lang["r_geg"])
    lang["e_vorher_wertung"] = erwartung(lang["r"] - lang["r_aenderung_vorher"] - lang["r_geg"])
    lang["niederlage_vorher"] = (lang["s_vorher"] == 0).astype(float)
    lang["remis_vorher"] = (lang["s_vorher"] == 0.5).astype(float)
    lang["gegner_niederlage_vorher"] = (lang["gegner_s_vorher"] == 0).astype(float)
    return lang


def koeffizient(y, X):
    """OLS estimate; returns the coefficient of the second column ('loss in previous game')."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta[1]


def schaetze(d):
    kontrollen = d[["remis_vorher", "gegner_niederlage_vorher"]].to_numpy()
    eins = np.ones(len(d))
    L = d["niederlage_vorher"].to_numpy()
    y = d["s"].to_numpy()
    # (1) naive: current rating
    naiv = koeffizient(y, np.column_stack([eins, L, d["e"], kontrollen]))
    # (2) adjusted: rating before the previous game
    vorher = koeffizient(y, np.column_stack([eins, L, d["e_vorher_wertung"], kontrollen]))
    # (3) player fixed effects (within transformation)
    cols = ["s", "niederlage_vorher", "e", "remis_vorher", "gegner_niederlage_vorher"]
    dm = d[cols] - d.groupby("spieler")[cols].transform("mean")
    fe, *_ = np.linalg.lstsq(dm[cols[1:]].to_numpy(), dm["s"].to_numpy(), rcond=None)
    return {"(1) Naive": naiv, "(2) Pre-loss rating": vorher, "Player fixed effects": fe[0]}


def main():
    rng = np.random.default_rng(SEED)
    ergebnisse = []
    for tilt in TILT_WERTE:
        print(f"\nTilt = {tilt} Wertungspunkte: {R} Wiederholungen ...")
        for r in range(R):
            d = baue_variablen(simuliere(tilt, rng), rng)
            wahr = d.loc[d["niederlage_vorher"] == 1, "wahr"].mean() if tilt else 0.0
            for methode, wert in schaetze(d).items():
                ergebnisse.append({"tilt": tilt, "methode": methode, "schaetzung": wert, "wahr": wahr})
            if (r + 1) % 10 == 0:
                print(f"  {r + 1}/{R}")

    df = pd.DataFrame(ergebnisse)
    df["fehler"] = df["schaetzung"] - df["wahr"]
    t = df.groupby(["tilt", "methode"]).agg(
        wahr=("wahr", "mean"), mittel=("schaetzung", "mean"), sd=("schaetzung", "std"),
        bias=("fehler", "mean"), rmse=("fehler", lambda x: np.sqrt((x ** 2).mean())))
    print("\n=== Monte-Carlo-Ergebnis: Koeffizient 'Niederlage vorher' ===")
    print("wahr = eingebauter Effekt in Punkten, bias = Mittelwert - wahr (0 ist ideal)")
    print(t.round(4).to_string())

    z = [r"\begin{table}[htbp]", r"\centering",
         rf"\caption{{Monte Carlo simulation: estimated effect of a previous loss ({R} replications)}}",
         r"\label{tab:simulation}", r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Shift $\tau$ & Method & True effect & Mean estimate & SD & Bias & RMSE \\", r"\midrule"]
    for (tilt, methode), row in t.iterrows():
        z.append(f"{tilt} points & {methode} & ${row.wahr:.4f}$ & ${row.mittel:.4f}$ & "
                 f"${row.sd:.4f}$ & ${row.bias:.4f}$ & ${row.rmse:.4f}$ \\\\")
    z += [r"\bottomrule", r"\end{tabular}", r"\medskip",
          rf"\footnotesize Simulated league with {N_SPIELER} players and {N_PARTIEN - BURN_IN:,} evaluated games "
          rf"per replication (after a burn-in of {BURN_IN:,} games), Elo updates with $K={K}$.",
          r"\end{table}"]
    (TAB / "simulation.tex").write_text("\n".join(z), encoding="utf-8")
    print(f"\nLaTeX-Tabelle gespeichert: {TAB.name}/simulation.tex")


if __name__ == "__main__":
    main()
