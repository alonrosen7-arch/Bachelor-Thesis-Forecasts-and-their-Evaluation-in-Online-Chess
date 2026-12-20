"""
Time since the previous game (added 16 Dec 2026 at the supervisor's suggestion).

Does the post-loss shortfall depend on how much time has passed since the previous game?
The pause is measured from the START of the previous game to the start of the current game
(the data contain no end times), so it includes the duration of the previous game.

Data: the data set WITHOUT the 30-minute limit,
    python daten_vorbereiten.py 2025 3 --nur-bauen --alle-pausen
Same main-sample filters as analyse.py (no tournament players, both ratings >= 1000,
opponent with >= 50 games, previous game finished, rating change of the previous game known).

Model (per time control and per forecast, standard errors clustered by player and opponent):
    S = a + b E + sum_k g_k Window_k + sum_k c_k (Loss x Window_k)
          + c2 Draw + d OppLoss + f White + u
c_k is the effect of a loss (vs. a win) in pause window k; Window_k (k > 1) are dummies
for the pause windows, the first window is the reference.

Run:
    python zeit_abbildung.py analysedaten_2025-03_alle_pausen.parquet

Result: figures/<month>/zeit_<tempo>.pdf/.png, tables/<month>/zeit.tex, tables/<month>/zahlen_zeit.tex
(numbers for the text), numbers in the terminal
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm

plt.rcParams["font.family"] = "DejaVu Sans"   # as in the other figures

ORDNER = Path(__file__).resolve().parent
MIN_WERTUNG = 1000
MIN_PARTIEN = 50
# pause windows in minutes (start to start), chosen 16 Dec 2026; since 19 Dec 2026 pause_min is
# the exact pause rounded UP to whole minutes, so '≤ 5 min' means at most 300 seconds and
# '6–10 min' more than 5 and at most 10 minutes;
# 17 Dec 2026: the first two windows merged into "≤ 5 min", because a pause of
# at most 2 minutes in blitz mostly means a very short previous game (e.g. an early resignation)
FENSTER = [(0, 5, "≤ 5 min"), (6, 10, "6–10 min"), (11, 30, "11–30 min"),
           (31, 120, "31 min–2 h"), (121, 1440, "2–24 h"), (1441, 10 ** 9, "> 24 h")]


def lade(pfad):
    df = duckdb.sql(f"""
        SELECT tempo, spieler, gegner, s, e, e_vorher_wertung, niederlage_vorher, remis_vorher,
               gegner_niederlage_vorher, weiss, pause_min
        FROM read_parquet('{pfad.as_posix()}')
        WHERE turnier_spieler = 0 AND r >= {MIN_WERTUNG} AND r_geg >= {MIN_WERTUNG}
          AND n_partien_geg >= {MIN_PARTIEN} AND coalesce(vorige_beendet, 1) != 0
          AND coalesce(vorige_beendet_geg, 1) != 0  -- opponent as well (19 Dec 2026)
          AND e_vorher_wertung IS NOT NULL
          AND r_aenderung_vorher_geg IS NOT NULL  -- opponent's as well (19 Dec 2026)
    """).df()
    df["fenster"] = -1
    for k, (von, bis, _) in enumerate(FENSTER):
        df.loc[(df["pause_min"] >= von) & (df["pause_min"] <= bis), "fenster"] = k
    return df[df["fenster"] >= 0]


def schaetze(d, prognose):
    X = pd.DataFrame({"e": d[prognose]})
    for k in range(len(FENSTER)):
        if k > 0:
            X[f"f{k}"] = (d["fenster"] == k).astype(float)
        X[f"loss_f{k}"] = d["niederlage_vorher"] * (d["fenster"] == k)
    X["remis"] = d["remis_vorher"]
    X["opploss"] = d["gegner_niederlage_vorher"]
    X["weiss"] = d["weiss"]
    X = sm.add_constant(X)
    m = sm.OLS(d["s"], X).fit(cov_type="cluster", cov_kwds={"groups": np.column_stack([pd.factorize(d["spieler"])[0], pd.factorize(d["gegner"])[0]])})
    return m


def main():
    pfad = ORDNER / (sys.argv[1] if len(sys.argv) > 1 else "analysedaten_2025-03_alle_pausen.parquet")
    monat = pfad.stem.replace("analysedaten_", "").replace("_alle_pausen", "")
    fig_dir, tab_dir = ORDNER / "figures" / monat, ORDNER / "tables" / monat
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    df = lade(pfad)

    zeilen, zahlen = [], []
    for tempo, d in df.groupby("tempo"):
        print(f"\n=== {tempo}: {len(d):,} games ===")
        ergebnis = {}
        for name, prognose in [("current", "e"), ("lagged", "e_vorher_wertung")]:
            m = schaetze(d, prognose)
            ergebnis[name] = m
            # test: is the loss effect the same in all windows?
            gleich = ", ".join(f"loss_f{k} = loss_f0" for k in range(1, len(FENSTER)))
            f = m.f_test(gleich)
            print(f"{name:8s} b = {m.params['e']:.3f}; F-test equal c in all windows: "
                  f"F = {float(f.fvalue):.2f}, p = {float(f.pvalue):.4f}")
            zahlen.append((f"zeit-{tempo.lower()}-{name}-equal-p", f"{float(f.pvalue):.3f}"))
        for k, (_, _, label) in enumerate(FENSTER):
            n = int((d["fenster"] == k).sum())
            anteil_n = 100 * d.loc[d["fenster"] == k, "niederlage_vorher"].mean()
            zeile = {"Time control": tempo, "Pause": label, "Games": n, "After loss (%)": anteil_n}
            for name, m in ergebnis.items():
                zeile[f"c {name}"] = m.params[f"loss_f{k}"]
                zeile[f"SE {name}"] = m.bse[f"loss_f{k}"]
                # numbers for the text: window k + 1 (1 = first window), e.g. zeit-blitz-1-current-c
                zahlen.append((f"zeit-{tempo.lower()}-{k + 1}-{name}-c", f"{m.params[f'loss_f{k}']:.4f}"))
            zahlen.append((f"zeit-{tempo.lower()}-{k + 1}-games", f"{n:,}".replace(",", "{,}")))
            zeilen.append(zeile)

        # figure: c per window with 95 % confidence intervals, current rating only (17 Dec 2026):
        # with the lagged rating every coefficient is lower by about the same amount (the
        # rating change of the previous game), so it shows the same pattern over time; the lagged
        # estimates stay in the table
        t = pd.DataFrame([z for z in zeilen if z["Time control"] == tempo])
        x = np.arange(len(FENSTER))
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.axhline(0, color="grey", linewidth=1)
        ax.errorbar(x, t["c current"], yerr=1.96 * t["SE current"], fmt="o", color="#c0392b",
                    capsize=3, markersize=5, label="current rating")
        grenze = sum(1 for f in FENSTER if f[1] <= 30) - 0.5   # last window of the main sample
        ax.axvline(grenze, color="grey", linestyle=":", linewidth=1)
        ax.text(grenze - 0.05, ax.get_ylim()[1], "main sample ", ha="right", va="top", fontsize=8,
                color="grey")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{f[2]}\n(n = {n / 1000:,.0f}k)" for f, n in zip(FENSTER, t["Games"])],
                           fontsize=7.5)
        ax.set_xlabel("Time since the start of the previous game")
        ax.set_ylabel(r"Effect of a loss in the previous game ($\tau_w$)")
        ax.set_title(f"Post-loss effect by time since the previous game, {tempo}")
        fig.tight_layout()
        for endung in ["pdf", "png"]:
            fig.savefig(fig_dir / f"zeit_{tempo.lower()}.{endung}")
        plt.close(fig)

    t = pd.DataFrame(zeilen)
    print("\n" + t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # figure for the thesis (17 Dec 2026): both time controls in one panel at full text width,
    # so that the labels stay readable; same two colours as the CORP diagrams
    x = np.arange(len(FENSTER))
    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    ax.axhline(0, color="grey", linewidth=1)
    for tempo, farbe, versatz in [("Blitz", "#c0392b", -0.1), ("Bullet", "#2471a3", 0.1)]:
        tt = t[t["Time control"] == tempo]
        ax.errorbar(x + versatz, tt["c current"], yerr=1.96 * tt["SE current"], fmt="o",
                    color=farbe, capsize=3, markersize=5, label=tempo.lower())
    grenze = sum(1 for f in FENSTER if f[1] <= 30) - 0.5
    ax.axvline(grenze, color="grey", linestyle=":", linewidth=1)
    ax.text(grenze - 0.05, ax.get_ylim()[1], "main sample ", ha="right", va="top", fontsize=8,
            color="grey")
    ax.set_xticks(x)
    ax.set_xticklabels([f[2] for f in FENSTER], fontsize=9)
    ax.set_xlabel("Time since the start of the previous game")
    ax.set_ylabel(r"Effect of a loss ($\tau_w$)")
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    for endung in ["pdf", "png"]:
        fig.savefig(fig_dir / f"zeit_beide.{endung}")
    plt.close(fig)
    t.to_latex(tab_dir / "zeit.tex", index=False, float_format="%.4f")
    # numbers for the thesis text (added 17 Dec 2026), copied into the thesis by uebernehmen.py
    (tab_dir / "zahlen_zeit.tex").write_text(
        "".join(f"\\Zdef{{{monat}}}{{{k}}}{{\\ensuremath{{{v}}}}}\n" for k, v in zahlen), encoding="utf-8")


if __name__ == "__main__":
    main()
