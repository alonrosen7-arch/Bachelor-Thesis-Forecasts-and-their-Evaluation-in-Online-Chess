"""
Step 2: the actual analysis (can be run as often as needed, takes only a short time).

Reads the analysis data set from step 1 and produces, separately for bullet and blitz:
  0. Distribution of the ratings (to choose a lower limit MIN_WERTUNG)
  1. Descriptive statistics
  2. Brier score and CORP reliability diagram with decomposition (after a loss vs. after a win)
  3. Simple Mincer-Zarnowitz regression S = a + b E (calibration)
  4. Regressions: (1) naive, (2) adjusted with the rating before the previous game,
     plus the main tests H1 and H2 according to the test plan
  5. Robustness: with low ratings, without draws, without large rating changes (new accounts)
  6. Support for the bounds condition: position of the player's average rating between
     the current and the lagged rating
  7. Multi-game tilt (exploratory): mean score in the games before the previous game
  8. Robustness: recalibrated forecast S - E_hat (CORP curve)

Results: output in the terminal, diagrams in the folder "figures/<month>",
LaTeX tables in the folder "tables/<month>".

Run:
    python analyse.py                              # takes the newest analysis data set
    python analyse.py analysedaten_2025-03.parquet

Packages (once):
    python -m pip install duckdb pandas scipy statsmodels matplotlib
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
from scipy import stats

from corp import corp_kurve, corp_zerlegung, diagramm_rahmen, histogramm, zeichne_corp, zerlegung_text

ORDNER = Path(__file__).resolve().parent
# FIG and TAB are set in lade_daten() for each data set, e.g. figures/2025-03 and tables/2025-03
FIG = ORDNER / "figures"
TAB = ORDNER / "tables"

# Optional: additional column with player fixed effects (for comparison only).
# Note: simulations show that fixed effects do NOT remove regression to the mean.
MIT_FIXED_EFFECTS = False

# Lower limit for the rating (both players). None = no limit.
# Chosen after looking at section 0 (distribution of the ratings), e.g. 1000.
MIN_WERTUNG = 1000

# Robustness "without new accounts": only games before which the player's rating changed
# by at most this many points (see robustheit()).
MAX_AENDERUNG = 15


def als_latex(tab, datei, caption, label, index=True):
    """Writes a table as LaTeX (booktabs), without additional packages."""
    t = tab.reset_index() if index else tab
    def zelle(x):
        if isinstance(x, float):
            return f"{x:.4f}" if abs(x) < 1000 else f"{x:,.0f}"
        if isinstance(x, (int, np.integer)):
            return f"{x:,}"
        return str(x).replace("_", " ").replace("%", r"\%")
    z = [r"\begin{table}[htbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
         r"\begin{tabular}{l" + "r" * (len(t.columns) - 1) + "}", r"\toprule",
         " & ".join(zelle(c) for c in t.columns) + r" \\", r"\midrule"]
    for _, row in t.iterrows():
        z.append(" & ".join(zelle(v) for v in row.values) + r" \\")
    z += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / datei).write_text("\n".join(z), encoding="utf-8")


def lade_daten():
    if len(sys.argv) > 1:
        pfad = ORDNER / sys.argv[1]
    else:
        kandidaten = sorted(ORDNER.glob("analysedaten_*.parquet"))
        if not kandidaten:
            sys.exit("Kein Analysedatensatz gefunden. Bitte zuerst daten_vorbereiten.py ausfuehren.")
        pfad = kandidaten[-1]
    print(f"Lese {pfad.name} ...")
    global FIG, TAB
    monat = pfad.stem.replace("analysedaten_", "")
    FIG = ORDNER / "figures" / monat
    TAB = ORDNER / "tables" / monat
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    df = duckdb.sql(f"SELECT * FROM read_parquet('{pfad.as_posix()}')").df()
    df["u"] = df["s"] - df["e"]  # surprise: result minus forecast
    df["vorige"] = np.select(
        [df["niederlage_vorher"] == 1, df["remis_vorher"] == 1], ["Niederlage", "Remis"], "Sieg"
    )
    return df


# ---------------------------------------------------------------------------
# 1. Descriptive statistics
# ---------------------------------------------------------------------------
def deskriptiv(df):
    print("\n=== 1. Deskriptive Statistik ===")
    t = df.groupby("tempo").agg(
        Partien=("s", "size"),
        Spieler=("spieler", "nunique"),
        Prognose_Mittel=("e", "mean"),
        Ergebnis_Mittel=("s", "mean"),
        Anteil_Sieg=("s", lambda x: (x == 1).mean()),
        Anteil_Remis=("s", lambda x: (x == 0.5).mean()),
        Anteil_nach_Niederlage=("niederlage_vorher", "mean"),
    )
    print(t.round(4).to_string())
    als_latex(t.round(4), "deskriptiv.tex", "Descriptive statistics", "tab:desc")
    return t


# ---------------------------------------------------------------------------
# 2. Brier score and reliability diagram
# ---------------------------------------------------------------------------
def brier_und_reliability(df):
    print("\n=== 2. Brier-Score und CORP-Reliability-Diagramme (kleiner Brier = besser) ===")
    print("Prognose alt = aktuelle Wertung, Prognose neu = Wertung vor der vorigen Partie")
    zeilen = []
    for tempo, d in df.groupby("tempo"):
        d = d.dropna(subset=["e_vorher_wertung"])  # compare both forecasts on the same games
        for gruppe in ["alle", "Niederlage", "Sieg"]:
            dd = d if gruppe == "alle" else d[d["vorige"] == gruppe]
            alt = ((dd["s"] - dd["e"]) ** 2).mean()
            neu = ((dd["s"] - dd["e_vorher_wertung"]) ** 2).mean()
            zeilen.append({"tempo": tempo, "vorige Partie": gruppe, "Partien": len(dd),
                           "Brier alt": alt, "Brier neu": neu, "Verbesserung": alt - neu})
    b = pd.DataFrame(zeilen)
    print(b.round(5).to_string(index=False))
    als_latex(b.round(5), "brier.tex", "Brier scores of the current-rating forecast (old) "
              "and the lagged-rating forecast (new)", "tab:brier", index=False)

    # CORP reliability diagram (Dimitriadis, Gneiting and Jordan 2021): isotonic regression
    # of S on E instead of fixed bins, per time control separately after a loss / a win in
    # the previous game. Details and decomposition of the Brier score: see corp.py.
    print("\n=== 2a. CORP-Zerlegung des Brier-Scores (BS = MCB - DSC + UNC) ===")
    for tempo, d in df.groupby("tempo"):
        fig, ax = plt.subplots(figsize=(5, 5))
        diagramm_rahmen(ax, f"CORP reliability diagram, {tempo}")
        zerlegungen = []
        for gruppe, farbe, label in [("Niederlage", "#c0392b", "after a loss"),
                                     ("Sieg", "#2471a3", "after a win")]:
            dd = d[d["vorige"] == gruppe]
            z = zeichne_corp(ax, dd["e"], dd["s"], farbe, label)
            zerlegungen.append((label, z))
            print(f"{tempo:6s} {label:12s} BS {z['BS']:.5f}  MCB {z['MCB']:.5f}  "
                  f"DSC {z['DSC']:.5f}  UNC {z['UNC']:.5f}")
        z_alle = corp_zerlegung(d["e"], d["s"])
        print(f"{tempo:6s} {'all games':12s} BS {z_alle['BS']:.5f}  MCB {z_alle['MCB']:.5f}  "
              f"DSC {z_alle['DSC']:.5f}  UNC {z_alle['UNC']:.5f}")
        zerlegung_text(ax, zerlegungen)
        histogramm(ax, d["e"])
        ax.legend(loc="upper left", bbox_to_anchor=(0, 0.9), fontsize=8)
        fig.tight_layout()
        for endung in ["pdf", "png"]:
            fig.savefig(FIG / f"corp_{tempo.lower()}.{endung}")
        plt.close(fig)

    # Comparison after a loss: current forecast vs. forecast with the rating before the
    # loss, also as a CORP diagram
    for tempo, d in df.groupby("tempo"):
        dd = d[(d["vorige"] == "Niederlage")].dropna(subset=["e_vorher_wertung"])
        fig, ax = plt.subplots(figsize=(5, 5))
        diagramm_rahmen(ax, f"After a loss: current vs. lagged rating, {tempo}")
        zerlegungen = []
        for spalte, farbe, label in [("e", "#c0392b", "current rating"),
                                     ("e_vorher_wertung", "#1e8449", "lagged rating")]:
            zerlegungen.append((label, zeichne_corp(ax, dd[spalte], dd["s"], farbe, label)))
        zerlegung_text(ax, zerlegungen)
        histogramm(ax, dd["e"])
        ax.legend(loc="upper left", bbox_to_anchor=(0, 0.9), fontsize=8)
        fig.tight_layout()
        for endung in ["pdf", "png"]:
            fig.savefig(FIG / f"corp_vergleich_{tempo.lower()}.{endung}")
        plt.close(fig)
    print(f"CORP-Diagramme gespeichert in {FIG.name}/")
    brier_test(df)
    return b


def brier_test(df):
    """Is the difference of the Brier scores (lagged minus current) significant?

    Per game: d = (S - E_pre)^2 - (S - E)^2. The mean of d is the difference of the
    Brier scores. The test of mean(d) = 0 is a regression of d on a constant, with
    standard errors clustered by player (as in the regressions).
    d > 0 means: the current rating gives the better forecast.
    """
    print("\n=== 2b. Test: Brier(Lagged) - Brier(aktuell) = 0 ===")
    zeilen = []
    for tempo, d in df.groupby("tempo"):
        d = d.dropna(subset=["e_vorher_wertung"])
        for gruppe in ["alle", "Niederlage", "Sieg"]:
            dd = d if gruppe == "alle" else d[d["vorige"] == gruppe]
            diff = (dd["s"] - dd["e_vorher_wertung"]) ** 2 - (dd["s"] - dd["e"]) ** 2
            g = pd.factorize(dd["spieler"])[0]
            m = ols_cluster(diff.to_numpy(), np.ones((len(dd), 1)), g)
            zeilen.append({"tempo": tempo, "vorige Partie": gruppe, "Partien": len(dd),
                           "Differenz": m.params[0], "SE": m.bse[0], "t": m.tvalues[0],
                           "p": m.pvalues[0]})
    t = pd.DataFrame(zeilen)
    print(t.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    return t


# (The earlier t-tests were removed on 13 Nov 2026: the regressions below answer the
#  same question with control variables and clustered standard errors.)


# ---------------------------------------------------------------------------
# 3. Calibration: simple Mincer-Zarnowitz regression S = a + b E
# ---------------------------------------------------------------------------
def mincer_zarnowitz(df):
    """Classical calibration test: regression of the result on the forecast ONLY.
    Calibrated means a = 0 and b = 1. Standard errors clustered by player."""
    print("\n=== 3. Einfache Mincer-Zarnowitz-Regression S = a + b E (Kalibrierung) ===")
    for tempo, d in df.groupby("tempo"):
        d = d.dropna(subset=["e_vorher_wertung"])  # the same games as in the regressions
        m = ols_cluster(d["s"], sm.add_constant(d[["e"]]), pd.factorize(d["spieler"])[0])
        f = m.f_test("const = 0, e = 1")
        print(f"{tempo:6s} a = {m.params['const']:.4f} (SE {m.bse['const']:.4f}), "
              f"b = {m.params['e']:.4f} (SE {m.bse['e']:.4f}), "
              f"F-Test a=0, b=1: F = {float(f.fvalue):.1f}, p = {float(f.pvalue):.4g}")


# ---------------------------------------------------------------------------
# 4. Regressions
# ---------------------------------------------------------------------------
X_VARS = ["e", "niederlage_vorher", "remis_vorher", "gegner_niederlage_vorher", "weiss"]
LABELS = {"const": "Constant", "e": "Expected score $E$", "e_vorher_wertung": "Expected score (lagged rating)",
          "niederlage_vorher": "Loss in previous game", "remis_vorher": "Draw in previous game",
          "gegner_niederlage_vorher": "Opponent lost previous game", "weiss": "White"}


def ols_cluster(y, X, gruppen):
    return sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": gruppen})


def regressionen(df):
    print("\n=== 4. Regressionen (Standardfehler nach Spieler geclustert) ===")
    for tempo, d in df.groupby("tempo"):
        # estimate both models on the same games (only games with a known rating change)
        d = d.dropna(subset=["e_vorher_wertung"]).copy()
        gruppen = pd.factorize(d["spieler"])[0]
        modelle = {}

        # (1) naive: extended Mincer-Zarnowitz regression with the current rating
        X1 = sm.add_constant(d[X_VARS])
        m1 = ols_cluster(d["s"], X1, gruppen)
        modelle["(1) Naive"] = m1
        mz = m1.f_test("const = 0, e = 1")

        # (2) adjusted: forecast with the rating BEFORE the previous game.
        #     The rating change caused by the previous game (bad or good luck) is then
        #     not part of the forecast -> regression to the mean is taken out.
        X2 = sm.add_constant(d[["e_vorher_wertung"] + X_VARS[1:]])
        m2 = ols_cluster(d["s"], X2, gruppen)
        modelle["(2) Lagged rating"] = m2

        # (3) optional: player fixed effects (within transformation), for comparison only
        if MIT_FIXED_EFFECTS:
            cols = ["s"] + X_VARS
            dm = d[cols] - d.groupby("spieler")[cols].transform("mean")
            modelle["(3) Player FE"] = ols_cluster(dm["s"], dm[X_VARS], gruppen)

        print(f"\n--- {tempo} ---")
        for name, m in modelle.items():
            c = m.params["niederlage_vorher"]
            se = m.bse["niederlage_vorher"]
            print(f"{name:22s} Koeffizient 'Niederlage vorher' = {c:+.4f} (SE {se:.4f}, p = {m.pvalues['niederlage_vorher']:.4f})")
        print(f"Mincer-Zarnowitz-Test a=0, b=1 in (1): F = {float(mz.fvalue):.2f}, p = {float(mz.pvalue):.4f}")

        # Main tests according to the test plan (TESTPLAN_2025-04.md), both in model (1),
        # each at level 0.025:
        #   H1: c = c2 = 0 (previous loss AND previous draw have no influence), F-test
        #   H2: c >= 0 against c < 0, one-sided test of the coefficient of the loss.
        #       c compares games after a loss with games after a WIN (reference group)
        #       at the same forecast, not with the forecast itself.
        h1 = m1.f_test("niederlage_vorher = 0, remis_vorher = 0")
        t_c = m1.tvalues["niederlage_vorher"]
        # one-sided: small values of c speak against H0; normal distribution as for the
        # clustered p-values of statsmodels
        p_h2 = stats.norm.cdf(t_c)
        print(f"HAUPTTEST H1 (c = c2 = 0):  F = {float(h1.fvalue):.2f}, p = {float(h1.pvalue):.4g}"
              f"  -> {'abgelehnt' if float(h1.pvalue) < 0.025 else 'nicht abgelehnt'} (Niveau 0.025)")
        print(f"HAUPTTEST H2 (c < 0, einseitig): t = {t_c:.2f}, p = {p_h2:.4g}"
              f"  -> {'abgelehnt' if p_h2 < 0.025 else 'nicht abgelehnt'} (Niveau 0.025)")

        # Effect size in rating points according to the test plan: with the EMPIRICAL slope.
        # By the Elo formula, 1 rating point is worth ln(10)/1600 points of score between
        # equally strong players. In the data the relationship is flatter: factor b from the
        # simple Mincer-Zarnowitz regression S = a + b E (same games). Therefore
        #   rating points = coefficient / (b * ln(10) / 1600).
        b = ols_cluster(d["s"], sm.add_constant(d[["e"]]), gruppen).params["e"]
        je_punkt = b * np.log(10) / 1600
        print(f"Effektgroesse (Niederlage gegenueber Sieg): Intervall [{m2.params['niederlage_vorher']:+.4f}, "
              f"{m1.params['niederlage_vorher']:+.4f}] = [{m2.params['niederlage_vorher'] / je_punkt:+.1f}, "
              f"{m1.params['niederlage_vorher'] / je_punkt:+.1f}] Wertungspunkte "
              f"(b = {b:.4f}, {je_punkt:.5f} Punkte je Wertungspunkt)")
        for name, m in [("(1)", m1), ("(2)", m2)]:
            lo, hi = m.conf_int().loc["niederlage_vorher"]
            print(f"  95-%-Konfidenzintervall {name}: [{lo:+.4f}, {hi:+.4f}] = "
                  f"[{lo / je_punkt:+.1f}, {hi / je_punkt:+.1f}] Wertungspunkte")

        schreibe_regressionstabelle(modelle, tempo, d["spieler"].nunique())


def sterne(p):
    return "^{***}" if p < 0.01 else "^{**}" if p < 0.05 else "^{*}" if p < 0.1 else ""


def schreibe_regressionstabelle(modelle, tempo, n_spieler):
    namen = list(modelle)
    variablen = []
    for m in modelle.values():
        variablen += [v for v in m.params.index if v not in variablen]
    z = [r"\begin{table}[htbp]", r"\centering",
         rf"\caption{{Regression of the game score on the forecast, {tempo}}}",
         rf"\label{{tab:reg_{tempo.lower()}}}",
         r"\begin{tabular}{l" + "c" * len(namen) + "}", r"\toprule",
         " & " + " & ".join(namen) + r" \\", r"\midrule"]
    for v in variablen:
        koef, fehler = [], []
        for m in modelle.values():
            if v in m.params:
                koef.append(f"${m.params[v]:.4f}{sterne(m.pvalues[v])}$")
                fehler.append(f"$({m.bse[v]:.4f})$")
            else:
                koef.append("")
                fehler.append("")
        z.append(LABELS.get(v, v) + " & " + " & ".join(koef) + r" \\")
        z.append(" & " + " & ".join(fehler) + r" \\")
    z += [r"\midrule",
          "Player fixed effects & " + " & ".join("Yes" if "FE" in n else "No" for n in namen) + r" \\",
          "Observations & " + " & ".join(f"{int(m.nobs):,}" for m in modelle.values()) + r" \\",
          f"Players & " + " & ".join(f"{n_spieler:,}" for _ in namen) + r" \\",
          r"\bottomrule", r"\end{tabular}", r"\medskip",
          r"\footnotesize Standard errors clustered by player in parentheses. "
          r"$^{*}p<0.1$, $^{**}p<0.05$, $^{***}p<0.01$.",
          r"\end{table}"]
    (TAB / f"regression_{tempo.lower()}.tex").write_text("\n".join(z), encoding="utf-8")


# ---------------------------------------------------------------------------
# 0. Distribution of the ratings
# ---------------------------------------------------------------------------
def wertungsverteilung(df):
    print("\n=== 0. Verteilung der Wertungen (Perzentile) ===")
    q = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    t = df.groupby("tempo")["r"].quantile(q).unstack()
    t.columns = [f"{int(x * 100)}%" for x in q]
    print(t.round(0).to_string())
    als_latex(t.round(0), "wertungen.tex", "Distribution of player ratings (percentiles)", "tab:ratings")


def filtere_wertung(df):
    if MIN_WERTUNG is None:
        print("\nKeine Wertungs-Untergrenze gesetzt (MIN_WERTUNG = None).")
        return df
    d = df[(df["r"] >= MIN_WERTUNG) & (df["r_geg"] >= MIN_WERTUNG)]
    print(f"\nWertungs-Untergrenze {MIN_WERTUNG}: {len(df) - len(d):,} von {len(df):,} Partien entfernt "
          f"({(len(df) - len(d)) / len(df):.1%}).")
    return d


# ---------------------------------------------------------------------------
# 5. Robustness
# ---------------------------------------------------------------------------
def robustheit(df_alle, df_haupt):
    print("\n=== 5. Robustheit: Koeffizient 'Niederlage vorher' ===")
    # New accounts: the data do not say whether an account is new. It can be recognised by
    # large rating changes (established players: about 6 points per game, new accounts 50
    # and more). The rating change of the previous game is recovered from the two forecasts:
    # rating before the previous game = r_geg + 400 * log10(E_v / (1 - E_v)).
    ev = df_haupt["e_vorher_wertung"].clip(1e-9, 1 - 1e-9)
    aenderung = df_haupt["r"] - (df_haupt["r_geg"] + 400 * np.log10(ev / (1 - ev)))
    varianten = {"Main sample": df_haupt,
                 "Without draws": df_haupt[df_haupt["s"] != 0.5],
                 f"Rating change <= {MAX_AENDERUNG}": df_haupt[aenderung.abs() <= MAX_AENDERUNG]}
    if MIN_WERTUNG is not None:
        varianten["Incl. low ratings"] = df_alle
    zeilen = []
    for name, dv in varianten.items():
        for tempo, d in dv.groupby("tempo"):
            d = d.dropna(subset=["e_vorher_wertung"])
            g = pd.factorize(d["spieler"])[0]
            m1 = ols_cluster(d["s"], sm.add_constant(d[X_VARS]), g)
            m2 = ols_cluster(d["s"], sm.add_constant(d[["e_vorher_wertung"] + X_VARS[1:]]), g)
            zeilen.append({"Sample": name, "Time control": tempo, "Games": len(d),
                           "(1) Naive": m1.params["niederlage_vorher"], "SE (1)": m1.bse["niederlage_vorher"],
                           "(2) Lagged rating": m2.params["niederlage_vorher"],
                           "SE (2)": m2.bse["niederlage_vorher"]})
    t = pd.DataFrame(zeilen)
    print(t.round(4).to_string(index=False))
    als_latex(t.round(4), "robustheit.tex", "Robustness: coefficient of a loss in the previous game",
              "tab:robust", index=False)


# ---------------------------------------------------------------------------
# 6. Support for the bounds condition with the average rating
# ---------------------------------------------------------------------------
def bedingung_mittelwertung(df):
    """Checks the bounds condition 0 <= Delta* <= Delta on average.

    The true strength is unknown. As a rough stand-in we use the player's AVERAGE rating
    over all their games in the month (per time control): a single lucky or unlucky game
    hardly moves it. For games after a loss (and, mirrored, after a win) we compare
        Delta   = mean(lagged rating - current rating)   (rating change of the previous game)
        Abstand = mean(average rating - current rating)
    and report the position  Lage = Abstand / Delta.
    Lage = 0: average rating equals the current rating (naive forecast correct),
    Lage = 1: average rating equals the lagged rating (lagged forecast correct),
    between 0 and 1: the average rating lies between the two ratings, as the condition requires.
    Only a support, not a proof: the average also contains later games and any trend
    in the player's strength during the month.
    """
    print("\n=== 6. Bedingung der Schranken: Lage der mittleren Wertung ===")
    d = df.copy()
    d["r_mittel"] = d.groupby(["spieler", "tempo"])["r"].transform("mean")
    d = d.dropna(subset=["e_vorher_wertung"])
    ev = d["e_vorher_wertung"].clip(1e-9, 1 - 1e-9)
    d["r_lag"] = d["r_geg"] + 400 * np.log10(ev / (1 - ev))  # rating before the previous game
    zeilen = []
    for tempo, dt in d.groupby("tempo"):
        for vorige in ["Niederlage", "Sieg"]:
            x = dt[dt["vorige"] == vorige]
            delta = (x["r_lag"] - x["r"]).mean()
            abstand = (x["r_mittel"] - x["r"]).mean()
            zeilen.append({"Time control": tempo,
                           "Previous game": "Loss" if vorige == "Niederlage" else "Win",
                           "Games": len(x),
                           "Lagged minus current": delta,
                           "Average minus current": abstand,
                           "Position": abstand / delta})
    t = pd.DataFrame(zeilen)
    print(t.round(2).to_string(index=False))
    als_latex(t.round(2), "bedingung_mittelwertung.tex",
              "Position of the average rating between the current and the lagged rating",
              "tab:avg-rating", index=False)


# ---------------------------------------------------------------------------
# 7. Multi-game tilt (exploratory)
# ---------------------------------------------------------------------------
def mehrere_partien(df):
    """Does the shortfall build up over several games? (exploratory, not part of H1/H2)

    Only games whose previous SERIE+1 games (see daten_vorbereiten.py) lie in one session.
    Added regressor: punkte_serie = mean score in games t-2 ... t-(SERIE+1), i.e. the games
    BEFORE the previous game. The previous game itself stays in as Loss/Draw dummies.
    Coefficient g of punkte_serie:
        g > 0: a bad run before the previous game lowers the score further (tilt builds up),
        g = 0: only the previous game matters.
    Two versions, as for the main regressions:
        (1) naive: current rating. Regression to the mean pushes g DOWN (an unlucky run
            leaves the rating too low, so the player then scores above the forecast).
        (2) lagged: rating before the whole sequence (before game t-(SERIE+1)); removes the
            rating changes of all these games and pushes g UP if the rating reacts too strongly.
    """
    if "punkte_serie" not in df.columns:
        print("\nHinweis: Datensatz ohne Spalten fuer mehrere Partien (daten_vorbereiten.py neu laufen lassen).")
        return
    print("\n=== 7. Mehrere Partien (explorativ): Punkte in den Partien vor der vorigen ===")
    zeilen = []
    for tempo, d in df.groupby("tempo"):
        d = d[d["serie_ok"] == 1].dropna(subset=["e_vorher_wertung", "e_vor_serie", "punkte_serie"])
        g = pd.factorize(d["spieler"])[0]
        andere = ["niederlage_vorher", "remis_vorher", "punkte_serie", "gegner_niederlage_vorher", "weiss"]
        m1 = ols_cluster(d["s"], sm.add_constant(d[["e"] + andere]), g)
        m2 = ols_cluster(d["s"], sm.add_constant(d[["e_vor_serie"] + andere]), g)
        for name, m in [("(1) Naive", m1), ("(2) Rating before sequence", m2)]:
            zeilen.append({"Time control": tempo, "Model": name, "Games": len(d),
                           "Loss (previous)": m.params["niederlage_vorher"],
                           "SE loss": m.bse["niederlage_vorher"],
                           "Score earlier games": m.params["punkte_serie"],
                           "SE score": m.bse["punkte_serie"]})
    t = pd.DataFrame(zeilen)
    print(t.round(4).to_string(index=False))
    als_latex(t.round(4), "mehrere_partien.tex",
              "Multi-game tilt (exploratory): coefficients of a previous loss and of the mean "
              "score in the games before the previous game", "tab:multi-game", index=False)


# ---------------------------------------------------------------------------
# 8. Robustness: recalibrated forecast S - E_hat
# ---------------------------------------------------------------------------
def rekalibriert(df):
    """Effect of a previous loss after removing the miscalibration of the forecast.

    E_hat is the CORP curve (isotonic regression of S on the forecast, per time control),
    i.e. the forecast recalibrated with the same data. Then the "surprise" S - E_hat is
        (a) without controls: compared after a loss and after a win (regression on the
            Loss/Draw dummies only = difference in means),
        (b) with controls: regressed on Loss, Draw, opponent's loss and colour.
    "Nonparametric" refers to the recalibration (CORP curve instead of a + bE); the
    parametric recalibration a + bE, estimated in ONE step, is the main regression (4.).
    Both with the current rating (naive) and with the lagged rating. As suggested by the
    supervisor (30 Nov 2026); in-sample recalibration, so statistically not clean, used
    as a robustness check only.
    """
    print("\n=== 8. Robustheit: rekalibrierte Prognose S - E_hat (CORP) ===")
    zeilen = []
    for tempo, d in df.groupby("tempo"):
        d = d.dropna(subset=["e_vorher_wertung"]).copy()
        g = pd.factorize(d["spieler"])[0]
        for name, spalte in [("Naive", "e"), ("Lagged rating", "e_vorher_wertung")]:
            _, _, _, e_hat = corp_kurve(d[spalte], d["s"])
            y = d["s"] - e_hat
            for art, xs in [("(a) without controls", ["niederlage_vorher", "remis_vorher"]),
                            ("(b) with controls", X_VARS[1:])]:
                m = ols_cluster(y, sm.add_constant(d[xs]), g)
                zeilen.append({"Time control": tempo, "Forecast": name, "Version": art,
                               "Games": len(d),
                               "Loss (previous)": m.params["niederlage_vorher"],
                               "SE": m.bse["niederlage_vorher"]})
    t = pd.DataFrame(zeilen)
    print(t.round(4).to_string(index=False))
    als_latex(t.round(4), "rekalibriert.tex",
              "Robustness: effect of a previous loss on the recalibrated surprise $S - \\hat E$",
              "tab:recalibrated", index=False)


if __name__ == "__main__":
    df_alle = lade_daten()
    hat_wertungen = "r" in df_alle.columns
    if hat_wertungen:
        wertungsverteilung(df_alle)
        df = filtere_wertung(df_alle)
    else:
        print("\nHinweis: Dieser Datensatz enthaelt noch keine Wertungen (alte Version).")
        df = df_alle
    deskriptiv(df)
    brier_und_reliability(df)
    mincer_zarnowitz(df)
    regressionen(df)
    robustheit(df_alle, df)
    if hat_wertungen:
        bedingung_mittelwertung(df)
    mehrere_partien(df)
    rekalibriert(df)
    print(f"\nFertig. Diagramme in 'figures/{FIG.name}', LaTeX-Tabellen in 'tables/{TAB.name}'.")
