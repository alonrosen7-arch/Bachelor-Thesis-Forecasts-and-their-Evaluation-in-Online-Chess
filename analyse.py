"""
Schritt 2: Die eigentliche Analyse (beliebig oft ausfuehrbar, dauert nur kurz).

Liest den Analysedatensatz aus Schritt 1 und erzeugt, getrennt fuer Bullet und Blitz:
  0. Verteilung der Wertungen (um eine Untergrenze MIN_WERTUNG festzulegen)
  1. Deskriptive Statistik
  2. Brier-Score und CORP-Reliability-Diagramm mit Zerlegung (nach Niederlage vs. nach Sieg)
  3. Einfache Mincer-Zarnowitz-Regression S = a + b E (Kalibrierung)
  4. Regressionen: (1) naiv, (2) bereinigt mit der Wertung vor der vorigen Partie,
     dazu die Haupttests H1 und H2 laut Testplan
  5. Robustheit: mit niedrigen Wertungen, ohne Remis, ohne grosse Wertungsspruenge (neue Konten)

Ergebnisse: Ausgabe im Terminal, Diagramme im Ordner "figures/<Monat>",
LaTeX-Tabellen im Ordner "tables/<Monat>" (direkt in Overleaf hochladbar).

Starten:
    python analyse.py                              # nimmt den neuesten Analysedatensatz
    python analyse.py analysedaten_2025-03.parquet

Pakete (einmalig):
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

from corp import corp_zerlegung, diagramm_rahmen, histogramm, zeichne_corp, zerlegung_text

ORDNER = Path(__file__).resolve().parent
# FIG und TAB werden in lade_daten() je Datensatz gesetzt, z. B. figures/2025-03 und tables/2025-03
FIG = ORDNER / "figures"
TAB = ORDNER / "tables"

# Optional: zusaetzliche Spalte mit Spieler-Fixed-Effects (nur als Vergleich).
# Achtung: Simulationen zeigen, dass Fixed Effects die Regression zur Mitte NICHT bereinigen.
MIT_FIXED_EFFECTS = False

# Untergrenze fuer die Wertung (beide Spieler). None = keine Grenze.
# Erst nach einem Blick auf Abschnitt 0 (Verteilung der Wertungen) festlegen, z. B. 1000.
MIN_WERTUNG = 1000

# Robustheit "ohne neue Konten": nur Partien, vor denen sich die Wertung des Spielers um
# hoechstens so viele Punkte geaendert hat (siehe robustheit()).
MAX_AENDERUNG = 15


def als_latex(tab, datei, caption, label, index=True):
    """Schreibt eine Tabelle als LaTeX (booktabs), ohne Zusatzpakete."""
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
    df["u"] = df["s"] - df["e"]  # Ueberraschung: Ergebnis minus Prognose
    df["vorige"] = np.select(
        [df["niederlage_vorher"] == 1, df["remis_vorher"] == 1], ["Niederlage", "Remis"], "Sieg"
    )
    return df


# ---------------------------------------------------------------------------
# 1. Deskriptive Statistik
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
# 2. Brier-Score und Reliability Diagram
# ---------------------------------------------------------------------------
def brier_und_reliability(df):
    print("\n=== 2. Brier-Score und CORP-Reliability-Diagramme (kleiner Brier = besser) ===")
    print("Prognose alt = aktuelle Wertung, Prognose neu = Wertung vor der vorigen Partie")
    zeilen = []
    for tempo, d in df.groupby("tempo"):
        d = d.dropna(subset=["e_vorher_wertung"])  # beide Prognosen auf denselben Partien vergleichen
        for gruppe in ["alle", "Niederlage", "Sieg"]:
            dd = d if gruppe == "alle" else d[d["vorige"] == gruppe]
            alt = ((dd["s"] - dd["e"]) ** 2).mean()
            neu = ((dd["s"] - dd["e_vorher_wertung"]) ** 2).mean()
            zeilen.append({"tempo": tempo, "vorige Partie": gruppe, "Partien": len(dd),
                           "Brier alt": alt, "Brier neu": neu, "Verbesserung": alt - neu})
    b = pd.DataFrame(zeilen)
    print(b.round(5).to_string(index=False))
    als_latex(b.round(5), "brier.tex", "Brier scores of the current-rating forecast (old) "
              "and the pre-loss-rating forecast (new)", "tab:brier", index=False)

    # CORP-Reliability-Diagramm (Dimitriadis, Gneiting und Jordan 2021): isotone Regression
    # von S auf E statt fester Bins, je Tempo getrennt nach Niederlage / Sieg in der vorigen
    # Partie. Details und Zerlegung des Brier-Scores: siehe corp.py.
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

    # Vergleich nach einer Niederlage: aktuelle Prognose vs. Prognose mit der Wertung vor der
    # Niederlage, ebenfalls als CORP-Diagramm
    for tempo, d in df.groupby("tempo"):
        dd = d[(d["vorige"] == "Niederlage")].dropna(subset=["e_vorher_wertung"])
        fig, ax = plt.subplots(figsize=(5, 5))
        diagramm_rahmen(ax, f"After a loss: current vs. pre-loss rating, {tempo}")
        zerlegungen = []
        for spalte, farbe, label in [("e", "#c0392b", "current rating"),
                                     ("e_vorher_wertung", "#1e8449", "pre-loss rating")]:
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
    """Ist der Unterschied der Brier-Scores (Pre-Loss minus aktuell) signifikant?

    Je Partie: d = (S - E_vorher)^2 - (S - E)^2. Der Mittelwert von d ist die Differenz
    der Brier-Scores. Getestet wird mean(d) = 0 durch eine Regression von d auf eine
    Konstante, Standardfehler nach Spieler geclustert (wie in den Regressionen).
    d > 0 heisst: die aktuelle Wertung prognostiziert besser.
    """
    print("\n=== 2b. Test: Brier(Pre-Loss) - Brier(aktuell) = 0 ===")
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


# (Die frueheren t-Tests wurden am 13.11.2026 entfernt: die Regressionen unten beantworten
#  dieselbe Frage mit Kontrollvariablen und geclusterten Standardfehlern.)


# ---------------------------------------------------------------------------
# 3. Kalibrierung: einfache Mincer-Zarnowitz-Regression S = a + b E
# ---------------------------------------------------------------------------
def mincer_zarnowitz(df):
    """Klassischer Kalibrierungstest: Regression des Ergebnisses NUR auf die Prognose.
    Kalibriert heisst a = 0 und b = 1. Standardfehler nach Spieler geclustert."""
    print("\n=== 3. Einfache Mincer-Zarnowitz-Regression S = a + b E (Kalibrierung) ===")
    for tempo, d in df.groupby("tempo"):
        d = d.dropna(subset=["e_vorher_wertung"])  # dieselben Partien wie in den Regressionen
        m = ols_cluster(d["s"], sm.add_constant(d[["e"]]), pd.factorize(d["spieler"])[0])
        f = m.f_test("const = 0, e = 1")
        print(f"{tempo:6s} a = {m.params['const']:.4f} (SE {m.bse['const']:.4f}), "
              f"b = {m.params['e']:.4f} (SE {m.bse['e']:.4f}), "
              f"F-Test a=0, b=1: F = {float(f.fvalue):.1f}, p = {float(f.pvalue):.4g}")


# ---------------------------------------------------------------------------
# 4. Regressionen
# ---------------------------------------------------------------------------
X_VARS = ["e", "niederlage_vorher", "remis_vorher", "gegner_niederlage_vorher", "weiss"]
LABELS = {"const": "Constant", "e": "Expected score $E$", "e_vorher_wertung": "Expected score (pre-loss rating)",
          "niederlage_vorher": "Loss in previous game", "remis_vorher": "Draw in previous game",
          "gegner_niederlage_vorher": "Opponent lost previous game", "weiss": "White"}


def ols_cluster(y, X, gruppen):
    return sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": gruppen})


def regressionen(df):
    print("\n=== 4. Regressionen (Standardfehler nach Spieler geclustert) ===")
    for tempo, d in df.groupby("tempo"):
        # beide Modelle auf denselben Partien schaetzen (nur Partien mit bekannter Wertungsaenderung)
        d = d.dropna(subset=["e_vorher_wertung"]).copy()
        gruppen = pd.factorize(d["spieler"])[0]
        modelle = {}

        # (1) naiv: erweiterte Mincer-Zarnowitz-Regression mit der aktuellen Wertung
        X1 = sm.add_constant(d[X_VARS])
        m1 = ols_cluster(d["s"], X1, gruppen)
        modelle["(1) Naive"] = m1
        mz = m1.f_test("const = 0, e = 1")

        # (2) bereinigt: Prognose mit der Wertung VOR der vorigen Partie.
        #     Damit steckt die Wertungsaenderung durch die vorige Partie (Pech oder Glueck)
        #     nicht in der Prognose -> Regression zur Mitte herausgerechnet.
        X2 = sm.add_constant(d[["e_vorher_wertung"] + X_VARS[1:]])
        m2 = ols_cluster(d["s"], X2, gruppen)
        modelle["(2) Pre-loss rating"] = m2

        # (3) optional: Spieler-Fixed-Effects (Within-Transformation), nur zum Vergleich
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

        # Haupttests laut Testplan (TESTPLAN_2025-04.md), beide in Modell (1), Niveau je 0.025:
        #   H1: c = c2 = 0 (vorige Niederlage UND voriges Remis haben keinen Einfluss), F-Test
        #   H2: c >= 0 gegen c < 0, einseitiger Test auf den Koeffizienten der Niederlage.
        #       c vergleicht Partien nach einer Niederlage mit Partien nach einem SIEG
        #       (Referenzgruppe) bei gleicher Prognose, nicht mit der Prognose selbst.
        h1 = m1.f_test("niederlage_vorher = 0, remis_vorher = 0")
        t_c = m1.tvalues["niederlage_vorher"]
        # einseitig: kleine Werte von c sprechen gegen H0; Normalverteilung wie bei den
        # geclusterten p-Werten von statsmodels
        p_h2 = stats.norm.cdf(t_c)
        print(f"HAUPTTEST H1 (c = c2 = 0):  F = {float(h1.fvalue):.2f}, p = {float(h1.pvalue):.4g}"
              f"  -> {'abgelehnt' if float(h1.pvalue) < 0.025 else 'nicht abgelehnt'} (Niveau 0.025)")
        print(f"HAUPTTEST H2 (c < 0, einseitig): t = {t_c:.2f}, p = {p_h2:.4g}"
              f"  -> {'abgelehnt' if p_h2 < 0.025 else 'nicht abgelehnt'} (Niveau 0.025)")

        # Effektgroesse in Wertungspunkten laut Testplan: mit der EMPIRISCHEN Steigung.
        # Laut Elo-Formel bringt 1 Wertungspunkt bei gleich starken Spielern ln(10)/1600 Punkte.
        # In den Daten ist der Zusammenhang flacher: Faktor b aus der einfachen
        # Mincer-Zarnowitz-Regression S = a + b E (gleiche Partien). Also
        #   Wertungspunkte = Koeffizient / (b * ln(10) / 1600).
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
# 0. Verteilung der Wertungen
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
# 5. Robustheit
# ---------------------------------------------------------------------------
def robustheit(df_alle, df_haupt):
    print("\n=== 5. Robustheit: Koeffizient 'Niederlage vorher' ===")
    # Neue Konten: Ob ein Konto neu ist, steht nicht in den Daten. Man erkennt es aber an
    # grossen Wertungsspruengen (etablierte Spieler: etwa 6 Punkte je Partie, neue Konten
    # 50 und mehr). Die Wertungsaenderung der vorigen Partie wird aus den beiden Prognosen
    # zurueckgerechnet: Wertung vor der vorigen Partie = r_geg + 400 * log10(E_v / (1 - E_v)).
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
                           "(2) Pre-loss rating": m2.params["niederlage_vorher"],
                           "SE (2)": m2.bse["niederlage_vorher"]})
    t = pd.DataFrame(zeilen)
    print(t.round(4).to_string(index=False))
    als_latex(t.round(4), "robustheit.tex", "Robustness: coefficient of a loss in the previous game",
              "tab:robust", index=False)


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
    print(f"\nFertig. Diagramme in 'figures/{FIG.name}', LaTeX-Tabellen in 'tables/{TAB.name}'.")
