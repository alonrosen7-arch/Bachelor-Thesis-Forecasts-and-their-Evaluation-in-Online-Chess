"""
Helper for the author's thesis files, NOT part of the analysis (it computes nothing and is
not frozen by the test plan). It only works inside the thesis project, where the repository
is the folder 'code' next to the thesis folders 'tables' and 'figures'.

Step 3: copy the results of one month into the thesis (added 30 Nov 2026).

After  python analyse.py <data set>  has run, this script copies
  tables/<month>/zahlen.tex      -> ../tables/zahlen_<month>.tex   (all numbers, see analyse.py)
  figures/<month>/corp_*.pdf     -> ../figures/corp_*_<name>.pdf   (CORP reliability diagrams)
  tables/<month>/zahlen_zeit.tex -> ../tables/zahlen_zeit_<month>.tex (time analysis, zeit_abbildung.py)
  figures/<month>/zeit_beide.pdf -> ../figures/zeit_beide_<name>.pdf (time analysis)
where <name> is "maerz" for 2025-03, "april" for 2025-04 and "mai" for 2025-05 (confirmation
month since 19 Dec 2026); these are the file names the thesis uses.

The thesis prints a number with  \\Z{<month>}{<name>}  (defined in main.tex); a number that
is missing is shown as a red marker, so nothing is silently left over.

Run:
    python uebernehmen.py 2025-03
    python uebernehmen.py 2025-04
    python uebernehmen.py 2025-05
"""

import shutil
import sys
from pathlib import Path

ORDNER = Path(__file__).resolve().parent
THESIS = ORDNER.parent
NAMEN = {"2025-03": "maerz", "2025-04": "april", "2025-05": "mai"}  # May added 19 Dec 2026
ABBILDUNGEN = ["corp_blitz", "corp_bullet", "zeit_beide"]  # zeit_beide added 17 Dec 2026

if len(sys.argv) != 2 or sys.argv[1] not in NAMEN:
    sys.exit(f"Aufruf: python uebernehmen.py <Monat>, Monat einer von {list(NAMEN)}")
monat = sys.argv[1]
name = NAMEN[monat]

quelle = ORDNER / "tables" / monat / "zahlen.tex"
if not quelle.exists():
    sys.exit(f"{quelle} fehlt. Bitte zuerst analyse.py fuer {monat} laufen lassen.")
ziel = THESIS / "tables" / f"zahlen_{monat}.tex"
shutil.copyfile(quelle, ziel)
n = sum(1 for zeile in quelle.read_text(encoding="utf-8").splitlines() if zeile.startswith(r"\Zdef"))
print(f"{n} Zahlen -> tables/{ziel.name}")

# numbers of the time analysis (zeit_abbildung.py, added 17 Dec 2026)
q = ORDNER / "tables" / monat / "zahlen_zeit.tex"
if q.exists():
    shutil.copyfile(q, THESIS / "tables" / f"zahlen_zeit_{monat}.tex")
    print(f"{q.name} -> tables/zahlen_zeit_{monat}.tex")
else:
    print(f"WARNUNG: {q} fehlt (zeit_abbildung.py laufen lassen)")

for abb in ABBILDUNGEN:
    q = ORDNER / "figures" / monat / f"{abb}.pdf"
    if not q.exists():
        print(f"WARNUNG: {q} fehlt")
        continue
    z = THESIS / "figures" / f"{abb}_{name}.pdf"
    shutil.copyfile(q, z)
    print(f"{q.name} -> figures/{z.name}")

# Elo constant and Elo curve (konstante_abbildung.py, elo_kurve_abbildung.py); since 21 Dec
# 2026 these scripts write into figures/<month>/ and tables/<month>/ like the others. The
# thesis uses them without a month in the file name (only from the exploration month).
for q in [ORDNER / "tables" / monat / "konstante.tex"] + [
        ORDNER / "figures" / monat / f"{a}_{t}.{e}"
        for a in ("konstante", "elo_kurve") for t in ("blitz", "bullet") for e in ("pdf", "png")] + [
        ORDNER / "figures" / monat / "sessions.pdf"]:  # sessions figure (Appendix E.1)
    if q.exists():
        z = THESIS / q.parent.parent.name / q.name
        shutil.copyfile(q, z)
        print(f"{q.name} -> {q.parent.parent.name}/{z.name}")

print("Fertig. Jetzt kompilieren und die roten Markierungen (fehlende Zahlen) pruefen.")
