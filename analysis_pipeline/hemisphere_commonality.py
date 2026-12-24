"""
Commonality of the edges of the broadband weighted correlation (f01) by hemispheric category, with and without
regard to electrode distance. Descriptive only: no test is made, because the 171 edges are not independent.

Reads Table T2 (tables/Table_T2_Element_Results.csv: C_1(e), C_2(e), electrode distance and hemispheric category of
every edge) and writes tables/Table_T2c_Hemispheric_Commonality.csv (.md) with three blocks:
  1. category    per hemispheric category (L-L, R-R, L-R, L-M, R-M, M-M): number of edges, mean C_1(e), C_2(e) and
                 C(e) = (C_1(e) + C_2(e)) / 2, mean distance, and mean residual of C(e) after a least-squares line of
                 C(e) on distance fitted to all 171 edges (positive: more alike than expected from the distance)
  2. distance    within-hemisphere (L-L and R-R) against left-right (L-R) edges in 50 mm distance bins
  3. homologous  left-right edges between mirror-image electrodes (Fp1-Fp2, F3-F4, F7-F8, C3-C4, T3-T4, T5-T6,
                 P3-P4, O1-O2) against the other left-right edges
Run after 08_export_tables.py: uv run python analysis_pipeline/hemisphere_commonality.py
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from analysis_pipeline.config import TABLES_DIR
else:
    from .config import TABLES_DIR

export = importlib.import_module("analysis_pipeline.08_export_tables")   # df_to_markdown, as for the other tables
FID = "f01"
CATEGORIES = ["L-L", "R-R", "L-R", "L-M", "R-M", "M-M"]
HOMOLOGOUS = {frozenset(p) for p in [("Fp1", "Fp2"), ("F3", "F4"), ("F7", "F8"), ("C3", "C4"), ("T3", "T4"),
                                     ("T5", "T6"), ("P3", "P4"), ("O1", "O2")]}
DIST_BINS = [(50, 100), (100, 150), (150, 200)]
DIST = "Euclidean Distance (mm)"


def summary(block: str, label: str, d: pd.DataFrame) -> dict:
    return {"Block": block, "Group": label, "n edges": len(d),
            "Mean C_1(e)": round(d["C_1(e)"].mean(), 4), "Mean C_2(e)": round(d["C_2(e)"].mean(), 4),
            "Mean C(e)": round(d["C"].mean(), 4), "Mean distance (mm)": round(d[DIST].mean(), 1),
            "Mean residual of C(e) on distance": round(d["residual"].mean(), 4)}


def main():
    t2 = pd.read_csv(TABLES_DIR / "Table_T2_Element_Results.csv")
    t = t2[t2["Feature ID"] == FID].copy()
    t["C"] = (t["C_1(e)"] + t["C_2(e)"]) / 2
    slope, intercept = np.polyfit(t[DIST], t["C"], 1)
    t["residual"] = t["C"] - (slope * t[DIST] + intercept)
    t["homologous"] = t["Element"].map(lambda e: frozenset(e.split("-")) in HOMOLOGOUS)

    rows = [summary("category", c, t[t["Hemisphere"] == c]) for c in CATEGORIES]
    same, lr = t[t["Hemisphere"].isin(["L-L", "R-R"])], t[t["Hemisphere"] == "L-R"]
    for lo, hi in DIST_BINS:
        for label, d in (("L-L and R-R", same), ("L-R", lr)):
            rows.append(summary("distance", f"{label}, {lo}-{hi} mm", d[(d[DIST] >= lo) & (d[DIST] < hi)]))
    rows.append(summary("homologous", "L-R, homologous", lr[lr["homologous"]]))
    rows.append(summary("homologous", "L-R, other", lr[~lr["homologous"]]))
    out = pd.DataFrame(rows)

    note = (f"Feature {FID}; C(e) = (C_1(e) + C_2(e)) / 2. Residual: C(e) minus the least-squares line on distance "
            f"over all {len(t)} edges (C(e) = {intercept:.4f} {slope:+.6f} x distance in mm). Descriptive only.")
    out.to_csv(TABLES_DIR / "Table_T2c_Hemispheric_Commonality.csv", index=False)
    (TABLES_DIR / "Table_T2c_Hemispheric_Commonality.md").write_text(export.df_to_markdown(out) + "\n\n" + note + "\n")
    print(out.to_string(index=False))
    print(note)
    print(f" -> saved {TABLES_DIR / 'Table_T2c_Hemispheric_Commonality.csv'} (.csv & .md)")


if __name__ == "__main__":
    main()
