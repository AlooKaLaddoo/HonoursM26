"""
Figure 3 (element heatmaps, broadband weighted correlation f01) split into one figure per hemispheric category of edge:
L-L, R-R, L-R, L-M, R-M, M-M (L left, R right, M midline).

Each figure keeps the layout of Figure 3 in paper_figures.py: ses-1 (A) above ses-2 (B), infant pairs sorted by
age difference, the twin pair marked, the same colour scale (J from 0 to 1) and cyan lines between region pairs.
Because each figure has few edges, every column is labelled with its edge, and the region pair is written above
the top panel.

The full Figure 3 is unchanged. Output goes to figures_paper/Figure_3_by_hemisphere/.
Run: uv run python analysis_pipeline/figure3_by_hemisphere.py
"""
import importlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

if __package__ is None or __package__ == "":
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from analysis_pipeline.config import OUTPUT_TENSORS_DIR, PAPER_FIGURES_DIR, SESSIONS, SUBJECT_IDS
else:
    from .config import OUTPUT_TENSORS_DIR, PAPER_FIGURES_DIR, SESSIONS, SUBJECT_IDS

pf = importlib.import_module("analysis_pipeline.paper_figures")   # paper styling (rcParams), panel letters
fig9 = importlib.import_module("analysis_pipeline.09_generate_figures")

OUT_DIR = PAPER_FIGURES_DIR / "Figure_3_by_hemisphere"
CATEGORY_NAMES = {
    "L-L": "left–left", "R-R": "right–right", "L-R": "left–right",
    "L-M": "left–midline", "R-M": "right–midline", "M-M": "midline–midline",
}


def figure_3_category(category: str, ages_days, fid: str = "f01"):
    labels, groups, _within, _order = fig9.element_info(fid)
    cols = np.where(np.array(fig9.hemi_category(fid)) == category)[0]   # keeps the region-pair order of Figure 3
    labels, groups = np.asarray(labels)[cols], groups[cols]
    starts = [i for i in range(len(groups)) if i == 0 or groups[i] != groups[i - 1]]
    ends = starts[1:] + [len(groups)]

    p_idx, q_idx = np.triu_indices(len(SUBJECT_IDS), k=1)
    twin_pair = next(k for k, (i, j) in enumerate(zip(p_idx, q_idx))
                     if {SUBJECT_IDS[i], SUBJECT_IDS[j]} == set(fig9.TWIN_IDS))

    fig = plt.figure(figsize=(pf.TEXT_WIDTH, 7.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 0.022], hspace=0.06, wspace=0.11)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0], sharex=ax_top)
    cax = fig.add_subplot(gs[:, 1])

    for letter, ax, ses in zip("AB", (ax_top, ax_bot), SESSIONS):
        J = np.load(OUTPUT_TENSORS_DIR / f"J_pair_{fid}_{ses}.npy")[:, cols]
        dage = np.array([abs(ages_days[SUBJECT_IDS[i]][ses] - ages_days[SUBJECT_IDS[j]][ses])
                         for i, j in zip(p_idx, q_idx)])
        order_rows = np.argsort(dage, kind="stable")
        im = ax.imshow(J[order_rows], aspect="auto", cmap="hot", vmin=0.0, vmax=1.0, interpolation="nearest")
        for s in starts[1:]:
            ax.axvline(s - 0.5, color="cyan", linewidth=0.8)
        twin_row = int(np.where(order_rows == twin_pair)[0][0])
        ax.axhline(twin_row, color="#00D000", linewidth=1.2)
        ax.annotate("twins", xy=(1.0, twin_row), xycoords=("axes fraction", "data"), xytext=(3, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=7, color="#008A00")
        n = len(order_rows)
        ax.set_yticks([0, 49, 99, 149, n - 1])
        ax.set_yticklabels(["1", "50", "100", "150", f"{n}"])
        ax.set_ylabel(f"Infant pairs at {ses}\n(by age difference)")
        pf.panel_letter(ax, letter, dx=-0.075, dy=0.97)

    # Region pair of each group of columns, above the top panel
    top = ax_top.secondary_xaxis("top")
    top.set_xticks([(s + e - 1) / 2 for s, e in zip(starts, ends)])
    top.set_xticklabels([groups[s].replace("-", "–") for s in starts], rotation=90)
    top.tick_params(length=0)
    top.set_xlabel("Region pair")

    plt.setp(ax_top.get_xticklabels(), visible=False)
    ax_top.tick_params(axis="x", length=0)
    ax_bot.set_xticks(np.arange(len(cols)))
    ax_bot.set_xticklabels([lab.replace("-", "–") for lab in labels], rotation=90, fontsize=7)
    ax_bot.set_xlabel("Edge")
    fig.suptitle(f"{category.replace('-', '–')} edges ({CATEGORY_NAMES[category]}, {len(cols)} edges)",
                 fontsize=9, y=0.995)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Weighted Jaccard similarity $J(e)$")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"Figure_3_Element_Heatmaps_{category.replace('-', '')}"
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"  saved {stem} ({len(cols)} edges)")


def main():
    plt.rcParams.update(pf.PAPER_RC)
    dev_mod = importlib.import_module("analysis_pipeline.06_developmental_and_twins")
    _, ages_days = dev_mod.load_exact_subject_ages()
    print(f"Writing per-category Figure 3 heatmaps to {OUT_DIR}")
    for category in fig9.HEMI_CATEGORIES["edge"]:
        figure_3_category(category, ages_days)


if __name__ == "__main__":
    main()
