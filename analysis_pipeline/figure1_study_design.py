"""
Figure 1 (manuscript): data-free schematic of the study design ("Results section plan", Section 3).

Two recordings per infant (ses-1, ses-2), each drawn as its K annotated NREM N2 epochs (second half shaded), and the
four comparisons drawn as arrows between recordings:
  U_1, U_2   different infants, same session (universality)
  W_s, O_s   first vs second half of the same recording (within-recording stability), against the first half of
             one infant vs the second half of another (matched baseline, dashed)
  I_self     the same infant across sessions
  I_others   different infants across sessions
The comparison names are left to the figure legend in the manuscript.

Every number on the figure (N, K, epoch length, median ages and interval) is read from config.py and the BIDS
*_scans.tsv files, as in 06_developmental_and_twins.py; nothing is typed in by hand. Months are days / 30.4375,
as in the manuscript. Standalone: it is not part of run_full_analysis.py and needs no results files.

Output: figures_paper/Figure_1_Study_Design.pdf and .png (600 DPI); paper_figures.py calls it with the same paths.
Run:    uv run python analysis_pipeline/figure1_study_design.py
"""
import importlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

if __package__ is None or __package__ == "":
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from analysis_pipeline.config import EPOCH_SECONDS, N_EPOCHS, PAPER_FIGURES_DIR, SESSIONS, SUBJECT_IDS
else:
    from .config import EPOCH_SECONDS, N_EPOCHS, PAPER_FIGURES_DIR, SESSIONS, SUBJECT_IDS

DAYS_PER_MONTH = 30.4375  # 365.25 / 12, the conversion used in the manuscript

# Times-like text and mathematics, to match the manuscript (newtx); sizes for a figure printed at text width
# The same sans-serif font as the other manuscript figures (paper_figures.py)
SCHEMATIC_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "font.size": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

INK = "black"
GREY = "#555555"
HALF_FILL = ("white", "#BDBDBD")   # epochs 1..K/2 and K/2+1..K


def cohort_numbers() -> dict:
    """N, K, epoch length, median age per session and median interval (months) of the cohort."""
    dev_mod = importlib.import_module("analysis_pipeline.06_developmental_and_twins")
    _, ages_days = dev_mod.load_exact_subject_ages()
    age = {ses: np.array([ages_days[s][ses] for s in SUBJECT_IDS]) for ses in SESSIONS}
    if any(np.isnan(a).any() for a in age.values()):
        raise ValueError("Missing age_acq_time for at least one recording")
    interval = age[SESSIONS[1]] - age[SESSIONS[0]]
    return {
        "N": len(SUBJECT_IDS),
        "K": N_EPOCHS,
        "epoch_s": EPOCH_SECONDS,
        "median_age_months": {ses: float(np.median(a)) / DAYS_PER_MONTH for ses, a in age.items()},
        "median_interval_months": float(np.median(interval)) / DAYS_PER_MONTH,
    }


def draw_recording(ax, x0: float, y0: float, K: int, w: float, h: float) -> dict:
    """K epoch boxes from (x0, y0); returns the anchor points used by the arrows."""
    for k in range(K):
        ax.add_patch(Rectangle((x0 + k * w, y0), w, h, facecolor=HALF_FILL[k >= K // 2],
                               edgecolor=INK, linewidth=0.5, zorder=2))
    half = K // 2 * w
    return {
        "x0": x0, "x1": x0 + K * w, "y0": y0, "y1": y0 + h, "yc": y0 + h / 2,
        "first": x0 + half / 2, "second": x0 + 1.5 * half,
    }


def arrow(ax, p, q, rad=0.0, both=False, dashed=False, lw=0.8, color=INK):
    ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle=("<|-|>" if both else "-|>"), mutation_scale=7, color=color, linewidth=lw,
        linestyle=((0, (3, 2)) if dashed else "-"), connectionstyle=f"arc3,rad={rad}",
        shrinkA=1.5, shrinkB=1.5, zorder=4))


def label(ax, x, y, text, ha="center", va="center", size=10):
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, zorder=5,
            bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none"))


def generate_figure_schematic(out_dir: Path = PAPER_FIGURES_DIR, stem: str = "Figure_1_Study_Design"):
    with plt.rc_context(SCHEMATIC_RC):
        _draw_schematic(out_dir, stem)


def _draw_schematic(out_dir: Path, stem: str):
    nums = cohort_numbers()
    K = nums["K"]
    w, h = 0.25, 0.42
    xs = {SESSIONS[0]: 1.2, SESSIONS[1]: 6.6}
    ys = {"a": 3.0, "b": 0.9}
    L = K * w

    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    rec = {(i, s): draw_recording(ax, xs[s], ys[i], K, w, h) for i in ys for s in SESSIONS}

    # Session headers and the interval between sessions
    for s in SESSIONS:
        xc = xs[s] + L / 2
        ax.text(xc, 5.05, s, ha="center", va="bottom", fontsize=9.5, family="monospace")
        ax.text(xc, 4.75, f"median age {nums['median_age_months'][s]:.1f} months", ha="center", va="center",
                fontsize=8.5, color=GREY)
    xa, xb = xs[SESSIONS[0]] + L + 0.45, xs[SESSIONS[1]] - 0.45
    arrow(ax, (xa, 4.75), (xb, 4.75), lw=0.6, color=GREY)
    ax.text((xa + xb) / 2, 4.9, f"median interval\n{nums['median_interval_months']:.1f} months", ha="center",
            va="bottom", fontsize=8.5, color=GREY, linespacing=1.0)

    # Infant labels and the rest of the cohort
    for i, y in ys.items():
        ax.text(0.45, y + h / 2, f"infant ${i}$", ha="right", va="center", fontsize=9)
    ax.text(0.45, 0.05, f"$N = {nums['N']}$ infants", ha="right", va="center", fontsize=8.5, color=GREY)
    for s in SESSIONS:
        ax.text(xs[s] + L / 2, 0.05, r"$\vdots$", ha="center", va="center", fontsize=10, color=GREY)

    # Epoch indices under infant b at ses-2 (clear of all arrows)
    r = rec[("b", SESSIONS[1])]
    for k in (1, K // 2, K // 2 + 1, K):
        ax.text(r["x0"] + (k - 0.5) * w, r["y0"] - 0.06, f"{k}", ha="center", va="top", fontsize=6.5, color=GREY)
    ax.text((r["x0"] + r["x1"]) / 2, r["y0"] - 0.36, f"epochs $k = 1, \\ldots, {K}$ ({nums['epoch_s']:g} s each)",
            ha="center", va="top", fontsize=8, color=GREY)

    # U_s: different infants, same session
    for s, side, sub in ((SESSIONS[0], "x0", "1"), (SESSIONS[1], "x1", "2")):
        ra, rb = rec[("a", s)], rec[("b", s)]
        x = ra[side] + (-0.2 if side == "x0" else 0.2)
        arrow(ax, (x, ra["y0"]), (x, rb["y1"]), both=True)
        ax.text(x + (-0.08 if side == "x0" else 0.08), (ra["y0"] + rb["y1"]) / 2, f"$U_{sub}$",
                ha=("right" if side == "x0" else "left"), va="center", fontsize=10)

    # W_s and O_s within ses-1
    ra, rb = rec[("a", SESSIONS[0])], rec[("b", SESSIONS[0])]
    arrow(ax, (ra["first"], ra["y1"]), (ra["second"], ra["y1"]), rad=-0.45)
    ax.text((ra["first"] + ra["second"]) / 2, ra["y1"] + 0.52, "$W_1$", ha="center", va="bottom", fontsize=10)
    arrow(ax, (ra["first"], ra["y0"]), (rb["second"], rb["y1"]), dashed=True)
    label(ax, (ra["first"] + rb["second"]) / 2 + 0.05, (ra["y0"] + rb["y1"]) / 2, "$O_1$")

    # I_self: same infant across sessions; I_others: different infants across sessions
    xl, xr = xs[SESSIONS[0]] + L + 0.08, xs[SESSIONS[1]] - 0.08
    for i in ys:
        arrow(ax, (xl, rec[(i, SESSIONS[0])]["yc"]), (xr, rec[(i, SESSIONS[1])]["yc"]))
    ax.text((xl + xr) / 2, rec[("a", SESSIONS[0])]["yc"] + 0.1, r"$I_{\mathrm{self}}$", ha="center",
            va="bottom", fontsize=10)
    dy = 0.13
    arrow(ax, (xl, rec[("a", SESSIONS[0])]["yc"] - dy), (xr, rec[("b", SESSIONS[1])]["yc"] + dy))
    arrow(ax, (xl, rec[("b", SESSIONS[0])]["yc"] + dy), (xr, rec[("a", SESSIONS[1])]["yc"] - dy))
    ym = (rec[("a", SESSIONS[0])]["yc"] + rec[("b", SESSIONS[0])]["yc"]) / 2
    ax.text((xl + xr) / 2 + 0.5, ym, r"$I_{\mathrm{others}}$", ha="left", va="center", fontsize=10)

    ax.set_xlim(-0.5, 11.0)
    ax.set_ylim(-0.25, 5.6)
    ax.set_aspect("equal")
    ax.axis("off")

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_dir / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"N = {nums['N']}, K = {nums['K']}, epoch = {nums['epoch_s']} s, median ages (months) = "
          f"{ {s: round(v, 2) for s, v in nums['median_age_months'].items()} }, "
          f"median interval = {nums['median_interval_months']:.2f} months")
    print(f"  saved {stem} ({out_dir})")


if __name__ == "__main__":
    generate_figure_schematic()
