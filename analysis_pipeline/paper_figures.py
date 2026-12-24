"""
Manuscript figures (Figures 1-7 of the paper), drawn at print size for a page of text width, into figures_paper/.

The same results as the Phase 9 figures (09_generate_figures.py, which is unchanged and still writes figures/), redrawn
for the paper:
  - every figure is drawn at its printed width (TEXT_WIDTH inches), so the font sizes set below are the sizes on
    the page; tick labels and legends are no smaller than 7 pt
  - feature labels read "F01: Broadband weighted correlation" (no element counts; those go in the legends)
  - panels that show the same quantity share their axes, with tick labels only on the outer panels, which leaves
    more room for the data
  - one sans-serif font and plain (non-bold) axis labels throughout

  Figure 1  Study design (figure1_study_design.py)
  Figure 2  Recording-level similarity (marker) and the middle 95% of element similarities (bar); * FDR q < 0.05: W, C and I_self / I_others in three panels sharing the feature axis
  Figure 3  Element similarity of every infant pair, broadband weighted correlation (ses-1 above ses-2, shared edge axis)
  Figure 4  Cross-session identifiability matrices M for six features (shared infant axes)
  Figure 5  Commonality-individuality plane for four features (shared C(e) axis; I_diff(e) shared within rows)
  Figure 6  Change in commonality and self-similarity against the inter-session interval
  Figure 7  Variance partition

Every number written on a figure is read from the results files; nothing is typed in by hand.
Run: uv run python analysis_pipeline/paper_figures.py
"""
import importlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from statsmodels.stats.multitest import multipletests

if __package__ is None or __package__ == "":
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from analysis_pipeline.config import (
        FEATURE_DEFS, OUTPUT_TENSORS_DIR, PAPER_FIGURES_DIR, REGION_PAIRS, SESSIONS, SUBJECT_IDS,
    )
else:
    from .config import FEATURE_DEFS, OUTPUT_TENSORS_DIR, PAPER_FIGURES_DIR, REGION_PAIRS, SESSIONS, SUBJECT_IDS

# Helpers shared with the Phase 9 figures (element grouping, colours, FDR of global tests)
fig9 = importlib.import_module("analysis_pipeline.09_generate_figures")
fig1 = importlib.import_module("analysis_pipeline.figure1_study_design")

TEXT_WIDTH = 7.0  # inches; the figures are included at \textwidth

PAPER_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "mathtext.cal": "Liberation Sans:italic",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.titleweight": "normal",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "legend.title_fontsize": 7.5,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}
plt.rcParams.update(PAPER_RC)

# Figure 5: electrodes (node quantities) and edges are coloured from two separate sets, so that no colour has a
# different meaning in panel B than in panels A, C and D. Edges keep the 15 tab20 colours of the Phase 9 figures;
# the five node colours are not among them.
EDGE_COLORS = fig9.GROUP_COLORS["edge"]
NODE_COLORS = {"F": "#000000", "C": "#17BECF", "T": "#BCBD22", "P": "#F2B701", "O": "#B5179E"}
ROW_SHADE = "#F2F2F2"
SIG_GREEN = "#1B7837"
NS_GREY = "#8C8C8C"


def feature_label(fid: str) -> str:
    """'f01' -> 'F01: Broadband weighted correlation'."""
    return f"F{fid[1:]}: {FEATURE_DEFS[fid]['name'].replace('_', ' ').capitalize()}"


def panel_letter(ax, letter: str, dx: float = -0.02, dy: float = 1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, ha="right", va="bottom", fontsize=11, fontweight="bold")


def save(fig, stem: str):
    PAPER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER_FIGURES_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(PAPER_FIGURES_DIR / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"  saved {stem}")


def star(ax, x: float, y: float):
    """Significance star just right of the point (x, y) in data units."""
    ax.annotate("*", xy=(x, y), xytext=(1.5, -1.8), textcoords="offset points", ha="left", va="center",
                fontsize=9, color="black", zorder=4)


def shade_rows(ax, n: int):
    for i in range(n):
        if i % 2 == 1:
            ax.axhspan(i - 0.5, i + 0.5, color=ROW_SHADE, zorder=0, linewidth=0)


# ----------------------------------------------------------------------------------------------
# Figure 2: recording-level similarity
# ----------------------------------------------------------------------------------------------

def figure_2(u_res, w_res, i_res):
    fids = list(FEATURE_DEFS)
    y = np.arange(len(fids))[::-1]  # F01 at the top
    # Marker: the recording-level value of Table T1 (W_s, C_s, I_self, I_others; whole-recording S averaged over
    # infants or infant pairs). Bar: the range of the element-level values across the elements of the quantity
    # (171 edges or 19 nodes), from the 2.5th to the 97.5th percentile, i.e. the middle 95% of elements
    # (np.nanpercentile; elements with an undefined value are left out). Element-level values: W_s(e) and C_s(e)
    # (Phases 3 and 2) and I_self(e), I_others(e) (Phase 4).
    pct = (2.5, 97.5)

    def with_elem_range(recording_value, elem_values):
        lo_e, hi_e = np.nanpercentile(np.asarray(elem_values, dtype=float), pct)
        return float(recording_value), (float(lo_e), float(hi_e))
    w1 = lambda f, s: with_elem_range(w_res[f][s]["W_global"], w_res[f][s]["W_elem"])
    u1 = lambda f, s: with_elem_range(u_res[f][s]["U_global"], u_res[f][s]["U_elem"])
    i_msd = lambda f, which: with_elem_range(i_res[f]["I_self" if which == "self" else "I_others"],
                                             i_res[f]["I_self_elem" if which == "self" else "I_others_elem"])

    # Significance, as in Table T1: FDR q < 0.05 across the 26 quantities (Benjamini-Hochberg) for W_s - O_s,
    # for C_s against its permutation null and for I_diff = I_self - I_others
    def fdr_sig(p_values):
        return dict(zip(fids, multipletests([p_values[f] for f in fids], method="fdr_bh")[1] < 0.05))
    w_sig = {s: fdr_sig({f: w_res[f][s]["diff_within_p"] for f in fids}) for s in SESSIONS}
    u_sig = {s: fdr_sig({f: u_res[f][s]["p_global"] for f in fids}) for s in SESSIONS}
    i_sig = {f: q < 0.05 for f, q in fig9.global_q(i_res, "p_idiff", "q_idiff").items()}
    panels = [
        ("Within-recording stability", "#1B7837", [
            ("$W_1$", "o", True, lambda f: w1(f, "ses-1"), w_sig["ses-1"]),
            ("$W_2$", "o", False, lambda f: w1(f, "ses-2"), w_sig["ses-2"])], False),
        ("Commonality", "#2166AC", [
            ("$C_1$", "o", True, lambda f: u1(f, "ses-1"), u_sig["ses-1"]),
            ("$C_2$", "o", False, lambda f: u1(f, "ses-2"), u_sig["ses-2"])], False),
        # I_diff is one test of the two series together: one star per row, centred between them
        ("Across sessions", "#B2182B", [
            (r"$I_{\mathrm{self}}$", "^", True, lambda f: i_msd(f, "self"), i_sig),
            (r"$I_{\mathrm{others}}$", "v", False, lambda f: i_msd(f, "others"), i_sig)], True),
    ]
    fig, axes = plt.subplots(1, 3, sharey=True, sharex=True, figsize=(TEXT_WIDTH, 7.4),
                             gridspec_kw={"wspace": 0.08})
    lo, hi = np.inf, -np.inf
    for ax, letter, (title, color, series, paired) in zip(axes, "ABC", panels):
        shade_rows(ax, len(fids))
        row_right = np.full(len(fids), -np.inf)
        for (label, marker, filled, get, sig), off in zip(series, (0.17, -0.17)):
            for i, fid in enumerate(fids):
                est, ci = get(fid)
                lo, hi = min(lo, ci[0]), max(hi, ci[1])
                ax.errorbar(est, y[i] + off, xerr=[[est - ci[0]], [ci[1] - est]], fmt=marker, markersize=3.6,
                            color=color, mfc=(color if filled else "white"), mec=color, mew=0.8, elinewidth=0.8,
                            capsize=0, label=(label if i == 0 else None), zorder=3)
                row_right[i] = max(row_right[i], ci[1])
                if sig[fid] and not paired:
                    star(ax, ci[1], y[i] + off)
        if paired:
            for i, fid in enumerate(fids):
                if series[0][4][fid]:
                    star(ax, row_right[i], y[i])
        ax.set_title(title, pad=16)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.2, columnspacing=1.0,
                  borderaxespad=0.1)
        ax.grid(axis="x", linestyle=":", linewidth=0.5, color="#BBBBBB")
        ax.tick_params(axis="y", length=0)
        panel_letter(ax, letter, dy=1.055)
    pad = 0.03 * (hi - lo)
    axes[0].set_xlim(lo - pad, hi + 2.5 * pad)  # room for the stars at the right end of the bars
    axes[0].set_ylim(-0.6, len(fids) - 0.4)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([feature_label(f) for f in fids])
    fig.supxlabel("Weighted Jaccard similarity", fontsize=8.5, y=0.045)
    fig.text(0.99, 0.015, "Marker: recording-level $S$   Bar: 2.5–97.5th percentile of $J(e)$ across elements   * FDR q < 0.05", ha="right", va="center", fontsize=7)
    save(fig, "Figure_2_Recording_Level_Similarity")


# ----------------------------------------------------------------------------------------------
# Figure 3: element similarity of every infant pair (f01)
# ----------------------------------------------------------------------------------------------

def figure_3(ages_days, fid: str = "f01"):
    labels, groups, _within, _order = fig9.element_info(fid)
    categories = fig9.HEMI_CATEGORIES["edge"]
    cat_idx = np.array([categories.index(c) for c in fig9.hemi_category(fid)])
    cat_cmap = ListedColormap([plt.get_cmap("Set2")(i) for i in range(len(categories))])
    p_idx, q_idx = np.triu_indices(len(SUBJECT_IDS), k=1)
    twin_pair = next(k for k, (i, j) in enumerate(zip(p_idx, q_idx))
                     if {SUBJECT_IDS[i], SUBJECT_IDS[j]} == set(fig9.TWIN_IDS))
    starts = [i for i in range(len(groups)) if i == 0 or groups[i] != groups[i - 1]]
    ends = starts[1:] + [len(groups)]

    fig = plt.figure(figsize=(TEXT_WIDTH, 7.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.035, 1, 1], width_ratios=[1, 0.022], hspace=0.06, wspace=0.11)
    strip = fig.add_subplot(gs[0, 0])
    ax_top = fig.add_subplot(gs[1, 0])
    ax_bot = fig.add_subplot(gs[2, 0], sharex=ax_top)
    cax = fig.add_subplot(gs[1:, 1])

    strip.imshow(cat_idx[None, :], aspect="auto", cmap=cat_cmap, vmin=-0.5, vmax=len(categories) - 0.5,
                 interpolation="nearest")
    strip.set_xticks([])
    strip.set_yticks([])
    strip.legend(handles=[patches.Patch(color=cat_cmap(i), label=c.replace("-", "–")) for i, c in enumerate(categories)],
                 loc="lower center", bbox_to_anchor=(0.5, 1.05), ncol=len(categories), handlelength=1.0,
                 columnspacing=1.0, title="Hemispheric category of each edge (L left, R right, M midline)")

    for letter, ax, ses in zip("AB", (ax_top, ax_bot), SESSIONS):
        J = np.load(OUTPUT_TENSORS_DIR / f"J_pair_{fid}_{ses}.npy")
        dage = np.array([abs(ages_days[SUBJECT_IDS[i]][ses] - ages_days[SUBJECT_IDS[j]][ses])
                         for i, j in zip(p_idx, q_idx)])
        order_rows = np.argsort(dage, kind="stable")
        im = ax.imshow(J[order_rows], aspect="auto", cmap="hot", vmin=0.0, vmax=1.0, interpolation="nearest")
        for s in starts[1:]:
            ax.axvline(s - 0.5, color="cyan", linewidth=0.5)
        twin_row = int(np.where(order_rows == twin_pair)[0][0])
        ax.axhline(twin_row, color="#00D000", linewidth=1.2)
        ax.annotate("twins", xy=(1.0, twin_row), xycoords=("axes fraction", "data"), xytext=(3, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=7, color="#008A00")
        n = len(order_rows)
        ax.set_yticks([0, 49, 99, 149, n - 1])
        ax.set_yticklabels(["1", "50", "100", "150", f"{n}"])
        ax.set_ylabel(f"Infant pairs at {ses}\n(by age difference)")
        panel_letter(ax, letter, dx=-0.075, dy=0.97)
    plt.setp(ax_top.get_xticklabels(), visible=False)
    ax_bot.set_xticks([(s + e - 1) / 2 for s, e in zip(starts, ends)])
    ax_bot.set_xticklabels([groups[s].replace("-", "–") for s in starts], rotation=90)
    ax_bot.set_xlabel("Edges, grouped by region pair")
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Weighted Jaccard similarity $J(e)$")
    save(fig, "Figure_3_Element_Heatmaps")


# ----------------------------------------------------------------------------------------------
# Figure 4: identifiability matrices
# ----------------------------------------------------------------------------------------------

def figure_4(i_res):
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    q_idiff = fig9.global_q(i_res, "p_idiff", "q_idiff")
    short = [s.replace("sub-NORB000", "").replace("sub-NORB00", "") for s in SUBJECT_IDS]
    n = len(short)
    # 2 x 3 so that the figure and its legend fit on one page at text width
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH, 4.75), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.42, "wspace": 0.42})
    for letter, ax, fid in zip("ABCDEF", axes.flat, fig9.KEY_FIDS):
        M = np.load(OUTPUT_TENSORS_DIR / f"M_mat_{fid}.npy")
        im = ax.imshow(M, cmap="hot", aspect="equal", interpolation="nearest")
        for i in range(n):
            ax.add_patch(patches.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="cyan", linewidth=0.7))
        r = i_res[fid]
        ax.set_title(f"{feature_label(fid)}\n" + r"$I_{\mathrm{diff}}$" +
                     f" = {r['I_diff']:+.4f}, q = {q_idiff[fid]:.3f}\naccuracy {r['acc_mean']:.1f}%", fontsize=7)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(short, rotation=90, fontsize=6)
        ax.set_yticklabels(short, fontsize=6)
        ax.tick_params(length=1.5)
        cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.04)
        cb = fig.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=6, length=1.5)
        cb.locator = plt.MaxNLocator(4)
        cb.update_ticks()
        panel_letter(ax, letter, dx=-0.1, dy=1.04)
    fig.supxlabel("Infant at ses-2", fontsize=8.5, y=0.015)
    fig.supylabel("Infant at ses-1", fontsize=8.5, x=0.05)
    fig.text(0.95, 0.5, "Weighted Jaccard similarity $S$", rotation=90, ha="center", va="center", fontsize=8.5)
    save(fig, "Figure_4_Identifiability_Matrices")


# ----------------------------------------------------------------------------------------------
# Figure 5: commonality-individuality plane
# ----------------------------------------------------------------------------------------------

def figure_5(u_res, i_res, tax_res, fids=("f01", "f06", "f10", "f24")):
    fig = plt.figure(figsize=(TEXT_WIDTH, 7.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.5], hspace=0.3, wspace=0.08)
    axes = []
    for k in range(4):
        r, c = divmod(k, 2)
        share_x = axes[0] if axes else None
        share_y = axes[2 * r] if c == 1 else None
        axes.append(fig.add_subplot(gs[r, c], sharex=share_x, sharey=share_y))
    for letter, ax, fid in zip("ABCD", axes, fids):
        ftype = FEATURE_DEFS[fid]["type"]
        _l, groups, within, order = fig9.element_info(fid)
        U = (np.array(u_res[fid]["ses-1"]["U_elem"], float) + np.array(u_res[fid]["ses-2"]["U_elem"], float)) / 2
        I = np.array(i_res[fid]["I_diff_elem"], float)
        classes = tax_res[fid]["classes"]
        sig_u = np.array([c in ("Universal", "Universal and Individual") for c in classes])
        sig_i = np.array([c in ("Individual", "Universal and Individual") for c in classes])
        for g in order:
            color = (NODE_COLORS if ftype == "node" else EDGE_COLORS)[g]
            for is_within, marker in ((True, "o"), (False, "^")):
                m = (groups == g) & (within == is_within)
                ax.scatter(U[m & sig_u], I[m & sig_u], marker=marker, s=12, color=color, linewidths=0, zorder=3)
                ax.scatter(U[m & ~sig_u], I[m & ~sig_u], marker=marker, s=12, facecolors="none", edgecolors=color,
                           linewidths=0.6, zorder=3)
        ax.scatter(U[sig_i], I[sig_i], s=60, facecolors="none", edgecolors="black", linewidths=0.9, zorder=4)
        ax.axhline(0.0, color="#444444", linestyle="--", linewidth=0.6, zorder=2)
        c = tax_res[fid]["counts"]
        ax.set_title(f"{feature_label(fid)}\nCommon {c['Universal']}, individual {c['Individual']}, "
                     f"both {c['Universal and Individual']}, neither {c['Neither']}", fontsize=7.5)
        ax.grid(True, linestyle=":", linewidth=0.5, color="#CCCCCC")
        panel_letter(ax, letter, dx=-0.03, dy=1.1)
    axes[0].set_xlim(0, 1)
    for ax in axes[:2]:
        plt.setp(ax.get_xticklabels(), visible=False)
    for ax in (axes[1], axes[3]):
        plt.setp(ax.get_yticklabels(), visible=False)
    for ax in axes[2:]:
        ax.set_xlabel(r"Commonality $C(e)$")
    for ax in (axes[0], axes[2]):
        ax.set_ylabel(r"Differential identifiability $I_{\mathrm{diff}}(e)$")

    leg_ax = fig.add_subplot(gs[2, :])
    leg_ax.axis("off")
    sq = dict(marker="s", linestyle="", markersize=5)
    region_h = [Line2D([], [], color=NODE_COLORS[r], label=r, **sq) for r in fig9.REGIONS]
    pair_h = [Line2D([], [], color=EDGE_COLORS[rp], label=rp.replace("-", "–"), **sq) for rp in REGION_PAIRS]
    shape_h = [
        Line2D([], [], marker="o", linestyle="", markersize=4.5, color="#555555", label="electrode or within-region edge"),
        Line2D([], [], marker="^", linestyle="", markersize=4.5, color="#555555", label="between-region edge"),
    ]
    fill_h = [
        Line2D([], [], marker="o", linestyle="", markersize=4.5, color="#555555",
               label="filled: common"),
        Line2D([], [], marker="o", linestyle="", markersize=4.5, mfc="none", mec="#555555", mew=0.8,
               label="open: not common"),
    ]
    kw = dict(handletextpad=0.2, columnspacing=0.9, borderaxespad=0.0, alignment="left")
    for handles, title, anchor, ncol in (
            (region_h, "Colour of electrodes: region (panel B only)", (0.0, 0.97), 5),
            (pair_h, "Colour of edges: region pair (panels A, C, D)", (0.0, 0.60), 5),
            (shape_h, "Shape", (0.60, 0.97), 1),
            (fill_h, "Fill", (0.60, 0.50), 1)):
        leg_ax.add_artist(leg_ax.legend(handles=handles, title=title, loc="upper left", bbox_to_anchor=anchor,
                                        ncol=ncol, **kw))
    save(fig, "Figure_5_Commonality_Individuality_Plane")


# ----------------------------------------------------------------------------------------------
# Figure 6: change between sessions
# ----------------------------------------------------------------------------------------------

def figure_6(dev_res, ages_days):
    fids = list(FEATURE_DEFS)
    q_delta = fig9.global_q(dev_res, "p_value", "q_value")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 4.9), gridspec_kw={"width_ratios": [1.05, 1],
                                                                                  "wspace": 0.3})
    y = np.arange(len(fids))[::-1]
    shade_rows(ax1, len(fids))
    for i, fid in enumerate(fids):
        d, ci = dev_res[fid]["delta_U_global"], dev_res[fid]["ci_95"]
        sig = q_delta[fid] < 0.05
        color = (SIG_GREEN if d > 0 else "#B2182B") if sig else NS_GREY
        ax1.errorbar(d, y[i], xerr=[[d - ci[0]], [ci[1] - d]], fmt="o", markersize=3.6, color=color,
                     elinewidth=0.8, capsize=0, zorder=3)
    ax1.axvline(0, color="black", linestyle="--", linewidth=0.6)
    ax1.set_yticks(y)
    ax1.set_yticklabels([feature_label(f) for f in fids])
    ax1.tick_params(axis="y", length=0)
    ax1.set_ylim(-0.6, len(fids) - 0.4)
    ax1.set_xlabel(r"Change in commonality $\Delta C = C_2 - C_1$")
    ax1.grid(axis="x", linestyle=":", linewidth=0.5, color="#BBBBBB")
    handles = [Line2D([], [], marker="o", linestyle="", markersize=4, color=SIG_GREEN, label=r"$q < 0.05$")]
    if any(q_delta[f] < 0.05 and dev_res[f]["delta_U_global"] < 0 for f in fids):
        handles.append(Line2D([], [], marker="o", linestyle="", markersize=4, color="#B2182B", label=r"$q < 0.05$"))
    handles.append(Line2D([], [], marker="o", linestyle="", markersize=4, color=NS_GREY, label=r"$q \geq 0.05$"))
    ax1.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles),
               handletextpad=0.2, borderaxespad=0.2)
    panel_letter(ax1, "A", dx=-0.02, dy=1.045)

    intervals = np.array([ages_days[s]["ses-2"] - ages_days[s]["ses-1"] for s in SUBJECT_IDS])
    self_vals = np.diag(np.load(OUTPUT_TENSORS_DIR / "M_mat_f01.npy"))
    ax2.scatter(intervals, self_vals, s=16, color="#333333", linewidths=0, zorder=3)
    slope, intercept = np.polyfit(intervals, self_vals, 1)
    xg = np.linspace(intervals.min(), intervals.max(), 50)
    ax2.plot(xg, intercept + slope * xg, color="#2166AC", linewidth=1.0, zorder=2)
    for subj, offset in zip(fig9.SHORT_GAP_IDS, ((8, 4), (8, -10))):
        k = SUBJECT_IDS.index(subj)
        ax2.scatter([intervals[k]], [self_vals[k]], s=30, facecolors="none", edgecolors="#B2182B", linewidths=1.0,
                    zorder=4)
        ax2.annotate(f"{subj.replace('sub-', '')} ({intervals[k]:.1f} days)", (intervals[k], self_vals[k]),
                     xytext=offset, textcoords="offset points", fontsize=7, color="#B2182B")
    corr = dev_res["f01"]["interval_corr"]["self_vs_interval"]
    ax2.text(0.03, 0.97, rf"Spearman $\rho$ = {corr['rho']:+.3f}, $q$ = {corr['q']:.2f}", transform=ax2.transAxes,
             ha="left", va="top", fontsize=7.5)
    ax2.set_xlabel("Interval between sessions (days)")
    ax2.set_ylabel(r"Self-similarity $M[a,a]$ (F01)")
    ax2.grid(True, linestyle=":", linewidth=0.5, color="#CCCCCC")
    panel_letter(ax2, "B", dx=-0.02, dy=1.045)
    save(fig, "Figure_6_Change_Between_Sessions")


# ----------------------------------------------------------------------------------------------
# Figure 7: variance partition
# ----------------------------------------------------------------------------------------------

def figure_7(var_res):
    fids = [f for f in FEATURE_DEFS if not var_res[f]["elements"][0]["skipped"]]
    names, props = [], []
    for fid in fids:
        elems = var_res[fid]["elements"]
        mean, n = fig9.variance_means(elems, [True] * len(elems))
        names.append(f"{feature_label(fid)} ({n}/{len(elems)})")
        props.append(mean)
    props = np.array(props, float)
    y = np.arange(len(names))[::-1]
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 4.6))
    left = np.zeros(len(names))
    for k, (label, color) in enumerate([("Infant (trait)", "#2166AC"), ("Session", "#F4A259"),
                                        ("Epoch (state)", "#BDBDBD")]):
        ax.barh(y, props[:, k], left=left, height=0.72, color=color, edgecolor="white", linewidth=0.3, label=label)
        left = left + np.nan_to_num(props[:, k])
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlabel("Proportion of variance (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.2, borderaxespad=0.2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "Figure_7_Variance_Partition")


def generate_paper_figures():
    def load(name):
        with open(OUTPUT_TENSORS_DIR / name) as f:
            return json.load(f)
    i_res, u_res = load("identifiability_results.json"), load("universality_results.json")
    w_res, tax_res = load("within_session_results.json"), load("taxonomy_results.json")
    dev_res, var_res = load("developmental_results.json"), load("variance_results.json")
    dev_mod = importlib.import_module("analysis_pipeline.06_developmental_and_twins")
    _, ages_days = dev_mod.load_exact_subject_ages()

    print(f"Writing manuscript figures to {PAPER_FIGURES_DIR}")
    fig1.generate_figure_schematic(PAPER_FIGURES_DIR, "Figure_1_Study_Design")
    plt.rcParams.update(PAPER_RC)
    figure_2(u_res, w_res, i_res)
    figure_3(ages_days)
    figure_4(i_res)
    figure_5(u_res, i_res, tax_res)
    figure_6(dev_res, ages_days)
    figure_7(var_res)


if __name__ == "__main__":
    generate_paper_figures()
