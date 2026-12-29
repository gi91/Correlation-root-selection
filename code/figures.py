"""Figures of the letter.

  figure1_theory.png    Figure 1: exact copies and the root rules in the example of Section 3 (population values)
  figure2_tradeoff.png  Figure 2: precision and robustness of the five rules in simulation (Table B.1)
  figure3_fredmd.png    Figure 3: FRED-MD group changes under copies and on the representative panel (Table 2)

Colours carry the same meaning in every figure. In Figure 1, blue marks the informative block (the correct root) and
vermillion the copied predictor. In Figures 2 and 3, each rule has one colour and the cluster-level version of a rule
is drawn with the same colour and an open marker.

Usage: python code/figures.py RESULTS_DIR FIGURES_DIR
RESULTS_DIR holds simulations.csv and fredmd.csv.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch, Rectangle

SIGNAL, COPY, COPY_LIGHT = "#0072B2", "#D55E00", "#fbe1cf"
INK, LIGHT = "#3a3a3a", "#dcdcdc"
RULES = ("Marginal", "NCI", "Filtered", "Balanced NCI", "Balanced filter")
COLOUR = {"Marginal": "#3a3a3a", "NCI": "#E69F00", "Filtered": "#CC79A7", "Balanced NCI": "#E69F00", "Balanced filter": "#CC79A7"}
MARKER = {"Marginal": "o", "NCI": "s", "Filtered": "^", "Balanced NCI": "s", "Balanced filter": "^"}
OPEN = {"Balanced NCI", "Balanced filter"}
LABEL = {"Marginal": "Marginal", "NCI": "NCI", "Filtered": "Filter", "Balanced NCI": "Balanced NCI", "Balanced filter": "Balanced filter"}


def style():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
                         "mathtext.fontset": "cm", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "xtick.direction": "out", "ytick.direction": "out", "axes.unicode_minus": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})


def title(ax, letter, text, pad=8):
    ax.set_title(r"$\bf{" + letter + r"}$   " + text, loc="left", pad=pad)


# ---------------------------------------------------------------- Figure 1: population example
def block_design(m, p1=8, p2=4, loading=.75, coefficients=(1., .65)):
    """Population correlations of two independent blocks with m exact copies of the first member of the second block."""
    p = p1 + p2 + m
    loadings = np.zeros((p, 2))
    loadings[:p1, 0] = loading
    loadings[p1:, 1] = loading
    R = loadings @ loadings.T
    np.fill_diagonal(R, 1.)
    copies = np.arange(p1 + p2, p)
    R[np.ix_(copies, copies)] = 1.
    R[p1, copies] = R[copies, p1] = 1.
    r = np.r_[np.full(p1, loading * coefficients[0]), np.full(p2 + m, loading * coefficients[1])]
    return R, r


def population_scores(R, r):
    a = np.abs(r)
    links = np.abs(R)
    np.fill_diagonal(links, 0.)
    _, vectors = np.linalg.eigh(R)
    u = vectors[:, -1]
    return a, a * (links @ a), np.abs(u * (u @ r))


def theory_figure():
    copies = np.arange(11)
    is_copy = lambda j: j == 8 or j >= 12
    a0, S0, f0 = population_scores(*block_design(0))  # cluster-level rules collapse exact copies first
    rules = ["Filter ($K=1$)", "NCI", "Marginal", "Balanced NCI", "Balanced filter"]
    moved, nci_informative, nci_copy, mu_plus = [], [], [], []
    for m in copies:
        R, r = block_design(m)
        a, S, f = population_scores(R, r)
        moved.append([is_copy(int(f.argmax())), is_copy(int(S.argmax())), is_copy(int(a.argmax())),
                      is_copy(int(S0.argmax())), is_copy(int(f0.argmax()))])
        nci_informative.append(S[0] / a[0] ** 2)
        nci_copy.append(S[8] / a[0] ** 2)
        mu_plus.append(np.linalg.eigvalsh(R[8:, 8:]).max())
    moved = np.array(moved).T
    nu = 1 + 7 * .75 ** 2
    m_star = (S0[0] - S0[8]) / a0[8] ** 2
    m_filter, m_nci = (int(copies[row.argmax()]) for row in moved[:2])

    fig = plt.figure(figsize=(6.3, 5.6))
    grid = fig.add_gridspec(2, 2, hspace=0.78, wspace=0.42, left=0.08, right=0.97, top=0.93, bottom=0.11)

    ax = fig.add_subplot(grid[0, 0])
    ax.axis("off"); ax.set_xlim(-0.3, 5.3); ax.set_ylim(-1.3, 3.9); ax.set_aspect("equal")
    angles = np.linspace(0, 2 * np.pi, 9)[:-1] + np.pi / 8
    strong = [(1.1 + .95 * np.cos(t), 1.75 + .95 * np.sin(t)) for t in angles]
    weak = [(3.6, 2.25), (4.5, 2.25), (3.6, 1.35), (4.5, 1.35)]
    dup = [(2.95, .25), (3.6, 0.), (4.25, .25)]
    for nodes, colour in ((strong, "#9cc4e4"), (weak, LIGHT)):
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                ax.plot(*zip(nodes[i], nodes[j]), color=colour, lw=.7, zorder=1)
    for point in dup:
        ax.plot(*zip(weak[2], point), color=COPY, lw=1.3, ls=(0, (2, 1.5)), zorder=1)
    for point in strong:
        ax.add_patch(Circle(point, .2, fc=SIGNAL, ec="white", lw=.8, zorder=3))
    for k, point in enumerate(weak):
        ax.add_patch(Circle(point, .2, fc=COPY if k == 2 else "white", ec=COPY if k == 2 else INK, lw=.8, zorder=3))
    for point in dup:
        ax.add_patch(Circle(point, .13, fc="white", ec=COPY, lw=1.1, ls="--", zorder=3))
    ax.text(1.1, 3.0, "informative block\n$|r_j|\\propto 1$", ha="center", fontsize=7.5, color=SIGNAL)
    ax.text(4.05, 2.7, "weaker block\n$|r_j|\\propto 0.65$", ha="center", fontsize=7.5, color=INK)
    ax.text(2.5, -.85, "$m$ exact copies: no new information", ha="center", fontsize=7.5, color=COPY)
    title(ax, "a", "Copies add columns, not information")

    b = fig.add_subplot(grid[0, 1])
    b.axvspan(m_star, 10.4, color=COPY_LIGHT, lw=0, zorder=0)
    b.plot(copies, nci_informative, color=SIGNAL, lw=1.6, marker="o", ms=3, label="informative block")
    b.plot(copies, nci_copy, color=COPY, lw=1.6, marker="s", ms=3, label="copied predictor, $S_j+m\\,a_j^2$")
    b.axvline(m_star, color=COPY, lw=.8, ls=":")
    b.text(m_star - .15, .45, f"$m^*={m_star:.2f}$", fontsize=7.5, color=COPY, ha="right")
    b.set_xlabel("exact copies $m$"); b.set_ylabel("NCI score ($a_1^2$ units)")
    b.set_ylim(0, 6.6); b.set_xlim(-.4, 10.4); b.set_xticks(range(0, 11, 2)); b.legend(loc="upper left")
    title(b, "b", "NCI: the copied score grows linearly")

    c = fig.add_subplot(grid[1, 0])
    c.axvspan(m_filter - .5, 10.4, color=COPY_LIGHT, lw=0, zorder=0)
    c.plot(copies, [nu] * len(copies), color=SIGNAL, lw=1.6, marker="o", ms=3, label=f"informative block, $\\nu_{{(1)}}={nu:.2f}$")
    c.plot(copies, mu_plus, color=COPY, lw=1.6, marker="s", ms=3, label="weaker block + copies, $\\mu_+(m)$")
    c.plot(copies, copies + 1, color=COPY, lw=.8, ls="--", label="lower bound $m+1$")
    c.annotate(f"$\\mu_+({m_filter})={mu_plus[m_filter]:.2f}$", xy=(m_filter, mu_plus[m_filter]), xytext=(m_filter + 1.2, 2.2),
               fontsize=7.5, color=COPY, arrowprops=dict(arrowstyle="-", color=COPY, lw=.6))
    c.text(10.1, .5, "retained component: the copies", fontsize=7.5, color=COPY, ha="right")
    c.set_xlabel("exact copies $m$"); c.set_ylabel("leading eigenvalue")
    c.set_ylim(0, 18.5); c.set_xlim(-.4, 10.4); c.set_xticks(range(0, 11, 2)); c.legend(loc="upper left")
    title(c, "c", "Filter: the copies win the spectrum")

    d = fig.add_subplot(grid[1, 1])
    rows = [i + (.35 if i >= 2 else 0.) for i in range(len(rules))]
    for i, y in enumerate(rows):
        for k, m in enumerate(copies):
            d.add_patch(Rectangle((m - .45, y - .4), .9, .8, fc=COPY if moved[i, k] else SIGNAL, ec="white", lw=.8))
    d.set_xlim(-.6, 10.6); d.set_ylim(rows[-1] + .5, -1.05)
    d.set_yticks(rows); d.set_yticklabels(rules); d.set_xticks(range(0, 11, 2)); d.set_xlabel("exact copies $m$")
    d.tick_params(axis="y", length=0)
    for side in ("left", "bottom"):
        d.spines[side].set_visible(False)
    for m in (m_filter, m_nci):
        d.text(m, -.62, f"$m={m}$", ha="center", fontsize=7.5, color=COPY)
    d.legend(handles=[Patch(fc=SIGNAL, label="root in informative block"), Patch(fc=COPY, label="root = copied predictor")],
             loc="upper center", bbox_to_anchor=(.35, -.27), ncol=2, handlelength=1.2)
    title(d, "d", "Network rules move, the others do not")
    return fig, dict(m_star=m_star, m_filter=m_filter, m_nci=m_nci, nu=nu, mu_plus_at_filter=mu_plus[m_filter])


# ---------------------------------------------------------------- Figure 2: simulations
def tradeoff_figure(results):
    data = pd.read_csv(results / "simulations.csv", dtype={"parameter": str})
    data["n"] = data["n"].astype(int)
    cells = [("one-factor", "0.85; 2", "One factor ($\\lambda=0.85$, $\\sigma=2$)"), ("two-blocks", "0", "Two blocks"),
             ("blocks", "10", "Blocks ($p_2=10$)"), ("isolated", "1", "Isolated predictor ($a=1$)")]
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 5.0), gridspec_kw=dict(hspace=.55, wspace=.32))
    for ax, letter, (design, parameter, name) in zip(axes.flat, "abcd", cells):
        cell = data[(data.design == design) & (data.parameter == parameter) & (data.n == 60)].set_index("rule")
        x, y = 100 * cell.root_change, 100 * cell.correct_original
        for network, balanced in (("NCI", "Balanced NCI"), ("Filtered", "Balanced filter")):
            if abs(x[network] - x[balanced]) > 2:
                ax.add_patch(FancyArrowPatch((x[network], y[network]), (x[balanced], y[balanced]), arrowstyle="-|>",
                                             mutation_scale=8, color=COLOUR[network], lw=.9, shrinkA=5, shrinkB=5, zorder=2))
        for rule in RULES:
            ax.scatter(x[rule], y[rule], s=34, marker=MARKER[rule], zorder=3, linewidths=1.2,
                       facecolors="white" if rule in OPEN else COLOUR[rule], edgecolors=COLOUR[rule])
        ax.set_xlim(-4, 100); ax.set_ylim(-4, 104)
        ax.set_xlabel("root changes with ten near copies (%)"); ax.set_ylabel("correct root (%)")
        if letter == "a":
            ax.annotate("precise and robust", xy=(1, 99), xytext=(14, 80), fontsize=7.5, color="#6b6b6b",
                        arrowprops=dict(arrowstyle="->", color="#9a9a9a", lw=.7))
        ax.grid(color="#efefef", lw=.6); ax.set_axisbelow(True)
        title(ax, letter, name)
    handles = [Line2D([], [], ls="", marker=MARKER[r], markersize=6, markeredgewidth=1.2, color=COLOUR[r],
                      markerfacecolor="white" if r in OPEN else COLOUR[r], label=LABEL[r]) for r in RULES]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(.5, 1.0))
    return fig


# ---------------------------------------------------------------- Figure 3: FRED-MD
def fred_figure(results):
    data = pd.read_csv(results / "fredmd.csv")
    data["exact"] = 100 * data[["group_change_PAYEMS_exact", "group_change_HOUST_exact"]].max(axis=1)
    data["near"] = 100 * data[["group_change_PAYEMS_near", "group_change_HOUST_near"]].max(axis=1)
    data["representatives"] = 100 * data.group_change_all_representatives
    perturbations = [("exact", "ten exact copies", "s", "white"), ("near", "ten near copies", "D", "white"),
                     ("representatives", "representative panel", "o", None)]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), sharey=True, gridspec_kw=dict(wspace=.3))
    for ax, letter, n in zip(axes, "ab", (60, 120)):
        rows = data[data.window == n].set_index("rule").loc[list(RULES)]
        ypos = np.arange(len(RULES))
        for i, rule in enumerate(RULES):
            values = [rows.loc[rule, key] for key, *_ in perturbations]
            ax.plot([min(values), max(values)], [i, i], color=LIGHT, lw=2.2, zorder=1, solid_capstyle="round")
            for (key, _, marker, face), value in zip(perturbations, values):
                ax.scatter(value, i, marker=marker, s=30 if key != "representatives" else 44, zorder=3, linewidths=1.1,
                           edgecolors=COLOUR[rule], facecolors=COLOUR[rule] if face is None else face)
            ax.text(1.02, i, f"{rows.loc[rule, 'median_mse_over_marginal']:.3f}", va="center", ha="left", fontsize=7.5,
                    color="#555555", transform=ax.get_yaxis_transform(), clip_on=False)
        ax.text(1.02, -.85, "MSE", ha="left", fontsize=7.5, color="#555555", transform=ax.get_yaxis_transform(), clip_on=False)
        ax.set_yticks(ypos); ax.set_yticklabels([LABEL[r] for r in RULES]); ax.set_ylim(len(RULES) - .5, -1.2)
        ax.set_xlim(-1, 26)
        ax.grid(axis="x", color="#efefef", lw=.6); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
        title(ax, letter, f"$n={n}$ months")
    handles = [Line2D([], [], ls="", marker=mk, markersize=6, color=INK, markerfacecolor=INK if face is None else "white",
                      markeredgewidth=1.1, label=lab) for _, lab, mk, face in perturbations]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(.55, 1.06))
    fig.supxlabel("forecasts whose root changes economic group (%)", fontsize=9, y=-.04)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    style()
    fig, numbers = theory_figure()
    fig.savefig(args.output / "figure1_theory.png"); plt.close(fig)
    for name, make in (("figure2_tradeoff.png", tradeoff_figure), ("figure3_fredmd.png", fred_figure)):
        fig = make(args.results)
        fig.savefig(args.output / name); plt.close(fig)
    print("Figure 1: m* = {m_star:.2f}; filtered root moves at m = {m_filter}, NCI root at m = {m_nci}; "
          "nu_(1) = {nu:.2f}, mu_+ = {mu_plus_at_filter:.2f}".format(**numbers))


if __name__ == "__main__":
    main()
