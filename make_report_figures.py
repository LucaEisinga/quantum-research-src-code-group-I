#!/usr/bin/env python3
"""Column-width figures for the report, drawn from the saved ad5_study.py results.

Run from the repository root:
    python make_report_figures.py results_ad5/full_20261211T151810Z
Figures are written to report_figures/.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM))
from ad5_study import ad_link_path, h, PATTERNS  # noqa: E402

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else SIM/"results_ad5/full_20261211T151810Z"
OUT = SIM/"report_figures"
OUT.mkdir(exist_ok=True)
BLUE, BROWN, GRAY = "#1b9ed8", "#bb7c43", "#586069"
COL = 3.4

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .6, "lines.linewidth": 1.2, "savefig.bbox": "tight", "savefig.pad_inches": .02})

rows = pd.read_pickle(RES/"rows.pkl")
case = pd.read_csv(RES/"case_sweep_scenarios.csv")


def kappa_map():
    qz, qx = np.meshgrid(np.linspace(1e-3, .16, 300), np.linspace(1e-3, .16, 300))
    rx = 1-h(qx)-h(qz)
    rw = 1-2*h((2*qx+qz)/3)
    with np.errstate(divide="ignore", invalid="ignore"):
        err = np.where(rx > 0, 100*(np.maximum(rw, 0)-rx)/rx, np.nan)
    fig, ax = plt.subplots(figsize=(COL, 2.55))
    cmap = LinearSegmentedColormap.from_list("d", ["#2166ac", "white", "#b2182b"])
    im = ax.pcolormesh(qz, qx, np.clip(err, -60, 60), cmap=cmap, vmin=-60, vmax=60, shading="auto", rasterized=True)
    fig.colorbar(im, ax=ax, label=r"Werner key-fraction error $(\kappa-1)$ (%)", pad=.02)
    cs = ax.contour(qz, qx, rx, levels=[0, .2, .4], colors="k", linewidths=.5)
    ax.clabel(cs, fmt=lambda v: f"$r$={v:.1f}", fontsize=6)
    ax.plot([0, .16], [0, .16], color=GRAY, ls=":", lw=.8)
    ax.text(.02, .035, r"$Q_X=Q_Z$", rotation=45, fontsize=6, color=GRAY)
    p = ad_link_path(0.99, tmax=1.0)
    ax.plot(p[:, 1], p[:, 0], color="k", lw=1.2, label="one link under AD storage ($F_0$=0.99)")
    e = rows[(rows.exp == "E3") & rows.x_has_key]
    ax.scatter(e.qz_best, e.qx_best, s=4, c=BROWN, lw=0, label="5-link outputs, all E3 chains")
    ax.set(xlabel=r"$Z$-basis error $Q_Z$", ylabel=r"$X$-basis error $Q_X$", xlim=(0, .16), ylim=(0, .16))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncols=2, frameon=False, columnspacing=1)
    fig.savefig(OUT/"kappa_map.pdf", dpi=300)
    plt.close(fig)


def phase():
    e = rows[rows.exp == "E3"]
    fig, axes = plt.subplots(1, 4, figsize=(7.05, 1.75), sharey=True, layout="constrained")
    cmap = ListedColormap(["#e6e6e6", "#cfe8f6"])
    for ax, pat in zip(axes, PATTERNS):
        g = e[e.pattern == pat]
        t1, ps = np.sort(g.T1.unique()), np.sort(g.p_swap.unique())
        Z = np.zeros((len(ps), len(t1)))
        for _, r in g.iterrows():
            Z[np.searchsorted(ps, r.p_swap), np.searchsorted(t1, r.T1)] = 1 if r.x_has_key else 0
        te = np.r_[t1[0]/np.sqrt(t1[1]/t1[0]), np.sqrt(t1[1:]*t1[:-1]), t1[-1]*np.sqrt(t1[-1]/t1[-2])]
        pe = np.r_[ps[0]-.05, (ps[1:]+ps[:-1])/2, ps[-1]+.05]
        ax.pcolormesh(te, pe, Z, cmap=cmap, vmin=0, vmax=1, shading="flat", rasterized=True)
        tie = g[g.correct & ~g.strict_agree]
        fk = g[g.false_key]
        ax.plot(tie.T1, tie.p_swap, "o", ms=2.5, color=BLUE)
        ax.plot(fk.T1, fk.p_swap, "^", ms=3, mfc="none", mec="k", mew=.6)
        ax.set(xscale="log", xlabel=r"$T_1$ (s)")
        ax.set_title(pat.replace("_", " ") + "\n$p$ = " + ", ".join(f"{x:g}" for x in PATTERNS[pat]), fontsize=6.5)
        ax.tick_params(length=2)
    axes[0].set_ylabel(r"$p_\mathrm{swap}$")
    h1 = plt.Rectangle((0, 0), 1, 1, fc="#cfe8f6"); h2 = plt.Rectangle((0, 0), 1, 1, fc="#e6e6e6")
    h3, = axes[0].plot([], [], "o", ms=2.5, color=BLUE); h4, = axes[0].plot([], [], "^", ms=3, mfc="none", mec="k", mew=.6)
    fig.legend([h1, h3, h2, h4], ["Werner picks the exact best tree", "different tree, within 1% tie",
               "no exact key", "Werner predicts key, exact has none"], loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(OUT/"phase.pdf", dpi=300)
    plt.close(fig)


def margin():
    d = rows[rows.x_has_key & rows.werner_has_key & rows.exp.isin(["E2", "E3", "E4", "E5", "E6"])]
    d = d[np.isfinite(d.M) & np.isfinite(d.D)]
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    ok, bad = d[~d.wrong_significant], d[d.wrong_significant]
    ax.scatter(100*ok.M, 100*ok.D, s=3, c=BLUE, alpha=.45, lw=0, label=f"Werner correct ({len(ok)})", rasterized=True)
    ax.scatter(100*bad.M, 100*bad.D, s=18, c=BROWN, marker="X", lw=0, label=f"Werner wrong ({len(bad)})")
    ax.plot([0, 40], [0, 40], color="k", lw=.8)
    ax.text(27, 30.5, "$D=M$", rotation=36, fontsize=7)
    ax.fill_between([0, 40], [0, 40], 40, color=BROWN, alpha=.06, lw=0)
    ax.text(3, 33, "Werner picks the rival", fontsize=6.5, color=BROWN)
    out = ((d.M > .4) | (d.D > .4)).sum()
    ax.set(xlim=(0, 40), ylim=(-8, 40), xlabel=r"exact margin $M$ ($\times 100$)",
           ylabel=r"distortion spread $D$ ($\times 100$)")
    ax.legend(loc="center right", frameon=False, title=f"{out} points beyond 40 not shown", title_fontsize=6)
    fig.savefig(OUT/"margin.pdf", dpi=300)
    plt.close(fig)


def case_sweep():
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    for cid, c, mk in ((1577, BROWN, "o"), (1393, BLUE, "s"), (3144, GRAY, "^")):
        g = case[case.case == cid].sort_values("p_swap")
        g = g[g.x_has_key & g.werner_has_key]
        ax.errorbar(g.p_swap, g.regret_percent, yerr=[g.regret_percent-g.regret_ci_low, g.regret_ci_high-g.regret_percent],
                    color=c, marker=mk, ms=3, lw=1, capsize=1.5, elinewidth=.6, label=f"chain {cid}")
    ax.axhline(1, color=GRAY, ls=":", lw=.8)
    ax.axhline(0, color="k", lw=.5)
    ax.set(xlabel=r"swap success probability $p_\mathrm{swap}$", ylabel="Werner regret (%)", ylim=(-3, 8))
    ax.legend(frameon=False, ncols=3, loc="upper right")
    fig.savefig(OUT/"case.pdf", dpi=300)
    plt.close(fig)


S1 = pd.read_csv(SIM/"sample_results/comparison_wide.csv")
S1_MODELS = (("depolarizing", "depol.", "#586069"), ("dephasing", "dephasing", "#1b9ed8"),
             ("amplitude_damping", "amp. damping", "#bb7c43"), ("imperfect_source", "source", "#7b3294"),
             ("coherent_drift", "drift", "#d6604d"))


def s1_nominal():
    """Study 1, s=1: exact vs Werner error rates on the key-fraction plane."""
    qz, qx = np.meshgrid(np.linspace(0, .16, 300), np.linspace(0, .16, 300))
    rx = 1-h(qx)-h(qz)
    fig, ax = plt.subplots(figsize=(COL, 2.35))
    cs = ax.contour(qz, qx, rx, levels=[0, .1, .2, .3, .4, .5], colors="#bbbbbb", linewidths=.5)
    ax.clabel(cs, fmt=lambda v: f"$r$={v:.1f}", fontsize=5.5)
    ax.plot([0, .16], [0, .16], color=GRAY, ls=":", lw=.8)
    ax.text(.125, .118, r"Werner: $Q_X=Q_Z$", rotation=40, fontsize=6, color=GRAY)
    nom = S1[np.isclose(S1.noise_strength, 1)].set_index("noise_model")
    for m, lab, c in S1_MODELS:
        r = nom.loc[m]
        ax.annotate("", (r.qber_z__Werner, r.qber_x__Werner), (r.qber_z__X, r.qber_x__X),
                    arrowprops=dict(arrowstyle="->", color=c, lw=.8, shrinkA=2, shrinkB=2))
        ax.plot(r.qber_z__X, r.qber_x__X, "o", ms=4, color=c,
                label=f"{lab}: {r.skr_bps__X:.0f}$\\to${r.skr_bps__Werner:.0f} bit/s")
        ax.plot(r.qber_z__Werner, r.qber_x__Werner, "o", ms=4, mfc="white", mec=c, mew=.9)
    ax.set(xlabel=r"$Z$-basis error $Q_Z$", ylabel=r"$X$-basis error $Q_X$", xlim=(0, .16), ylim=(0, .16))
    ax.legend(loc="center left", bbox_to_anchor=(1.0, .5), frameon=False, handletextpad=.3,
              title="filled: exact, open: Werner", title_fontsize=6)
    fig.savefig(OUT/"s1_nominal_plane.pdf", dpi=300)
    plt.close(fig)


def s1_plane():
    """Study 1 at s=1: exact error rates and where the Werner form moves them."""
    qz, qx = np.meshgrid(np.linspace(1e-3, .14, 300), np.linspace(1e-3, .14, 300))
    rx = 1-h(qx)-h(qz)
    fig, ax = plt.subplots(figsize=(COL, 2.0), layout="constrained")
    cs = ax.contour(qz, qx, rx, levels=[0, .2, .4, .6], colors="#bbbbbb", linewidths=.5)
    ax.clabel(cs, fmt=lambda v: f"$r$={v:.1f}", fontsize=5.5)
    ax.plot([0, .14], [0, .14], color=GRAY, ls=":", lw=.8)
    ax.text(.03, .036, r"$Q_X=Q_Z$", rotation=45, fontsize=6, color=GRAY)
    nom = S1[np.isclose(S1.noise_strength, 1)].set_index("noise_model")
    for (m, lab, c), mk in zip(S1_MODELS, "o^vsD"):
        r = nom.loc[m]
        ax.annotate("", (r.qber_z__Werner, r.qber_x__Werner), (r.qber_z__X, r.qber_x__X),
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=5, color=c, lw=.7, shrinkA=2.5, shrinkB=2.5))
        ax.plot(r.qber_z__X, r.qber_x__X, mk, ms=4, color=c,
                label=f"{lab}: {r.skr_bps__X:.1f}$\\to${r.skr_bps__Werner:.1f}")
        ax.plot(r.qber_z__Werner, r.qber_x__Werner, mk, ms=4, mfc="white", mec=c, mew=.8)
    ax.set(xlabel=r"$Z$-basis error $Q_Z$", ylabel=r"$X$-basis error $Q_X$", xlim=(0, .14), ylim=(0, .14),
           aspect="equal")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, .5), frameon=False, handletextpad=.3, fontsize=6,
              title="key rate (bit/s)\nexact$\\to$Werner", title_fontsize=6)
    fig.savefig(OUT/"s1_plane.pdf", dpi=300)
    plt.close(fig)


def margin_e7():
    """margin() with the E7 mixed-noise chains overlaid."""
    d = rows[rows.x_has_key & rows.werner_has_key & rows.exp.isin(["E2", "E3", "E4", "E5", "E6"])]
    d = d[np.isfinite(d.M) & np.isfinite(d.D)]
    e7 = rows[(rows.exp == "E7") & rows.x_has_key & rows.werner_has_key]
    e7 = e7[np.isfinite(e7.M) & np.isfinite(e7.D)]
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    ok, bad = d[~d.wrong_significant], d[d.wrong_significant]
    ax.scatter(100*ok.M, 100*ok.D, s=3, c=BLUE, alpha=.45, lw=0, label=f"all-AD, Werner correct ({len(ok)})", rasterized=True)
    ax.scatter(100*bad.M, 100*bad.D, s=18, c=BROWN, marker="X", lw=0, label=f"all-AD, Werner wrong ({len(bad)})")
    dep = e7[e7.R2_noise == "depolarizing"]
    ax.scatter(100*dep.M, 100*dep.D, s=10, marker="s", fc="none", ec=GRAY, lw=.6,
               label=f"E7 $R_2$ depolarizing ({len(dep)})")
    deph = e7[e7.R2_noise == "dephasing"]
    ax.scatter(100*deph.M, 100*deph.D, s=12, marker="D", fc="none", ec="k", lw=.6,
               label=f"E7 $R_2$ dephasing ({len(deph)})")
    dw = deph[deph.wrong_significant]
    ax.scatter(100*dw.M, 100*dw.D, s=12, marker="D", c="k", lw=0, label=f"E7 $R_2$ dephasing, wrong ({len(dw)})")
    ax.plot([0, 40], [0, 40], color="k", lw=.8)
    ax.text(27, 30.5, "$D=M$", rotation=36, fontsize=7)
    ax.fill_between([0, 40], [0, 40], 40, color=BROWN, alpha=.06, lw=0)
    ax.text(3, 33, "Werner picks the rival", fontsize=6.5, color=BROWN)
    ax.set(xlim=(0, 40), ylim=(-8, 40), xlabel=r"exact margin $M$ ($\times 100$)",
           ylabel=r"distortion spread $D$ ($\times 100$)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncols=2, frameon=False, fontsize=5.8, columnspacing=1)
    fig.savefig(OUT/"margin_e7.pdf", dpi=300)
    plt.close(fig)


def werner_checks():
    """(a) Werner error of chains without exact key; (b) the two Werner-only flagging rules."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL, 1.6), layout="constrained")
    nk = rows[~rows.x_has_key & (rows.exp != "E7")]
    bins = np.arange(.090, .1601, .002)
    agree = nk[~nk.false_key].qbar_werner_pick
    a.hist(agree, bins=bins, color="#bdbdbd", ec="white", lw=.3,
           label=f"Werner agrees ({len(agree)}, {(agree > .16).sum()} off-axis)")
    a.hist(nk[nk.false_key].qbar_werner_pick, bins=bins, color=BROWN, label=f"Werner claims key ({nk.false_key.sum()})")
    a.axvline(.110, color="k", lw=.7)
    a.axvline(.100, color="k", lw=.7, ls=":")
    a.set(xlabel=r"Werner error $\bar Q$", ylabel="chains, no exact key", xlim=(.09, .16), yscale="log", ylim=(.8, 600))
    a.legend(frameon=False, fontsize=5, loc="upper right", handlelength=1)
    a.set_title("(a) key verdict", fontsize=7)

    d = rows[rows.x_has_key & rows.werner_has_key & rows.exp.isin(["E2", "E3", "E4", "E5", "E6"])]
    d = d[np.isfinite(d.werner_margin)].merge(pd.read_csv(RES/"slow_clean_gap.csv"), on="id")
    wrong = d.wrong_significant.to_numpy()
    deltas = np.r_[0, np.geomspace(.1, 100, 120)]
    for col, ls, name in (("slow_clean_gap", "-", "slower, cleaner tree"), ("werner_margin", ":", "second-best tree")):
        m = 100*d[col].to_numpy()
        b.plot(deltas, [100*(m <= x).mean() for x in deltas], color=BLUE, ls=ls, label=f"chains, vs {name}")
        b.plot(deltas, [100*(wrong & (m <= x)).sum()/wrong.sum() for x in deltas], color=BROWN, ls=ls,
               label=f"failures, vs {name}")
    b.axvline(10, color=GRAY, lw=.6)
    b.set(xscale="symlog", xlim=(0, 100), ylim=(0, 102), xlabel=r"threshold on predicted gap (%)", ylabel="flagged (%)")
    b.legend(frameon=False, fontsize=5, loc="upper left")
    b.set_title("(b) swap-order check", fontsize=7)
    fig.savefig(OUT/"werner_checks.pdf", dpi=300)
    plt.close(fig)


def failure_conditions():
    """E6: where the four failures sit in lifetime spread and rival speed-up."""
    e = rows[(rows.exp == "E6") & rows.x_has_key & rows.werner_has_key].copy()
    e["spread"] = e.memory_times_s.apply(lambda t: max(t)/min(t))
    e["speed"] = e.T_best/e.T_rival
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    for ps, mk in ((False, "o"), (True, "^")):
        g = e[(e.p_swap_s <= .5) == ps]
        ax.scatter(g.spread, g.speed, s=3, marker=mk, c=BLUE if ps else "#aaaaaa", alpha=.5, lw=0, rasterized=True,
                   label=r"$p_\mathrm{swap}\leq0.5$" if ps else r"$p_\mathrm{swap}>0.5$")
    w = e[e.wrong_significant]
    ax.scatter(w.spread, w.speed, s=22, c=BROWN, marker="X", lw=0, label=f"Werner wrong ({len(w)})")
    ax.axhline(1, color="k", lw=.5)
    ax.set(xscale="log", xlabel=r"memory-lifetime spread $\max T_{1,i}/\min T_{1,i}$",
           ylabel=r"rival speed-up $\bar t(\tau^\star)/\bar t(\mathrm{rival})$")
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    fig.savefig(OUT/"failure_conditions.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    kappa_map(); phase(); margin(); case_sweep()
    s1_nominal(); s1_plane(); margin_e7(); werner_checks(); failure_conditions()
    print("figures written to", OUT)
