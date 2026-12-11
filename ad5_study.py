#!/usr/bin/env python3
"""When does a Werner-state planner pick the right swap tree in a 5-link chain
with amplitude-damping memories?

Experiments (see paper plan):
  E0 self-test (5-link tree enumeration and invariants)
  E1 analytic Werner distortion map on the (Q_Z, Q_X) plane
  E2 equal-timing control: deterministic instantaneous swaps
  E3 main phase diagram: T1 x p_swap x link pattern, homogeneous AD
  E4 one weak AD node at R1..R4
  E5 source fidelity F0
  E6 random all-AD ensemble (tests the predictors)
  E7 stress test: one node switched to dephasing / depolarizing

Run:   python ad5_study.py                 # all experiments, all cores
       python ad5_study.py --plot DIR      # redraw figures from saved CSVs
       python ad5_study.py --quick         # small smoke run
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from repeater_skr_v2 import EPS, XX, ZZ, initial_state
from swap_chain import (ChainScenario, swap_trees, tree_label, evaluate, simulate_tree,
                        node_channel, self_test as base_self_test)

LINKS = 5
TREES = swap_trees(LINKS)
LABELS = [tree_label(t) for t in TREES]
REPS = ("X", "Werner")
BLOCKS, BOOT = 60, 200
TIE_PERCENT = 1.0

PATTERNS = {
    "uniform": (0.05,)*5,
    "centre_bottleneck": (0.1, 0.1, 0.02, 0.1, 0.1),
    "edge_bottleneck": (0.1, 0.1, 0.1, 0.1, 0.02),
    "alternating": (0.1, 0.03, 0.1, 0.03, 0.1),
}
AD = ("amplitude_damping",)*6
BASE = ChainScenario(name="ad5", link_probabilities=PATTERNS["uniform"], node_noise=AD,
                     memory_times_s=(0.3,)*6, swap_success_probability=0.5, swap_time_s=1e-4)

# ---------------- experiment grid ----------------
def build_configs(quick=False):
    t1_grid = np.geomspace(0.01, 3.0, 8 if quick else 20)
    ps_grid = (0.5, 1.0) if quick else (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    trials = 6000 if quick else 18000
    cfgs = []
    def add(exp, sc, seed, trials=trials, **tags):
        cfgs.append(dict(exp=exp, scenario=sc, trials=trials, seed=seed, tags=tags))

    for pat, p in PATTERNS.items():                                        # E2
        for t1 in t1_grid:
            add("E2", replace(BASE, link_probabilities=p, memory_times_s=(float(t1),)*6,
                              swap_success_probability=1.0, swap_time_s=0.0),
                seed=len(cfgs), pattern=pat, T1=float(t1))
    for pat, p in PATTERNS.items():                                        # E3
        for ps in ps_grid:
            for t1 in t1_grid:
                add("E3", replace(BASE, link_probabilities=p, memory_times_s=(float(t1),)*6,
                                  swap_success_probability=ps),
                    seed=len(cfgs), pattern=pat, T1=float(t1), p_swap=ps)
    ratios = np.geomspace(1, 1/30, 4 if quick else 10)                     # E4
    for pat in ("uniform", "alternating"):
        for ps in (0.5, 0.9):
            for node in (1, 2, 3, 4):
                for r in ratios:
                    taus = [0.3]*6; taus[node] = 0.3*float(r)
                    add("E4", replace(BASE, link_probabilities=PATTERNS[pat], memory_times_s=tuple(taus),
                                      swap_success_probability=ps),
                        seed=len(cfgs), pattern=pat, p_swap=ps, weak_node=node, ratio=float(r))
    for pat in ("uniform", "edge_bottleneck"):                             # E5
        for f0 in (0.95, 0.97, 0.99, 0.999, 1.0):
            for t1 in t1_grid:
                add("E5", replace(BASE, link_probabilities=PATTERNS[pat], memory_times_s=(float(t1),)*6,
                                  initial_fidelity=f0),
                    seed=len(cfgs), pattern=pat, F0=f0, T1=float(t1))
    for pat in ("uniform", "edge_bottleneck"):                             # E7
        for other in ("dephasing", "depolarizing"):
            for t1 in t1_grid:
                noise = list(AD); noise[2] = other
                add("E7", replace(BASE, link_probabilities=PATTERNS[pat], memory_times_s=(float(t1),)*6,
                                  node_noise=tuple(noise)),
                    seed=len(cfgs), pattern=pat, R2_noise=other, T1=float(t1))
    rng = np.random.default_rng(2027)                                      # E6
    for k in range(200 if quick else 2000):
        sc = replace(BASE, name="ensemble",
                     link_probabilities=tuple(float(x) for x in rng.choice([0.3, 0.1, 0.03], LINKS)),
                     memory_times_s=tuple(float(x) for x in np.exp(rng.uniform(np.log(0.02), np.log(3.0), LINKS+1))),
                     swap_success_probability=float(rng.choice([0.3, 0.5, 0.7, 0.9, 1.0])),
                     swap_time_s=float(rng.choice([0.0, 1e-4, 1e-3])),
                     initial_fidelity=float(rng.choice([0.97, 0.99, 0.999])))
        add("E6", sc, seed=100000+k, trials=6000 if quick else 12000, k=k)
    for i, c in enumerate(cfgs):
        c["id"] = i
    return cfgs

# ---------------- one scenario ----------------
def run_config(cfg):
    s, t0 = cfg["scenario"], time.time()
    res = evaluate(s, TREES, cfg["trials"], cfg["seed"], REPS, BLOCKS, BOOT)
    n = len(TREES)
    x = np.array([res[i, "X"]["skr"] for i in range(n)])
    w = np.array([res[i, "Werner"]["skr"] for i in range(n)])
    bx = np.array([res[i, "X"]["boot"] for i in range(n)])
    best, pick = int(np.argmax(x)), int(np.argmax(w))
    x_key, w_key = x[best] > EPS, w.max() > EPS
    regret = 100*(x[best]-x[pick])/x[best] if x_key else np.nan
    diff = bx[best]-bx[pick]
    lo, hi = np.quantile(diff, [.025, .975])
    lo, hi = (100*lo/x[best], 100*hi/x[best]) if x_key else (np.nan, np.nan)
    if pick != best:
        rival = pick
    else:
        order = np.argsort(-w)
        rival = int(order[1])
    def ln_ratio(a, b):
        if a > EPS and b > EPS: return float(np.log(a/b))
        if a > EPS: return np.inf
        if b > EPS: return -np.inf
        return np.nan
    M = ln_ratio(x[best], x[rival])
    D = ln_ratio(w[rival], x[rival]) - ln_ratio(w[best], x[best]) if x[best] > EPS and x[rival] > EPS else (np.inf if w[rival] > EPS else np.nan)
    ws = np.sort(w)[::-1]
    m_w = ln_ratio(ws[0], ws[1])
    top = x > 0.5*x.max() if x_key else np.zeros(n, bool)
    kap = np.log(np.where(top, np.maximum(w, EPS)/np.maximum(x, EPS), 1.0))
    row = dict(id=cfg["id"], exp=cfg["exp"], **cfg["tags"],
               link_probabilities=list(s.link_probabilities), memory_times_s=list(s.memory_times_s),
               node_noise=list(s.node_noise), p_swap_s=s.swap_success_probability, t_swap_s=s.swap_time_s,
               F0_s=s.initial_fidelity, trials=cfg["trials"],
               x_best_tree=LABELS[best], werner_tree=LABELS[pick], rival_tree=LABELS[rival],
               x_best_skr=x[best], x_skr_of_werner_pick=x[pick], werner_pred_skr=w[pick],
               x_has_key=bool(x_key), werner_has_key=bool(w_key),
               false_no_key=bool(x_key and not w_key), false_key=bool(w_key and not x_key),
               strict_agree=bool(pick == best), werner_pick_zero_key=bool(x_key and w_key and x[pick] <= EPS),
               regret_percent=regret, regret_ci_low=lo, regret_ci_high=hi,
               correct=bool(x_key and w_key and (regret <= TIE_PERCENT or lo <= 0)),
               wrong_significant=bool(x_key and w_key and regret > TIE_PERCENT and lo > 0),
               M=M, D=D, slack=M-D if np.isfinite(M) and np.isfinite(D) else np.nan,
               werner_margin=m_w, kappa_spread_top=float(np.ptp(kap[top])) if top.sum() > 1 else 0.0,
               qx_best=res[best, "X"]["qber_x"], qz_best=res[best, "X"]["qber_z"],
               qx_rival=res[rival, "X"]["qber_x"], qz_rival=res[rival, "X"]["qber_z"],
               T_best=res[best, "X"]["mean_cycle_s"], T_rival=res[rival, "X"]["mean_cycle_s"],
               qbar_werner_pick=res[pick, "Werner"]["qber_x"],
               x_top2_margin_pct=100*(x[best]-np.sort(x)[-2])/x[best] if x_key else np.nan,
               seconds=time.time()-t0)
    trees = [dict(id=cfg["id"], tree=LABELS[i], x_skr=x[i], w_skr=w[i],
                  x_ci_low=np.quantile(bx[i], .025), x_ci_high=np.quantile(bx[i], .975),
                  qx=res[i, "X"]["qber_x"], qz=res[i, "X"]["qber_z"], fidelity=res[i, "X"]["fidelity"],
                  qbar_w=res[i, "Werner"]["qber_x"], T=res[i, "X"]["mean_cycle_s"],
                  r_x=res[i, "X"]["secret_fraction"], r_w=res[i, "Werner"]["secret_fraction"]) for i in range(n)]
    return row, trees

# ---------------- E0 ----------------
def self_test5():
    base_self_test()
    assert len(TREES) == 14 and len(set(LABELS)) == 14
    s = replace(BASE, swap_success_probability=0.5)
    w = (4*s.initial_fidelity-1)/3
    ideal = replace(s, memory_times_s=(None,)*6)
    instant = replace(s, link_probabilities=(1.,)*5, swap_success_probability=1., swap_time_s=0.)
    ref = simulate_tree(instant, TREES[0], 50, 1, "X")[0]
    depol = replace(s, node_noise=("depolarizing",)*6)
    for tree in TREES:
        for rep in REPS:
            np.testing.assert_allclose(simulate_tree(ideal, tree, 200, 1, rep)[0],
                                       np.tile([0, 0, w**5, -w**5, w**5, 0, 0], (200, 1)), atol=1e-12)
        np.testing.assert_allclose(simulate_tree(instant, tree, 50, 1, "X")[0], ref, atol=1e-12)
        np.testing.assert_allclose(simulate_tree(depol, tree, 300, 1, "Werner")[0],
                                   simulate_tree(depol, tree, 300, 1, "X")[0], atol=1e-12)
    t1 = simulate_tree(replace(s, swap_success_probability=1.), TREES[0], 4000, 2, "X")[1].mean()
    t2 = simulate_tree(s, TREES[0], 4000, 2, "X")[1].mean()
    assert t2 > 1.5*t1
    print("PASS (E0): 14 trees, noiseless 5-link invariants, tree invariance without storage, Werner exact for depolarizing, failure cost.")

# ---------------- E1 (analytic) ----------------
def h(q):
    q = np.clip(q, 1e-15, 1-1e-15)
    return -q*np.log2(q)-(1-q)*np.log2(1-q)

def ad_link_path(f0, n=200, tmax=1.5):
    """(Q_X, Q_Z) of one fresh link while both qubits are amplitude-damped for t/T1 in [0, tmax]."""
    out = []
    for tt in np.linspace(0, tmax, n):
        v = initial_state(1, f0)
        v = node_channel(node_channel(v, np.array([tt]), 1.0, "amplitude_damping", 0),
                         np.array([tt]), 1.0, "amplitude_damping", 1)
        out.append(((1-v[0, XX])/2, (1-v[0, ZZ])/2, tt))
    return np.array(out)

# ---------------- figures ----------------
CORRECT_C, WRONG_C, TIE_C = "#0072B2", "#D55E00", "#999999"

def style():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .2, "savefig.bbox": "tight"})

def save(fig, folder, name):
    for ext in ("png", "pdf"):
        fig.savefig(folder/f"{name}.{ext}", dpi=200)
    plt.close(fig)

def fig_kappa_map(folder, rows):
    qz, qx = np.meshgrid(np.linspace(0.001, 0.2, 300), np.linspace(0.001, 0.2, 300))
    rx = 1-h(qx)-h(qz)
    rw = 1-2*h((2*qx+qz)/3)
    with np.errstate(divide="ignore", invalid="ignore"):
        dk = np.where(rx > 0, 100*(np.maximum(rw, 0)-rx)/rx, np.nan)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    cmap = LinearSegmentedColormap.from_list("d", ["#2166ac", "white", "#b2182b"])
    im = ax.pcolormesh(qz, qx, np.clip(dk, -100, 100), cmap=cmap, vmin=-100, vmax=100, shading="auto")
    fig.colorbar(im, ax=ax, label="Werner secret-fraction error (%)")
    cs = ax.contour(qz, qx, rx, levels=[0, .1, .2, .3, .4, .5], colors="k", linewidths=.6)
    ax.clabel(cs, fmt=lambda v: f"r={v:.1f}", fontsize=7)
    ax.plot([0, .2], [0, .2], color="#555", ls=":", lw=1)
    for f0, c in ((0.95, "#1b9e77"), (0.99, "#7570b3"), (1.0, "#e7298a")):
        p = ad_link_path(f0)
        ax.plot(p[:, 1], p[:, 0], color=c, lw=2, label=f"one link, AD storage, F0={f0}")
    e = rows[(rows.exp == "E3") & rows.x_has_key]
    ax.scatter(e.qz_best, e.qx_best, s=6, c="k", alpha=.35, label="5-link outputs (E3, exact best tree)")
    ax.set(xlabel="Z-basis error $Q_Z$", ylabel="X-basis error $Q_X$", xlim=(0, .2), ylim=(0, .2),
           title="Werner distortion of the secret fraction under amplitude damping")
    ax.legend(fontsize=7, loc="upper left")
    save(fig, folder, "fig2_kappa_map")

def fig_criterion(folder, rows):
    d = rows[rows.x_has_key & rows.werner_has_key & rows.exp.isin(["E3", "E4", "E5", "E6"])].copy()
    d = d[np.isfinite(d.M) & np.isfinite(d.D)]
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for mask, c, lab in ((d.correct, CORRECT_C, "Werner correct (incl. ties ≤1%)"),
                         (d.wrong_significant, WRONG_C, "Werner wrong (regret >1%, CI>0)")):
        ax.scatter(100*d.M[mask], 100*d.D[mask], s=10 if c == CORRECT_C else 28, c=c, alpha=.5 if c == CORRECT_C else .9,
                   label=f"{lab}: {int(mask.sum())}", edgecolor="none")
    lim = max(5, np.nanpercentile(np.r_[100*d.M, 100*d.D], 99))
    ax.plot([0, lim], [0, lim], color="k", lw=1, label="M = D (decision boundary)")
    ax.set(xlim=(0, lim), ylim=(min(-lim/4, np.nanpercentile(100*d.D, 1)), lim),
           xlabel="Exact margin M = ln(SKR$_X$(best)/SKR$_X$(rival))  (×100)",
           ylabel="Distortion spread D = ln κ(rival) − ln κ(best)  (×100)",
           title="Werner errs only when D exceeds M")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, folder, "fig3_margin_vs_distortion")

def fig_phase(folder, rows):
    e = rows[rows.exp == "E3"]
    pats = list(PATTERNS)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True, layout="constrained")
    vmax = max(5, np.nanmax(np.where(e.x_has_key & e.werner_has_key, e.regret_percent, 0)))
    for ax, pat in zip(axes.flat, pats):
        g = e[e.pattern == pat]
        t1 = np.sort(g.T1.unique()); ps = np.sort(g.p_swap.unique())
        Z = np.full((len(ps), len(t1)), np.nan)
        for _, r in g.iterrows():
            i, j = np.searchsorted(ps, r.p_swap), np.searchsorted(t1, r.T1)
            Z[i, j] = r.regret_percent if r.x_has_key and r.werner_has_key else np.nan
        te = np.r_[t1[0]/np.sqrt(t1[1]/t1[0]), np.sqrt(t1[1:]*t1[:-1]), t1[-1]*np.sqrt(t1[-1]/t1[-2])]
        pe = np.r_[ps[0]-(ps[1]-ps[0])/2, (ps[1:]+ps[:-1])/2, ps[-1]+(ps[-1]-ps[-2])/2]
        ax.pcolormesh(te, pe, np.zeros_like(Z), cmap="Greys", vmin=0, vmax=4, shading="flat")
        im = ax.pcolormesh(te, pe, Z, cmap="Oranges", vmin=0, vmax=vmax, shading="flat")
        for _, r in g.iterrows():
            if not r.x_has_key:
                ax.plot(r.T1, r.p_swap, "s", color="#bbb", ms=5)
            if r.false_key:
                ax.plot(r.T1, r.p_swap, "^", color="k", ms=5, mfc="none")
            if r.wrong_significant:
                ax.plot(r.T1, r.p_swap, "x", color=WRONG_C, ms=7, mew=2)
            elif r.correct and not r.strict_agree:
                ax.plot(r.T1, r.p_swap, ".", color=TIE_C, ms=4)
        ax.set(xscale="log", title=f"{pat.replace('_', ' ')}  p={PATTERNS[pat]}")
        ax.grid(False)
    for ax in axes[-1]: ax.set_xlabel("Memory lifetime $T_1$ at every node (s)")
    for ax in axes[:, 0]: ax.set_ylabel("Swap success probability $p_{swap}$")
    fig.colorbar(im, ax=axes, label="Werner regret (% of best exact SKR)")
    axes[0, 0].plot([], [], "x", color=WRONG_C, mew=2, label="wrong (significant)")
    axes[0, 0].plot([], [], ".", color=TIE_C, label="different tree, within tie")
    axes[0, 0].plot([], [], "s", color="#bbb", label="no exact key")
    axes[0, 0].plot([], [], "^", color="k", mfc="none", label="Werner false key")
    axes[0, 0].legend(fontsize=7, loc="lower right")
    fig.suptitle("E3: Werner swap-order regret, homogeneous amplitude damping, 5 links", fontweight="bold")
    save(fig, folder, "fig4_phase_diagram")

def fig_case(folder, rows, trees):
    e = rows[rows.exp == "E3"]
    score = e.groupby(["pattern", "p_swap"]).apply(
        lambda g: (g.wrong_significant.sum(), np.nan_to_num(g.regret_percent).max()), include_groups=False)
    if not len(score):
        return None
    pat, ps = max(score.index, key=lambda k: score[k])
    g = e[(e.pattern == pat) & (e.p_swap == ps)].sort_values("T1")
    t = trees[trees.id.isin(g.id)].merge(g[["id", "T1"]], on="id")
    keyed = t.groupby("tree").x_skr.max().sort_values(ascending=False)
    show = list(keyed.index[:4])
    colors = dict(zip(show, ("#0072B2", "#D55E00", "#009E73", "#CC79A7")))
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True, layout="constrained", gridspec_kw=dict(height_ratios=[3, 2]))
    for lab in show:
        tt = t[t.tree == lab].sort_values("T1")
        axes[0].plot(tt.T1, tt.x_skr, color=colors[lab], lw=2, label=f"{lab} (exact)")
        axes[0].fill_between(tt.T1, tt.x_ci_low, tt.x_ci_high, color=colors[lab], alpha=.15, lw=0)
        axes[0].plot(tt.T1, tt.w_skr, color=colors[lab], lw=1.2, ls="--")
    axes[0].plot([], [], color="#444", ls="--", label="Werner prediction")
    axes[0].set(xscale="log", ylabel="Secret key rate (bit/s)", ylim=(0, None),
                title=f"Case study: {pat.replace('_', ' ')}, p_swap={ps}")
    axes[0].legend(fontsize=8)
    ok = g.x_has_key & g.werner_has_key
    axes[1].plot(g.T1[ok], g.regret_percent[ok], "o-", color=WRONG_C, label="Werner regret")
    axes[1].fill_between(g.T1[ok], g.regret_ci_low[ok], g.regret_ci_high[ok], color=WRONG_C, alpha=.15, lw=0)
    axes[1].axhline(TIE_PERCENT, color="#777", ls=":", lw=1, label="tie threshold 1%")
    axes[1].set(xscale="log", xlabel="Memory lifetime $T_1$ (s)", ylabel="Regret (%)")
    axes[1].legend(fontsize=8)
    save(fig, folder, "fig5_case_study")
    return pat, ps

def slow_clean_gap(trees):
    """Werner-only risk score: log ratio of Werner's pick to the best slower tree with lower Werner error."""
    def gap(g):
        p = g.loc[g.w_skr.idxmax()]
        c = g[(g["T"] > p["T"]) & (g.qbar_w < p.qbar_w) & (g.w_skr > 0)]
        return np.log(p.w_skr/c.w_skr.max()) if len(c) else np.inf
    return trees.groupby("id").apply(gap, include_groups=False).rename("slow_clean_gap")

def fig_rule(folder, rows, trees):
    d = rows[rows.x_has_key & rows.werner_has_key & rows.exp.isin(["E2", "E3", "E4", "E5", "E6"])].copy()
    d = d[np.isfinite(d.werner_margin)]
    d = d.merge(slow_clean_gap(trees[trees.id.isin(d.id)]), left_on="id", right_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    ax = axes[0]
    for mask, c, lab in ((d.correct, CORRECT_C, "correct"), (d.wrong_significant, WRONG_C, "wrong (significant)")):
        ax.scatter(100*d.werner_margin[mask], np.maximum(d.regret_percent[mask], 0.01), s=10, c=c, alpha=.6, label=lab, edgecolor="none")
    ax.set(xscale="symlog", yscale="log", xlabel="Werner's own predicted margin, top-1 vs top-2 (%, log ratio ×100)",
           ylabel="True regret (%) (floored at 0.01)", title="Can Werner tell when it might be wrong?")
    ax.legend(fontsize=8)
    ax = axes[1]
    deltas = np.r_[0, np.geomspace(0.1, 100, 80)]
    wrong = d.wrong_significant.to_numpy()
    for col, ls, name in (("werner_margin", ":", "top-1 vs top-2"), ("slow_clean_gap", "-", "vs best slower, cleaner tree")):
        m = 100*d[col].to_numpy()
        ax.plot(deltas, [(wrong & (m <= dl)).sum()/max(wrong.sum(), 1) for dl in deltas], color=WRONG_C, lw=2, ls=ls,
                label=f"wrong picks flagged ({name})")
        ax.plot(deltas, [(m <= dl).mean() for dl in deltas], color=CORRECT_C, lw=2, ls=ls,
                label=f"scenarios flagged ({name})")
    ax.axvline(10, color="#777", lw=.8)
    ax.set(xscale="symlog", xlabel="Threshold δ on Werner-predicted gap (%)", ylim=(0, 1.02),
           title=f"Trust rule (all-AD, {int(wrong.sum())} wrong of {len(d)})")
    ax.legend(fontsize=8)
    save(fig, folder, "fig7_trust_rule")

def fig_modifiers(folder, rows):
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), layout="constrained")
    e = rows[rows.exp == "E2"]
    ax = axes[0]
    g = e[e.x_has_key].groupby("pattern").agg(n=("id", "size"), wrong=("wrong_significant", "sum"), strict=("strict_agree", "mean"))
    ax.bar(g.index.str.replace("_", "\n"), g.n-g.wrong, color=CORRECT_C, label="correct")
    ax.bar(g.index.str.replace("_", "\n"), g.wrong, bottom=g.n-g.wrong, color=WRONG_C, label="wrong")
    ax.set(title="E2: equal timing (p_swap=1, t_swap=0)", ylabel="Scenarios with key"); ax.legend(fontsize=7)
    ax = axes[1]
    e = rows[(rows.exp == "E4") & rows.x_has_key & rows.werner_has_key]
    for (node, ps), g in e.groupby(["weak_node", "p_swap"]):
        g = g.groupby("ratio").regret_percent.max()
        ax.plot(1/g.index, g.values, marker="o", ms=3, ls="-" if ps == 0.5 else ":", label=f"R{int(node)}, p_swap={ps}")
    ax.set(xscale="log", xlabel="Weak-node lifetime reduction (×)", ylabel="Max regret (%)", title="E4: one weak AD node")
    ax.legend(fontsize=6, ncols=2)
    ax = axes[2]
    e = rows[(rows.exp == "E5") & rows.x_has_key & rows.werner_has_key]
    for pat, g in e.groupby("pattern"):
        s = g.groupby("F0").agg(mx=("regret_percent", "max"), ks=("kappa_spread_top", "median"))
        ax.plot(s.index, s.mx, "o-", label=f"{pat}: max regret")
        ax.plot(s.index, 100*s.ks, "s--", label=f"{pat}: median κ spread (×100)")
    ax.set(xlabel="Source fidelity F0", ylabel="%", title="E5: source fidelity"); ax.legend(fontsize=6)
    ax = axes[3]
    e = rows[rows.exp.isin(["E7", "E3"]) & rows.x_has_key & rows.werner_has_key]
    base = e[(e.exp == "E3") & (e.p_swap == 0.5) & e.pattern.isin(["uniform", "edge_bottleneck"])].assign(R2_noise="amplitude_damping")
    e = pd.concat([base, e[e.exp == "E7"]])
    for (pat, nz), g in e.groupby(["pattern", "R2_noise"]):
        g = g.sort_values("T1")
        ax.plot(g.T1, g.regret_percent, marker="o", ms=3, ls="-" if pat == "uniform" else ":", label=f"{pat}, R2={nz.replace('_', ' ')}")
    ax.set(xscale="log", xlabel="$T_1$ (s)", ylabel="Regret (%)", title="E7: one non-AD node at R2"); ax.legend(fontsize=6)
    save(fig, folder, "fig8_modifiers")

def summarise(rows, folder):
    out = []
    for exp, g in rows.groupby("exp"):
        k = g[g.x_has_key]
        dec = k[k.werner_has_key]
        wrong = dec[dec.wrong_significant]
        out.append(dict(exp=exp, scenarios=len(g), with_exact_key=len(k), false_no_key=int(k.false_no_key.sum()),
                        false_key=int(g.false_key.sum()), strict_disagree=int((~dec.strict_agree).sum()),
                        within_tie=int((dec.correct & ~dec.strict_agree).sum()), wrong_significant=len(wrong),
                        pick_zero_exact_key=int(dec.werner_pick_zero_key.sum()),
                        wrong_with_best_above_1bps=int((wrong.x_best_skr > 1).sum()),
                        median_regret_when_wrong=float(wrong.regret_percent.median()) if len(wrong) else 0.,
                        max_regret=float(dec.regret_percent.max()) if len(dec) else 0.))
    s = pd.DataFrame(out)
    s.to_csv(folder/"summary.csv", index=False, float_format="%.4g")
    return s

def make_figures(folder):
    style()
    rows = pd.read_pickle(folder/"rows.pkl")
    trees = pd.read_pickle(folder/"trees.pkl")
    fig_kappa_map(folder, rows)
    fig_criterion(folder, rows)
    fig_phase(folder, rows)
    case = fig_case(folder, rows, trees)
    fig_rule(folder, rows, trees)
    fig_modifiers(folder, rows)
    s = summarise(rows, folder)
    print(s.to_string(index=False))
    print("case-study slice:", case)

def case_sweep(folder, ids, workers):
    """Sweep p_swap through ensemble scenarios where Werner picked the wrong tree (Fig. 5b)."""
    style()
    rows = pd.read_pickle(folder/"rows.pkl")
    ps_grid = np.round(np.linspace(0.3, 1.0, 15), 3)
    cfgs = []
    for cid in ids:
        r = rows[rows.id == cid].iloc[0]
        sc = replace(BASE, name=f"case{cid}", link_probabilities=tuple(r.link_probabilities),
                     memory_times_s=tuple(r.memory_times_s), node_noise=tuple(r.node_noise),
                     swap_time_s=r.t_swap_s, initial_fidelity=r.F0_s)
        for ps in ps_grid:
            cfgs.append(dict(exp="case", scenario=replace(sc, swap_success_probability=float(ps)), trials=18000,
                             seed=500000+cid, tags=dict(case=int(cid), p_swap=float(ps)), id=len(cfgs)))
    cfgs.sort(key=lambda c: c["scenario"].swap_success_probability)
    with Pool(workers) as pool:
        out = pool.map(run_config, cfgs, chunksize=1)
    rr = pd.DataFrame([o[0] for o in out]); tt = pd.DataFrame([t for o in out for t in o[1]])
    rr.to_csv(folder/"case_sweep_scenarios.csv", index=False, float_format="%.6g")
    tt.to_csv(folder/"case_sweep_trees.csv", index=False, float_format="%.6g")
    fig, axes = plt.subplots(2, len(ids), figsize=(6*len(ids), 7), sharex=True, layout="constrained",
                             gridspec_kw=dict(height_ratios=[3, 2]), squeeze=False)
    for col, cid in enumerate(ids):
        g = rr[rr.case == cid].sort_values("p_swap")
        t = tt.merge(g[["id", "p_swap"]], on="id")
        show = list(dict.fromkeys(list(g.x_best_tree) + list(g.werner_tree)))[:4]
        colors = dict(zip(show, ("#0072B2", "#D55E00", "#009E73", "#CC79A7")))
        ax = axes[0, col]
        for lab in show:
            s = t[t.tree == lab].sort_values("p_swap")
            ax.plot(s.p_swap, s.x_skr, color=colors[lab], lw=2, label=f"{lab} (exact)")
            ax.fill_between(s.p_swap, s.x_ci_low, s.x_ci_high, color=colors[lab], alpha=.15, lw=0)
            ax.plot(s.p_swap, s.w_skr, color=colors[lab], lw=1.2, ls="--")
        ax.plot([], [], color="#444", ls="--", label="Werner prediction")
        r0 = rows[rows.id == cid].iloc[0]
        ax.set(ylabel="Secret key rate (bit/s)", ylim=(0, None),
               title=f"ensemble chain {cid}: p={tuple(r0.link_probabilities)}\nT1={tuple(np.round(r0.memory_times_s, 3))} s",)
        ax.title.set_fontsize(8)
        ax.legend(fontsize=7)
        ax = axes[1, col]
        ok = g.x_has_key & g.werner_has_key
        ax.plot(g.p_swap[ok], g.regret_percent[ok], "o-", color=WRONG_C, label="Werner regret")
        ax.fill_between(g.p_swap[ok], g.regret_ci_low[ok], g.regret_ci_high[ok], color=WRONG_C, alpha=.15, lw=0)
        ax.axhline(TIE_PERCENT, color="#777", ls=":", lw=1, label="tie threshold 1%")
        ax.set(xlabel="Swap success probability $p_{swap}$", ylabel="Regret (%)")
        ax.legend(fontsize=7)
    save(fig, folder, "fig5b_case_failures")
    print(rr[["case", "p_swap", "x_best_tree", "werner_tree", "x_best_skr", "regret_percent", "regret_ci_low",
              "wrong_significant", "T_best", "T_rival"]].sort_values(["case", "p_swap"]).to_string(index=False))

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("results_ad5"))
    p.add_argument("--plot", type=Path, help="only redraw figures from an existing results folder")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)-1))
    p.add_argument("--only", nargs="*", help="subset of experiments, e.g. E3 E6")
    p.add_argument("--case", type=int, nargs="*", help="with --plot: p_swap sweep through these scenario ids")
    args = p.parse_args()
    if args.plot and args.case:
        case_sweep(args.plot, args.case, args.workers); return
    if args.plot:
        make_figures(args.plot); return
    self_test5()
    cfgs = build_configs(args.quick)
    if args.only:
        cfgs = [c for c in cfgs if c["exp"] in args.only]
    folder = args.out/f"{'quick' if args.quick else 'full'}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    folder.mkdir(parents=True)
    (folder/"config.json").write_text(json.dumps(dict(
        n_configs=len(cfgs), trees=LABELS, patterns=PATTERNS, base=asdict(BASE), tie_percent=TIE_PERCENT,
        python=sys.version, numpy=np.__version__), indent=2, default=str)+"\n")
    cost = lambda c: c["trials"]/max(c["scenario"].swap_success_probability, .1)**2
    cfgs.sort(key=cost, reverse=True)
    rows, trees, t0 = [], [], time.time()
    print(f"{len(cfgs)} scenarios on {args.workers} workers -> {folder}", flush=True)
    with Pool(args.workers) as pool:
        for i, (r, t) in enumerate(pool.imap_unordered(run_config, cfgs, chunksize=1), 1):
            rows.append(r); trees.extend(t)
            if i % 100 == 0 or i == len(cfgs):
                el = time.time()-t0
                print(f"  {i}/{len(cfgs)}  {el/60:.1f} min elapsed, ~{el/i*(len(cfgs)-i)/60:.1f} min left", flush=True)
                pd.DataFrame(rows).to_pickle(folder/"rows.pkl"); pd.DataFrame(trees).to_pickle(folder/"trees.pkl")
    rows, trees = pd.DataFrame(rows).sort_values("id"), pd.DataFrame(trees)
    rows.to_pickle(folder/"rows.pkl"); trees.to_pickle(folder/"trees.pkl")
    rows.to_csv(folder/"scenarios.csv", index=False, float_format="%.6g")
    trees.to_csv(folder/"trees.csv", index=False, float_format="%.6g")
    print(f"simulation done in {(time.time()-t0)/60:.1f} min")
    make_figures(folder)
    print("Results:", folder.resolve())

if __name__ == "__main__":
    main()
