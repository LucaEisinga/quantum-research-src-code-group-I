"""Swap-tree simulator for a linear repeater chain.

Physics, key rate and projections are imported from repeater_skr_v2.py. Additions:
per-node memory noise type, probabilistic swaps with heralding latency, and
fixed swap trees in which a failed swap discards and regenerates its sub-chain.
Used by ad5_study.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import numpy as np

from repeater_skr_v2 import (A, B, ZZ, TRANSVERSE, project, initial_state, swap, observables, stats,
                             density, compact, I, PX, PY, PZ, memory)

@dataclass(frozen=True)
class ChainScenario:
    name: str
    link_probabilities: tuple
    # One entry per node: Alice, R1, ..., Bob. None = ideal memory.
    node_noise: tuple
    memory_times_s: tuple
    attempt_time_s: float = 0.00004
    initial_fidelity: float = 0.99
    swap_success_probability: float = 0.5
    # Bell measurement plus heralding of the outcome before the parent swap may start.
    swap_time_s: float = 0.0001
    sift_factor: float = 1.0

NODE_NOISE = ("dephasing", "depolarizing", "amplitude_damping")

# ---------------- swap trees ----------------
def swap_trees(links):
    """Distinct swap trees, one per class of equivalent swap permutations.

    A tree is a link index (leaf) or (node, left_subtree, right_subtree)."""
    trees = {}
    for order in permutations(range(1, links)):
        segs = list(range(links))
        bounds = [(j, j+1) for j in range(links)]
        for k in order:
            i = next(i for i, b in enumerate(bounds) if b[1] == k)
            segs[i:i+2] = [(k, segs[i], segs[i+1])]
            bounds[i:i+2] = [(bounds[i][0], bounds[i+1][1])]
        trees.setdefault(segs[0], order)
    return list(trees)

def tree_levels(tree):
    """Repeater nodes grouped by the round in which their swap can first run."""
    levels = {}
    def height(t):
        if isinstance(t, int):
            return 0
        h = 1+max(height(t[1]), height(t[2]))
        levels.setdefault(h, []).append(t[0])
        return h
    height(tree)
    return [sorted(levels[h]) for h in sorted(levels)]

def tree_label(tree):
    return " → ".join("+".join(f"R{k}" for k in level) for level in tree_levels(tree))

# ---------------- per-node memory ----------------
def node_channel(v, dt, tau, kind, side):
    """Memory channel on one qubit of each pair (side 0 = left, 1 = right); no projection."""
    if kind is None or tau is None:
        return v
    l = np.exp(-dt/tau)
    out = v.copy()
    own, other = (A, B) if side == 0 else (B, A)
    if kind == "depolarizing":
        out[:, own] *= l
        out[:, 2:] *= l[:, None]
    elif kind == "dephasing":
        out[:, TRANSVERSE] *= l[:, None]
    elif kind == "amplitude_damping":
        out[:, own] = l*v[:, own] + (1-l)
        out[:, TRANSVERSE] *= np.sqrt(l)[:, None]
        out[:, ZZ] = l*v[:, ZZ] + (1-l)*v[:, other]
    else:
        raise ValueError(kind)
    return out

def store(s, seg, now, rep):
    a, d, v, last = seg
    dt = np.maximum(now-last, 0)
    v = node_channel(v, dt, s.memory_times_s[a], s.node_noise[a], 0)
    v = node_channel(v, dt, s.memory_times_s[d], s.node_noise[d], 1)
    return project(v, rep)

def realize(s, tree, start, rng, rep):
    """Sample a segment for every trial. A failed swap discards both child segments,
    which are regenerated from the moment the failure is heralded."""
    n = len(start)
    if isinstance(tree, int):
        t = start + rng.geometric(s.link_probabilities[tree], n)*s.attempt_time_s
        return (tree, tree+1, project(initial_state(n, s.initial_fidelity), rep), t)
    state, ready = np.empty((n, 7)), np.empty(n)
    pending, begin = np.arange(n), start.copy()
    left_node = right_node = None
    while pending.size:
        left = realize(s, tree[1], begin[pending], rng, rep)
        right = realize(s, tree[2], begin[pending], rng, rep)
        left_node, right_node = left[0], right[1]
        finish = np.maximum(left[3], right[3]) + s.swap_time_s
        ok = rng.random(pending.size) < s.swap_success_probability
        if ok.any():
            sub = lambda seg: (seg[0], seg[1], seg[2][ok], seg[3][ok])
            merged = swap(store(s, sub(left), finish[ok], rep), store(s, sub(right), finish[ok], rep), rep)
            state[pending[ok]] = merged
            ready[pending[ok]] = finish[ok]
        begin[pending[~ok]] = finish[~ok]
        pending = pending[~ok]
    return (left_node, right_node, state, ready)

def simulate_tree(s, tree, trials, seed, rep):
    """Final states and delivery times; identical randomness for every representation."""
    _, _, v, t = realize(s, tree, np.zeros(trials), np.random.default_rng(seed), rep)
    return v, t

# ---------------- evaluation ----------------
def evaluate(s, trees, trials, seed, reps, blocks, boot_reps):
    """Predicted SKR (and bootstrap replicates) of every tree under every representation."""
    rng = np.random.default_rng(seed+1)
    idx = rng.integers(0, blocks, size=(boot_reps, blocks))
    out = {}
    for i, tree in enumerate(trees):
        for rep in reps:
            v, t = simulate_tree(s, tree, trials, seed+1000*i, rep)
            obs = observables(v)
            mu = obs.mean(axis=0)
            frac, skr = stats(mu, t.mean(), s.sift_factor)
            bo = obs.reshape(blocks, -1, 3).mean(axis=1)
            bt = t.reshape(blocks, -1).mean(axis=1)
            _, boot = stats(bo[idx].mean(axis=1), bt[idx].mean(axis=1), s.sift_factor) if boot_reps else (None, np.array([]))
            out[i, rep] = dict(skr=float(skr), boot=boot, qber_x=mu[0], qber_z=mu[1],
                               fidelity=mu[2], secret_fraction=float(frac), mean_cycle_s=float(t.mean()))
    return out

# ---------------- checks ----------------
def _kraus(kind, a):
    if kind == "amplitude_damping":
        return [np.diag([1, np.sqrt(a)]), np.array([[0, np.sqrt(1-a)], [0, 0]])]
    if kind == "dephasing":
        return [np.sqrt((1+a)/2)*I, np.sqrt((1-a)/2)*PZ]
    return [np.sqrt((1+3*a)/4)*I]+[np.sqrt((1-a)/4)*p for p in (PX, PY, PZ)]

def self_test():
    rng = np.random.default_rng(3)
    for _ in range(20):
        m = rng.normal(size=(4, 4))+1j*rng.normal(size=(4, 4)); m = m@m.conj().T
        m[(np.indices((4, 4)).sum(axis=0) != 3) & (~np.eye(4, dtype=bool))] = 0
        m /= np.trace(m)
        u = compact(m)[None, :]
        l, r = rng.uniform(.1, 1, 2)
        for kl in NODE_NOISE:
            for kr in NODE_NOISE:
                v = node_channel(node_channel(u, np.array([1.]), -1/np.log(l), kl, 0), np.array([1.]), -1/np.log(r), kr, 1)
                dm = sum(np.kron(x, y)@m@np.kron(x, y).conj().T for x in _kraus(kl, l) for y in _kraus(kr, r))
                np.testing.assert_allclose(density(v[0]), dm, atol=1e-12)
            same = node_channel(node_channel(u, np.array([1.]), -1/np.log(l), kl, 0), np.array([1.]), -1/np.log(r), kl, 1)
            np.testing.assert_allclose(same, memory(u, np.array([1.]), -1/np.log(l), -1/np.log(r), kl, 1, "X"), atol=1e-12)
    print("PASS: mixed per-node Kraus channels vs dense matrices, agreement with repeater_skr_v2.memory.")
