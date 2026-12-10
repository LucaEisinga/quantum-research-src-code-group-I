#!/usr/bin/env python3
"""Monte Carlo comparison of X, Bell-diagonal and Werner state models.

Install: python -m pip install numpy pandas matplotlib
Run:     python repeater_skr_v2.py
Check:   python repeater_skr_v2.py --self-test
Config:  python repeater_skr_v2.py --write-config scenario.json
         python repeater_skr_v2.py --config scenario.json --out results

All times are seconds. See the configuration at the top and README for assumptions.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, SymLogNorm

# ===================== EDIT YOUR SCENARIO HERE =====================
@dataclass(frozen=True)
class Scenario:
    name: str = "three_links_bottleneck"
    link_probabilities: tuple = (0.30, 0.25, 0.005)
    # Ordered Alice, repeater 1, repeater 2, Bob; None = ideal memory.
    memory_times_s: tuple = (0.200, 0.100, 0.050, 0.200)
    attempt_time_s: float = 0.00004
    initial_fidelity: float = 0.99  # elementary Werner state, target Phi+
    # Additional preparation error used only for imperfect_source.
    source_error_probability: float = 0.03  # at strength 1
    source_error_model: str = "phase_flip"  # phase_flip, white_noise, product_00
    # Systematic local Z-rotation angular velocity (rad/s), only coherent_drift.
    drift_rate_rad_s: float = 35.0
    drift_rates_rad_s: tuple | None = None  # optional per-node override
    swap_policy: str = "asap"       # "asap" or "wait_all"
    sift_factor: float = 1.0        # asymptotic efficient BB84; 0.5 for symmetric sifting

@dataclass(frozen=True)
class Experiment:
    representations: tuple = ("X", "Bell", "Werner")
    noise_models: tuple = ("depolarizing", "dephasing", "amplitude_damping",
                           "imperfect_source", "coherent_drift")
    # Dimensionless model-specific noise multiplier; 1 = nominal parameters.
    noise_strengths: tuple = tuple(np.linspace(0, 2, 21).round(8))
    baseline_strength: float = 1.0
    trials: int = 30_000
    seed: int = 2026
    bootstrap_blocks: int = 60
    bootstrap_reps: int = 400
    export_trials: bool = False    # optional compressed per-trial arrays
    dpi: int = 200

SCENARIO = Scenario()
EXPERIMENT = Experiment()
# ==================================================================

# General complex X state: seven real Pauli expectations.
# rho=(II + a ZI + b IZ + x XX + y YY + z ZZ + u XY + v YX)/4.
# XY/YX encode imaginary anti-diagonal coherences created by coherent Z drift.
A, B, XX, YY, ZZ, XY, YX = range(7)
STATE_COLUMNS = ("ZI", "IZ", "XX", "YY", "ZZ", "XY", "YX")
TRANSVERSE = [XX, YY, XY, YX]
REPS = ("X", "Bell", "Werner")
NOISE = ("depolarizing", "dephasing", "amplitude_damping",
         "imperfect_source", "coherent_drift")
NOISE_LABELS = {
    "depolarizing": "Depolarizing memory",
    "dephasing": "Dephasing memory",
    "amplitude_damping": "Amplitude damping",
    "imperfect_source": "Imperfect source",
    "coherent_drift": "Coherent drift",
}
NOISE_COLORS = dict(zip(NOISE, ("#0072B2", "#009E73", "#D55E00", "#CC79A7", "#6A3D9A")))
NOISE_MARKERS = dict(zip(NOISE, ("o", "s", "^", "D", "v")))
NOISE_STYLES = dict(zip(NOISE, ("-", "--", "-.", ":", (0, (5, 2, 1, 2)))))
REP_LABELS = {"X": "X state", "Bell": "Bell-diagonal", "Werner": "Werner state"}
EPS = 1e-12

def validate(s, e):
    p = np.asarray(s.link_probabilities, float)
    if not 1 <= len(p) <= 7 or np.any(~np.isfinite(p)) or np.any((p <= 0) | (p > 1)):
        raise ValueError("Use 1–7 links with probabilities in (0,1].")
    if len(s.memory_times_s) != len(p)+1:
        raise ValueError("Provide exactly one memory time per node (number of links + 1).")
    if any(t is not None and (not np.isfinite(t) or t <= 0) for t in s.memory_times_s):
        raise ValueError("Memory times must be positive finite numbers or None.")
    if not np.isfinite(s.attempt_time_s) or s.attempt_time_s <= 0:
        raise ValueError("attempt_time_s must be positive.")
    if not 0 <= s.initial_fidelity <= 1 or not 0 < s.sift_factor <= 1:
        raise ValueError("Fidelity must be in [0,1], sift factor in (0,1].")
    if not 0 <= s.source_error_probability < 1:
        raise ValueError("source_error_probability must be in [0,1).")
    if s.source_error_model not in ("phase_flip", "white_noise", "product_00"):
        raise ValueError("Unknown source_error_model.")
    if not np.isfinite(s.drift_rate_rad_s):
        raise ValueError("drift_rate_rad_s must be finite.")
    if s.drift_rates_rad_s is not None and (
            len(s.drift_rates_rad_s) != len(p)+1 or
            any(not np.isfinite(rate) for rate in s.drift_rates_rad_s)):
        raise ValueError("drift_rates_rad_s needs one finite rate per node.")
    if s.swap_policy not in ("asap", "wait_all"):
        raise ValueError("Unknown swap policy.")
    for chosen, available, label in [(e.representations, REPS, "representations"), (e.noise_models, NOISE, "noise models")]:
        if not chosen or len(set(chosen)) != len(chosen) or not set(chosen) <= set(available):
            raise ValueError(f"Invalid or duplicate {label}; choose from {available}.")
    ns = np.asarray(e.noise_strengths, float)
    if len(ns) == 0 or np.any(~np.isfinite(ns)) or np.any(ns < 0) or len(set(ns)) != len(ns):
        raise ValueError("Use unique, finite, nonnegative noise strengths.")
    if not np.any(np.isclose(ns, e.baseline_strength, rtol=0, atol=EPS)):
        raise ValueError("baseline_strength must occur in noise_strengths.")
    if e.bootstrap_blocks < 2 or e.trials < e.bootstrap_blocks or e.trials % e.bootstrap_blocks:
        raise ValueError("trials must be divisible by bootstrap_blocks, with at least 2 blocks.")
    if e.bootstrap_reps < 0 or e.dpi <= 0:
        raise ValueError("bootstrap_reps cannot be negative; dpi must be positive.")

def project(state, rep):
    """Physical twirling map (used as approximation, not an extra network gate)."""
    v = np.array(state, copy=True)
    if rep == "X":
        return v
    v[..., [A, B, XY, YX]] = 0  # bilateral Pauli twirl
    if rep == "Werner":
        w = (v[..., XX] - v[..., YY] + v[..., ZZ])/3
        v[..., XX], v[..., YY], v[..., ZZ] = w, -w, w
    elif rep != "Bell":
        raise ValueError(rep)
    return v

def initial_state(n, fidelity):
    w = (4*fidelity-1)/3
    return np.tile([0., 0., w, -w, w, 0., 0.], (n,1))

def source_probability(p, strength):
    """Monotonic bounded probability; p_eff = 1 - (1-p)^strength."""
    return -np.expm1(strength*np.log1p(-p))

def prepare_link(n, s, noise, strength, rep):
    """Common base source; extra preparation error in the source-only model."""
    v = initial_state(n, s.initial_fidelity)
    if noise == "imperfect_source":
        p = source_probability(s.source_error_probability, strength)
        if s.source_error_model == "phase_flip":
            # Apply Z to one half of the pair with probability p.
            v[:, TRANSVERSE] *= 1-2*p
        elif s.source_error_model == "white_noise":
            v *= 1-p  # mix with I/4
        elif s.source_error_model == "product_00":
            v = (1-p)*v + p*np.array([1,1,0,0,1,0,0])
        else:
            raise ValueError(s.source_error_model)
    return project(v, rep)

def attenuation(dt, tau, strength):
    return np.ones_like(dt, dtype=float) if tau is None else np.exp(-strength*dt/tau)

def rotate_z(v, theta_left, theta_right):
    """Local U=exp(-i theta Z/2); transverse T transforms R(thetaL) T R(thetaR)^T."""
    cl, sl = np.cos(theta_left), np.sin(theta_left)
    cr, sr = np.cos(theta_right), np.sin(theta_right)
    x,y,u,w = v[:,XX],v[:,YY],v[:,XY],v[:,YX]
    out = v.copy()
    out[:,XX] = cl*cr*x-cl*sr*u-sl*cr*w+sl*sr*y
    out[:,XY] = cl*sr*x+cl*cr*u-sl*sr*w-sl*cr*y
    out[:,YX] = sl*cr*x-sl*sr*u+cl*cr*w-cl*sr*y
    out[:,YY] = sl*sr*x+sl*cr*u+cl*sr*w+cl*cr*y
    return out

def memory(state, dt, tau_left, tau_right, noise, strength, rep,
           drift_left=0., drift_right=0.):
    """Only the selected noise acts, followed by the representation projection.

    Depolarizing: local l*rho+(1-l)*I/2.
    Amplitude damping: T1 relaxation, gamma=1-l, T2=2*T1.
    Dephasing: local off-diagonal contraction l.
    Coherent drift: deterministic local Z rotations with theta=rate*dt*strength.
    Imperfect source: no storage noise (preparation error handled in prepare_link).
    """
    if noise == "imperfect_source":
        return project(state, rep)
    if noise == "coherent_drift":
        return project(rotate_z(state, strength*drift_left*dt,
                                 strength*drift_right*dt), rep)
    l, r = attenuation(dt, tau_left, strength), attenuation(dt, tau_right, strength)
    v = state.copy()
    if noise == "depolarizing":
        v[:, A] *= l
        v[:, B] *= r
        v[:, 2:] *= (l*r)[:, None]
    elif noise == "amplitude_damping":
        a, b = state[:, A], state[:, B]
        v[:, A] = l*a + (1-l)
        v[:, B] = r*b + (1-r)
        v[:, TRANSVERSE] *= np.sqrt(l*r)[:, None]
        v[:, ZZ] = l*r*state[:, ZZ] + l*(1-r)*a + (1-l)*r*b + (1-l)*(1-r)
    elif noise == "dephasing":
        v[:, TRANSVERSE] *= (l*r)[:, None]
    else:
        raise ValueError(noise)
    return project(v, rep)

def swap(left, right, rep):
    """Ideal Bell measurement, outcome-dependent Pauli correction on RIGHT endpoint,
    then discard the measurement outcome (average corrected states, not postselection).
    In Pauli coordinates r_out[i,j] = sign[j]*r_left[i,j]*r_right[j,j].
    """
    v = np.empty_like(left)
    v[:, A] = left[:, A]
    v[:, B] = left[:, B]*right[:, ZZ]
    v[:, XX] = left[:, XX]*right[:, XX]
    v[:, YY] = -left[:, YY]*right[:, YY]
    v[:, ZZ] = left[:, ZZ]*right[:, ZZ]
    v[:, XY] = -left[:, XY]*right[:, YY]
    v[:, YX] = left[:, YX]*right[:, XX]
    return project(v, rep)

def make_schedule(s, e):
    """Independent parallel geometric generation, common to all models."""
    rng = np.random.default_rng(e.seed)
    attempts = rng.geometric(np.asarray(s.link_probabilities), size=(e.trials, len(s.link_probabilities)))
    times = attempts*s.attempt_time_s
    order = np.argsort(attempts, axis=1, kind="stable")
    # Precompute order groups once. Stable ties are processed from left to right.
    orders, labels = np.unique(order, axis=0, return_inverse=True)
    groups = [(tuple(o), np.flatnonzero(labels == i)) for i,o in enumerate(orders)]
    return attempts, times, groups

def simulate(s, times, groups, rep, noise, strength):
    """Swap adjacent ready segments ASAP; wait_all is a controlled alternative."""
    n, L = times.shape
    output = np.empty((n, len(STATE_COLUMNS)))
    tau = s.memory_times_s
    drift = s.drift_rates_rad_s if s.drift_rates_rad_s is not None else [s.drift_rate_rad_s]*(L+1)
    # A segment is (left_node, right_node, state array, last_update_time).
    def merge(left, right, now):
        a, b, v, tl = left
        c, d, w, tr = right
        assert b == c
        v = memory(v, np.maximum(now-tl, 0), tau[a], tau[b], noise, strength, rep, drift[a], drift[b])
        w = memory(w, np.maximum(now-tr, 0), tau[c], tau[d], noise, strength, rep, drift[c], drift[d])
        return a, d, swap(v, w, rep), now
    if s.swap_policy == "wait_all":
        now = times.max(axis=1)
        segment = (0,1,prepare_link(n,s,noise,strength,rep),times[:,0])
        for j in range(1,L):
            segment = merge(segment,(j,j+1,prepare_link(n,s,noise,strength,rep),times[:,j]),now)
        a,b,v,last = segment
        output[:] = memory(v, now-last, tau[a],tau[b],noise,strength,rep,drift[a],drift[b])
        return output
    for order, idx in groups:
        t = times[idx]
        segments = {}
        for j in order:
            now = t[:,j]
            segment = (j,j+1,prepare_link(len(idx),s,noise,strength,rep),now)
            # Merge left first, then right, using the same deterministic tie rule.
            left = next((k for k,v in segments.items() if v[1] == segment[0]),None)
            if left is not None:
                segment = merge(segments.pop(left),segment,now)
            right = segments.pop(segment[1],None)
            if right is not None:
                segment = merge(segment,right,now)
            segments[segment[0]] = segment
        assert len(segments) == 1 and segments[0][1] == L
        output[idx] = segments[0][2]
    return output

def entropy(p):
    p = np.clip(np.asarray(p, float),0,1)
    q = np.clip(p,EPS,1-EPS)
    return np.where((p==0)|(p==1),0,-p*np.log2(q)-(1-p)*np.log2(1-q))

def key_fraction(qx,qz):
    return np.maximum(0,1-entropy(qx)-entropy(qz))

def observables(v):
    return np.column_stack(((1-v[:,XX])/2,(1-v[:,ZZ])/2,(1+v[:,XX]-v[:,YY]+v[:,ZZ])/4))

def stats(mean, duration, sift):
    qx,qz,f = np.moveaxis(mean,-1,0)
    r = key_fraction(qx,qz)
    return r, sift*r/duration

def relative(x, other):
    x,other=np.broadcast_arrays(np.asarray(x,float),np.asarray(other,float))
    diff = np.where(np.abs(x-other) <= EPS, 0., x-other)
    return np.divide(diff,x,out=np.full(x.shape,np.nan),where=x>EPS)

def interval(v):
    finite = np.asarray(v)[np.isfinite(v)]
    # Avoid presenting a conditional interval when reference frequently vanishes.
    if len(v)==0 or len(finite)<0.95*len(v):
        return np.nan,np.nan
    return tuple(np.quantile(finite,[.025,.975]))

def scenario_id(s):
    physical=asdict(s); physical.pop("name")
    return hashlib.sha256(json.dumps(physical,sort_keys=True).encode()).hexdigest()[:12]

def run(s,e,folder):
    validate(s,e)
    folder.mkdir(parents=True,exist_ok=False)
    attempts,times,groups=make_schedule(s,e)
    duration=times.max(axis=1)
    Bn=e.bootstrap_blocks
    block_t=duration.reshape(Bn,-1).mean(axis=1)
    # Paired block-bootstrap resampling indices, common across every model and strength.
    rng=np.random.default_rng(e.seed+1)
    idx=rng.integers(0,Bn,size=(e.bootstrap_reps,Bn))
    bt=block_t[idx].mean(axis=1)
    reps=e.representations
    rows=[]
    raw={"attempt_counts":attempts,"cycle_duration_s":duration} if e.export_trials else None
    for noise in e.noise_models:
        for strength in sorted(e.noise_strengths):
            records={}
            for rep in reps:
                v=simulate(s,times,groups,rep,noise,strength)
                obs=observables(v)
                mu=obs.mean(axis=0)
                if np.any(obs < -1e-9) or np.any(obs > 1+1e-9):
                    raise RuntimeError("Unphysical observable; check model.")
                f,skr=stats(mu,duration.mean(),s.sift_factor)
                blocks=obs.reshape(Bn,-1,3).mean(axis=1)
                _,boot=stats(blocks[idx].mean(axis=1),bt,s.sift_factor)
                records[rep]=(mu,float(f),float(skr),boot)
                if raw is not None:
                    raw[f"{noise}__{strength:.12g}__{rep}"]=v
            for rep,(mu,f,skr,boot) in records.items():
                x=records.get("X")
                delta=float(x[2]-skr) if x is not None else np.nan
                if abs(delta) <= EPS: delta = 0.
                rel=float(relative(x[2],skr)) if x is not None else np.nan
                br=relative(x[3],boot) if x is not None else np.full(e.bootstrap_reps,np.nan)
                lo,hi=interval(boot); rl,rh=interval(br)
                rows.append(dict(scenario=s.name,scenario_id=scenario_id(s),noise_model=noise,
                    noise_strength=float(strength),representation=rep,trials=e.trials,
                    effective_source_error_probability=(source_probability(s.source_error_probability,strength) if noise=="imperfect_source" else 0.),
                    seed=e.seed,mean_cycle_s=duration.mean(),pair_rate_hz=1/duration.mean(),
                    qber_x=mu[0],qber_z=mu[1],fidelity_phi_plus=mu[2],secret_fraction=f,
                    skr_bps=skr,skr_ci_low=lo,skr_ci_high=hi,
                    x_reference_skr_bps=x[2] if x is not None else np.nan,
                    absolute_difference_bps=delta,relative_difference=rel,
                    relative_difference_percent=100*rel,relative_ci_low_percent=100*rl,
                    relative_ci_high_percent=100*rh,
                    bootstrap_reference_positive_fraction=float(np.isfinite(br).mean()) if x is not None and len(br) else np.nan))
        print(f"Completed {noise}",flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(folder/"results.csv",index=False,float_format="%.12g")
    baseline=df[np.isclose(df.noise_strength,e.baseline_strength,rtol=0,atol=EPS)].copy()
    baseline.to_csv(folder/"baseline.csv",index=False,float_format="%.12g")
    pivot=df.pivot(index=["scenario_id","noise_model","noise_strength"],columns="representation",
                   values=["skr_bps","relative_difference_percent","qber_x","qber_z","fidelity_phi_plus"])
    pivot.columns=["__".join(c) for c in pivot.columns]
    pivot.reset_index().to_csv(folder/"comparison_wide.csv",index=False,float_format="%.12g")
    # All three pairwise signed SKR differences, including Bell-Werner, for analysis.
    rates=df.pivot(index=["scenario_id","noise_model","noise_strength"],columns="representation",values="skr_bps")
    for first,second in (("X","Bell"),("X","Werner"),("Bell","Werner")):
        if first in rates and second in rates:
            rates[first+"_minus_"+second+"_bps"]=rates[first]-rates[second]
    rates.reset_index().to_csv(folder/"pairwise_differences.csv",index=False,float_format="%.12g")
    meta={"scenario_id":scenario_id(s),"scenario":asdict(s),"experiment":asdict(e),
          "model_version":2,"python":sys.version,"numpy":np.__version__,"pandas":pd.__version__,
          "matplotlib":matplotlib.__version__,"mean_link_attempts":attempts.mean(axis=0).tolist(),
          "mean_cycle_s":float(duration.mean()),"median_cycle_s":float(np.median(duration)),
          "p95_cycle_s":float(np.quantile(duration,.95)),
          "trial_array_columns":list(STATE_COLUMNS),
          "key_rate_method":"sift_factor * max(0,1-h(mean QX)-h(mean QZ))/mean cycle time"}
    (folder/"scenario_and_run.json").write_text(json.dumps(meta,indent=2)+"\n")
    if raw is not None:
        np.savez_compressed(folder/"trials.npz",**raw)
    plots(df,baseline,s,e,folder)
    print("\nBaseline (noise strength = "+str(e.baseline_strength)+")")
    print(baseline[["noise_model","representation","skr_bps","relative_difference_percent","qber_x","qber_z"]].to_string(index=False,float_format=lambda x:f"{x:.5g}"))
    print("\nResults:",folder.resolve())
    return df

def save_figure(fig, folder, name, dpi):
    for ext in ("png", "pdf"):
        fig.savefig(folder/f"{name}.{ext}", dpi=dpi)
    plt.close(fig)

def plots(df,baseline,s,e,folder):
    """Three SKR plots (one per representation) + one direct comparison figure."""
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":.20,"figure.dpi":120})
    strengths=np.sort(np.asarray(e.noise_strengths,float))
    ymin=0
    ymax=max(float(df.skr_bps.max()),float(df.skr_ci_high.fillna(0).max()),1)*1.08
    # A common scale on all three figures makes cross-representation comparison fair.
    span=max(strengths[-1]-strengths[0],.15)
    lo=max(0.,strengths[0]-.025*span)
    hi=strengths[-1]+.04*span
    if len(strengths)==1:
        lo=max(0.,strengths[0]-.15); hi=strengths[0]+.15
    for rep in e.representations:
        fig,ax=plt.subplots(figsize=(9,5.4),layout="constrained")
        fig.suptitle(f"{REP_LABELS[rep]} — secret key rate",fontsize=17,fontweight="bold")
        for j,noise in enumerate(e.noise_models):
            g=df[(df.representation==rep)&(df.noise_model==noise)].sort_values("noise_strength")
            x=g.noise_strength.to_numpy(); y=g.skr_bps.to_numpy()
            c=NOISE_COLORS[noise]
            ax.plot(x,y,color=c,linestyle=NOISE_STYLES[noise],marker=NOISE_MARKERS[noise],
                    markersize=5,markevery=(j,max(5,len(x)//6)) if len(x)>5 else 1,
                    lw=2,label=NOISE_LABELS[noise],alpha=.95)
            low=g.skr_ci_low.to_numpy(); high=g.skr_ci_high.to_numpy()
            if len(x)>1:
                ax.fill_between(x,low,high,color=c,alpha=.11,linewidth=0)
            elif np.isfinite(low[0]) and np.isfinite(high[0]):
                ax.errorbar(x,y,yerr=[np.maximum(y-low,0),np.maximum(high-y,0)],
                            fmt="none",ecolor=c,capsize=3)
        ax.axvline(e.baseline_strength,color="#777777",lw=.9,zorder=0,label="Nominal strength")
        ax.set(xlabel="Normalized noise strength (1 = nominal)",
               ylabel="Secret key rate (bits/s)",xlim=(lo,hi),ylim=(ymin,ymax))
        ax.legend(loc="upper right",frameon=True,framealpha=.95,fontsize=9,ncols=2)
        ax.set_title(f"{s.name.replace('_',' ')} · {e.trials:,} paired trials",loc="left",fontsize=10,color="#555555")
        fig.text(.5,.01,"Shading: 95% Monte Carlo bootstrap intervals. Noise levels are model-specific.",
                 fontsize=9,color="#555555",ha="center")
        # Add bottom space for the methodological caption.
        fig.get_layout_engine().set(rect=(0,.035,1,.965))
        save_figure(fig,folder,f"skr_{rep.lower()}",e.dpi)

    approximations=[r for r in ("Bell","Werner") if r in e.representations]
    if "X" not in e.representations or not approximations:
        fig,ax=plt.subplots(figsize=(8,2.2)); ax.axis("off")
        ax.text(.5,.5,"Select X and at least one approximation to plot differences.",
                ha="center",va="center")
        save_figure(fig,folder,"skr_difference_comparison",e.dpi)
        return

    # Rows: five noise models. Columns: every sweep strength.
    # Top: signed absolute difference; bottom: whiteboard signed relative difference.
    # Shared color scales across Bell and Werner make cross-model comparisons possible.
    def matrix(rep,col):
        return (df[df.representation==rep].pivot(index="noise_model",columns="noise_strength",values=col)
                .reindex(index=e.noise_models,columns=strengths).to_numpy())
    def maximum_abs(mats,minimum):
        finite=np.concatenate([v[np.isfinite(v)] for v in mats])
        return max(float(np.max(np.abs(finite))) if finite.size else 0,minimum)
    abs_mats=[matrix(r,"absolute_difference_bps") for r in approximations]
    rel_mats=[matrix(r,"relative_difference_percent") for r in approximations]
    ab_lim=maximum_abs(abs_mats,.01)
    rel_lim=maximum_abs(rel_mats,1.)
    norms=[TwoSlopeNorm(vmin=-ab_lim,vcenter=0,vmax=ab_lim),
           SymLogNorm(linthresh=1.,vmin=-rel_lim,vmax=rel_lim,base=10)]
    cmap=matplotlib.colormaps["RdBu"].copy()
    cmap.set_bad("#D6D6D6")
    if len(strengths)>1:
        mid=(strengths[1:]+strengths[:-1])/2
        edges=np.r_[strengths[0]-(mid[0]-strengths[0]),mid,strengths[-1]+(strengths[-1]-mid[-1])]
    else:
        edges=np.array([strengths[0]-.5,strengths[0]+.5])
    labels=[NOISE_LABELS[n] for n in e.noise_models]
    nominal_idx=int(np.argmin(np.abs(strengths-e.baseline_strength)))
    ticks=np.unique(np.r_[strengths[::max(1,(len(strengths)-1)//5)],strengths[-1],strengths[nominal_idx]])
    # Show an additional nominal-value column as text, not pretending it is another strength.
    fig,axes=plt.subplots(2,len(approximations),squeeze=False,
                         figsize=(7*len(approximations),7.7),layout="constrained")
    fig.suptitle("SKR differences relative to the X-state reference",fontsize=17,fontweight="bold")
    for row,mats in enumerate((abs_mats,rel_mats)):
        for j,(rep,m) in enumerate(zip(approximations,mats)):
            ax=axes[row,j]
            mesh=ax.pcolormesh(edges,np.arange(len(labels)+1)-.5,np.ma.masked_invalid(m),
                               cmap=cmap,norm=norms[row],shading="flat")
            ax.set_ylim(len(labels)-.5,-.5)
            ax.set_yticks(range(len(labels)),labels if j==0 else [""]*len(labels))
            ax.set_xticks(ticks,[f"{v:g}" for v in ticks])
            ax.set_xlabel("Normalized noise strength")
            ax.set_title(f"{REP_LABELS[rep]} · "+("signed difference (bits/s)" if row==0 else "relative difference (%)"),
                         fontsize=11,fontweight="bold")
            ax.grid(False)
            ax.axvline(edges[nominal_idx],color="#222222",linewidth=1.2,linestyle="--")
            ax.axvline(edges[nominal_idx+1],color="#222222",linewidth=1.2,linestyle="--")
            # Append readable nominal numbers inside a neutral column to the right.
            width=edges[-1]-edges[0]
            pad=width*.22
            ax.set_xlim(edges[0],edges[-1]+pad)
            ax.text(edges[-1]+pad/2,-.68,"Nominal",ha="center",va="bottom",fontsize=9)
            for i,v in enumerate(m[:,nominal_idx]):
                unit="%" if row else ""
                val="N/A" if not np.isfinite(v) else f"{v:+.2f}{unit}"
                ax.text(edges[-1]+pad/2,i,val,ha="center",va="center",fontsize=9,color="#252525")
            ax.axvline(edges[-1],color="#CCCCCC",lw=.8)
        cb=fig.colorbar(mesh,ax=list(axes[row]),orientation="horizontal",shrink=.70,pad=.09,aspect=45)
        cb.set_label("X − approximation (bits/s)" if row==0 else
                     "100 × (X − approximation) / X (%) · symmetric log scale",fontsize=10)
    fig.text(.5,.012,"Blue: approximation underestimates  ·  Red: overestimates  ·  Gray: undefined when SKR(X) = 0  ·  Dashed: nominal strength",
             ha="center",fontsize=9,color="#555555")
    fig.get_layout_engine().set(rect=(0,.035,1,.965))
    save_figure(fig,folder,"skr_difference_comparison",e.dpi)

# Independent full-density-matrix checks for the complex-X formulas.
I=np.eye(2,dtype=complex)
PX=np.array([[0,1],[1,0]],complex)
PY=np.array([[0,-1j],[1j,0]],complex)
PZ=np.diag([1,-1]).astype(complex)
OPS=np.array([np.kron(PZ,I),np.kron(I,PZ),np.kron(PX,PX),np.kron(PY,PY),np.kron(PZ,PZ),np.kron(PX,PY),np.kron(PY,PX)])
PHI=np.array([1,0,0,1],complex)/np.sqrt(2)
def density(v):
    return (np.eye(4)+np.einsum("i,ijk->jk",v,OPS))/4
def compact(rho):
    return np.array([np.trace(rho@o).real for o in OPS])
def dense_swap(rho,sigma):
    rho4=np.kron(rho,sigma).reshape((2,)*8)
    output=np.zeros((4,4),complex)
    for p in (I,PX,PY,PZ):
        bell=(np.kron(I,p)@PHI).reshape(2,2)
        unnorm=np.einsum("bc,abcdABCD,BC->adAD",bell.conj(),rho4,bell).reshape(4,4)
        correction=np.kron(I,p)
        output+=correction@unnorm@correction.conj().T
    return output
def dense_memory(rho,l,r,noise):
    def ks(a):
        if noise=="amplitude_damping":
            return [np.diag([1,np.sqrt(a)]),np.array([[0,np.sqrt(1-a)],[0,0]])]
        if noise=="dephasing":
            return [np.sqrt((1+a)/2)*I,np.sqrt((1-a)/2)*PZ]
        return [np.sqrt((1+3*a)/4)*I]+[np.sqrt((1-a)/4)*p for p in (PX,PY,PZ)]
    out=np.zeros((4,4),complex)
    for x in ks(l):
        for y in ks(r):
            k=np.kron(x,y); out+=k@rho@k.conj().T
    return out
def self_test():
    rng=np.random.default_rng(14)
    for _ in range(20):
        # Random complex positive X states with both anti-diagonal coherences.
        m=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)); m=m@m.conj().T
        m[(np.indices((4,4)).sum(axis=0)!=3)&(~np.eye(4,dtype=bool))]=0
        m=m/np.trace(m)
        n=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)); n=n@n.conj().T
        n[(np.indices((4,4)).sum(axis=0)!=3)&(~np.eye(4,dtype=bool))]=0
        n=n/np.trace(n)
        np.testing.assert_allclose(density(compact(m)),m,atol=1e-12)
        u,v=compact(m)[None,:],compact(n)[None,:]
        ds=dense_swap(m,n)
        np.testing.assert_allclose(density(swap(u,v,"X")[0]),ds,atol=1e-12)
        assert np.min(np.linalg.eigvalsh(ds))>=-1e-12
        for noise in ("depolarizing","dephasing","amplitude_damping"):
            l,r=rng.uniform(.1,1,2)
            dm=dense_memory(m,l,r,noise)
            result=memory(u,np.array([1.]),-1/np.log(l),-1/np.log(r),noise,1,"X")
            np.testing.assert_allclose(density(result[0]),dm,atol=1e-12)
        left_angle,right_angle=rng.uniform(-3,3,2)
        def rot(theta):
            return np.diag(np.exp(-1j*theta*np.array([1,-1])/2))
        unit=np.kron(rot(left_angle),rot(right_angle))
        drift=memory(u,np.array([1.]),None,None,"coherent_drift",1.,"X",left_angle,right_angle)
        np.testing.assert_allclose(density(drift[0]),unit@m@unit.conj().T,atol=1e-12)
        for rep in REPS:
            proj=project(u,rep)
            np.testing.assert_allclose(project(proj,rep),proj)
            assert np.min(np.linalg.eigvalsh(density(proj[0])))>=-1e-12
            np.testing.assert_allclose(observables(proj)[0,2],observables(u)[0,2])
    s=Scenario(); e=replace(Experiment(),trials=600,bootstrap_blocks=6)
    attempts,t,groups=make_schedule(s,e)
    ideal=replace(s,initial_fidelity=1.,link_probabilities=(1.,1.,1.))
    _,ti,gi=make_schedule(ideal,e)
    for rep in REPS:
        np.testing.assert_allclose(simulate(ideal,ti,gi,rep,"amplitude_damping",1),initial_state(e.trials,1.))
    np.testing.assert_allclose(relative(10,8),.2)
    assert np.isnan(relative(0,0))
    for policy in ("asap","wait_all"):
        ss=replace(s,swap_policy=policy)
        x=simulate(ss,t,groups,"X","depolarizing",1.)
        for rep in ("Bell","Werner"):
            np.testing.assert_allclose(simulate(ss,t,groups,rep,"depolarizing",1.),x,atol=1e-12)
        w=((4*s.initial_fidelity-1)/3)**len(s.link_probabilities)
        for noise in NOISE:
            for rep in REPS:
                y=simulate(ss,t,groups,rep,noise,0.)
                np.testing.assert_allclose(y,np.tile([0,0,w,-w,w,0,0],(e.trials,1)),atol=1e-12)
    # Check each preparation channel against independently constructed density matrices.
    rho=density(initial_state(1,s.initial_fidelity)[0]); p=s.source_error_probability
    z=np.kron(I,PZ)
    expected={"phase_flip":(1-p)*rho+p*z@rho@z,
              "white_noise":(1-p)*rho+p*np.eye(4)/4,
              "product_00":(1-p)*rho+p*np.diag([1,0,0,0])}
    for kind,dm in expected.items():
        st=prepare_link(1,replace(s,source_error_model=kind),"imperfect_source",1.,"X")
        np.testing.assert_allclose(density(st[0]),dm,atol=1e-12)
    np.testing.assert_allclose(source_probability(p,1.),p)
    # Opposite coherent rotations on one memory undo each other in X, not after twirling.
    init=initial_state(1,1.)
    phase=rotate_z(init,np.array([.4]),np.array([0.]))
    assert abs(phase[0,XY])>.1
    np.testing.assert_allclose(rotate_z(phase,np.array([-.4]),np.array([0.])),init,atol=1e-12)
    assert not np.allclose(rotate_z(project(phase,"Bell"),np.array([-.4]),np.array([0.])),init)
    print("PASS: complex-X dense Kraus/rotation/Bell-swap checks, source preparation, twirls, zero noise for all models, perfect links, depolarizing equivalence, coherent phase recovery, relative-error convention.")

def load_config(path):
    payload=json.loads(Path(path).read_text())
    def section(cls,base,key):
        data=payload.get(key,{})
        unknown=set(data)-{f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown {key} settings: {unknown}")
        return replace(base,**data)
    unknown=set(payload)-{"scenario","experiment"}
    if unknown:
        raise ValueError(f"Unknown config sections: {unknown}")
    return section(Scenario,SCENARIO,"scenario"),section(Experiment,EXPERIMENT,"experiment")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,help="JSON scenario and experiment overrides")
    p.add_argument("--write-config",type=Path,help="Write default JSON configuration and exit")
    p.add_argument("--out",type=Path,default=Path("results"),help="Parent output directory; each run gets a unique subfolder")
    p.add_argument("--self-test",action="store_true",help="Validate the quantum formulas using full density matrices")
    args=p.parse_args()
    if args.self_test:
        self_test(); return
    if args.write_config:
        with args.write_config.open("x") as f:
            json.dump({"scenario":asdict(SCENARIO),"experiment":asdict(EXPERIMENT)},f,indent=2)
        print("Wrote",args.write_config);return
    s,e=load_config(args.config) if args.config else (SCENARIO,EXPERIMENT)
    safe="".join(c if c.isalnum() or c in "-_" else "_" for c in s.name)[:80] or "scenario"
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run(s,e,args.out/f"{safe}_{scenario_id(s)}_{stamp}")

if __name__=="__main__":
    main()
