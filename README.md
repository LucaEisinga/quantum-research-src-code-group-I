# Repeater SKR comparison — version 2

Five independently applied noise models, three state representations, and four figures. The previous baseline chain, random seed, number of trials, ideal ASAP swap protocol and BB84 rate convention are retained. The example is simulated, not experimental data.

## Run

Python 3.10+; tested with NumPy 2.3.5, pandas 2.2.3, Matplotlib 3.10.8.

```bash
python -m pip install -r requirements.txt
python repeater_skr_v2.py --self-test
python repeater_skr_v2.py --config scenario_v2.json --out results
```

Or simply run `python repeater_skr_v2.py` using the defaults at the top of the script. Edit the `Scenario` and `Experiment` dataclasses or the JSON. To generate a fresh configuration: `python repeater_skr_v2.py --write-config my_scenario.json` (requires a new filename).

Each run gets a separate timestamped folder and scenario hash. When varying the physical scenario (link probabilities, memory lifetime, attempt duration, source fidelity, source error parameters, coherent drift rates, swapping etc.), use a descriptive new scenario name. 1–7 links are supported; larger chains require more scalable scheduling.

## Scenario and settings

Default chain: Alice — R1 — R2 — Bob; elementary success probabilities 0.30, 0.25, 0.005; 40 microseconds per parallel generation attempt. Memory lifetimes: 200, 100, 50, 200 ms. Common elementary source fidelity to Phi+ = 0.99. 30,000 trials, seed 2026.

| Setting | Meaning |
|---|---|
| link_probabilities | Probability per attempt, one per link |
| memory_times_s | One lifetime per node (including endpoints); null/None disables stochastic memory noise at that node |
| attempt_time_s | Synchronous generation attempt duration |
| initial_fidelity | Common elementary Werner-form fidelity |
| source_error_probability | Extra preparation error probability at strength 1 (default 0.03) |
| source_error_model | phase_flip (default), white_noise, product_00 |
| drift_rate_rad_s | Local Z-rotation angular velocity, common to all nodes (default 35 rad/s) |
| drift_rates_rad_s | Optional per-node list of angular velocities, including signs; overrides scalar |
| swap_policy | asap (left-first tie rule) or wait_all (left-to-right after all links succeed) |
| sift_factor | Asymptotic efficient BB84 = 1, symmetric sifting = 0.5 |
| representations | Any subset of X, Bell, Werner; include X for differences |
| noise_models | Any subset of the five model identifiers below |
| noise_strengths | Normalized noise multiplier grid (default 0 to 2, 21 points) |
| baseline_strength | Nominal point, which must occur in grid (default 1) |
| trials, seed | Monte Carlo sample size, seed |
| bootstrap_blocks, bootstrap_reps | Paired bootstrap settings; trials divisible by blocks; 0 reps disables CI |
| export_trials | true enables compressed trial-level outputs |
| dpi | PNG resolution |

For a strict one-operating-point experiment, set `"noise_strengths": [1.0]`. The optional sensitivity sweep varies the severity of each noise mechanism independently while holding topology, timing and other scenario settings fixed. Strength 1 means that model's nominal parameters, not equal physical process infidelity across channels. At strength 0 the extra selected noise is disabled; common source fidelity remains 0.99.

## Five models

We compare one additional noise process at a time. They are not composed into a simultaneous noise channel. The base elementary source state is common to all five.

| Identifier | Process |
|---|---|
| depolarizing | Independent local memory channel rho -> l rho + (1-l) I/2, l = exp(-s t/T) |
| dephasing | Independent local memory Z dephasing: off-diagonal elements contract by l = exp(-s t/T), populations unchanged |
| amplitude_damping | Independent local T1 relaxation to ground state, gamma = 1-exp(-s t/T1); T2 = 2T1 in the absence of extra dephasing |
| imperfect_source | Additional noise applied once to each prepared elementary pair, no extra memory noise; p_eff = 1-(1-p_nom)^s. Default: one-sided Z phase flip with that probability. Other options: white_noise (mix with I/4) or product_00 (mix with the product state |00>) |
| coherent_drift | Deterministic local coherent Z rotation U = exp(-i theta Z/2), theta = s omega t, per node; no additional stochastic memory noise |

Here s is the normalized strength, t is the storage interval, and T is the memory time in seconds. The source and drift choices are explicit illustrative definitions (the names alone do not uniquely fix a physical error process). Null memory time disables stochastic channels, not coherent drift; set a drift rate to zero for an ideal phase memory. Phase-flip probability and coherent rotations need not make SKR monotonic at arbitrarily large strengths. Default sweep is a modest parameter range.

The common geometric link-generation times are drawn once and reused for every model, representation and strength. Stored segments receive local noise on both endpoints before each merge. Ideal deterministic instantaneous Bell measurements, feed-forward Pauli correction on the right endpoint, then average over outcomes. No memory cutoffs, swap failures, gate errors, extra communication latency, multiplexing or purification. Changing this outcome-handling policy could change coherent-drift conclusions.

## State representations and key rate

X is now a **general complex X state**, represented exactly by seven real Pauli expectations, including XY and YX for imaginary anti-diagonal coherences:

    rho = (II + a ZI + b IZ + x XX + y YY + z ZZ + u XY + v YX)/4

Local Z rotations, the chosen channels, source preparations and averaged corrected swaps preserve this subspace. A generic coherent rotation about X or Y could leave the X-state subspace, and is not included. X is an exact reference within the stated model, not a full arbitrary density-matrix network simulation.

Bell-diagonal: bilateral Pauli twirl removes ZI, IZ, XY, YX. Werner: additionally sets XX, YY, ZZ to w, -w, w with w=(XX-YY+ZZ)/3. Both preserve Phi+ fidelity at each projection. These are numerical approximations after source preparation, each complete storage interval and swapping (not extra gates in the X network). The convention and timing of projection matter.

The standard asymptotic entanglement-based BB84 estimate uses fixed X/Z measurement bases, averaged QBER across completed pairs, and mean cycle time:

    QX = (1-XX)/2, QZ = (1-ZZ)/2
    r = max(0, 1-h2(mean QX)-h2(mean QZ))
    SKR = sift_factor*r / mean cycle time

This does not optimize measurement bases or correct untracked drift; no conditioning on individual wait times or BSM outcomes, and no finite-key calculation. Pair rate is identical across all models by construction.

    signed_difference = SKR_X - SKR_approx
    relative_difference = (SKR_X - SKR_approx)/SKR_X

Positive = underestimate; negative = overestimate. Undefined if SKR_X is zero (numerically <= 1e-12); raw SKR and signed differences in bits/s remain usable. Large percentages near zero reference should be interpreted with care. The paired block-bootstrap confidence intervals reflect Monte Carlo uncertainty, not model or parameter uncertainty. Relative intervals are omitted if fewer than 95% of bootstrap replicates have positive reference SKR.

## Four new figure exports

Each is produced in PNG and vector PDF:
1. `skr_x`: all five SKR curves for X.
2. `skr_bell`: all five curves for Bell-diagonal.
3. `skr_werner`: all five curves for Werner.
4. `skr_difference_comparison`: two-by-two heatmap, comparing Bell and Werner against X across all five models and strengths. Upper row shows signed difference in bits/s; lower row shows signed relative difference in percent (symmetrical log color scale, linear within ±1%). Blue indicates underestimation, red overestimation, gray undefined. Numbers beside each heatmap give nominal values; dashed lines bound the nominal strength column.

The three SKR plots have identical X/Y axes, model colors, markers and line styles, and 95% uncertainty shading. A single-point experiment shows markers and confidence bars. If some representations are deselected, only their requested SKR plots are generated; comparisons require X plus at least one approximation.

## Data exports

- results.csv — long format; includes source error probability for each condition, SKR, QBER, fidelity, pair rate, secret fraction and CIs.
- baseline.csv — nominal point only.
- comparison_wide.csv — representation-specific columns in one row per model and strength.
- pairwise_differences.csv — all available raw SKRs and pairwise signed differences, including Bell minus Werner.
- scenario_and_run.json — full config, software versions, trial-state columns, timing statistics.
- trials.npz (optional) — attempt_counts, cycle_duration_s, plus one (trials × 7) array per model/strength/representation. Columns ZI, IZ, XX, YY, ZZ, XY, YX; indices shared across models. This replaces the old 5-column representation.

Example analysis:

```python
import pandas as pd
d = pd.read_csv("results/YOUR_RUN/results.csv")
print(d.query("noise_strength == 1").pivot(
    index="noise_model", columns="representation", values="skr_bps"))
print(d.query("noise_strength == 1 and representation != 'X'")[[
    "noise_model", "representation", "relative_difference_percent"
]])
```

The supplied sample_results folder contains the actual default run.

## Swap-order study (5 links, amplitude damping)

`ad5_study.py` asks when a Werner-state planner picks the right swap tree on a 5-link chain (4 repeaters, 14 trees) with amplitude-damping memories. It uses the swap-tree simulator in `swap_chain.py`, runs only the X and Werner planners, and parallelises over scenarios with `multiprocessing`.

| Experiment | What varies |
|---|---|
| E0 | Self-test: 14 trees, noiseless 5-link invariants, Werner exact for depolarizing memory |
| E2 | Equal timing: swap success 1, swap time 0 |
| E3 | Common T1 (0.01–3 s) × swap success (0.3–1) × 4 link patterns |
| E4 | One weak node at R1–R4, T1 up to 30× shorter |
| E5 | Source fidelity 0.95–1 |
| E6 | 2,000 random all-damping chains |
| E7 | R2 switched to dephasing or depolarizing |

A choice counts as wrong only if its regret exceeds 1% and the 95% bootstrap interval excludes zero, so mirror-image ties are not counted as errors.

```bash
python ad5_study.py                     # all experiments on all cores (~40 min on 13 cores)
python ad5_study.py --quick             # smoke run
python ad5_study.py --only E3 E6        # subset
python ad5_study.py --plot results_ad5/full_20261211T151810Z                        # redraw figures
python ad5_study.py --plot results_ad5/full_20261211T151810Z --case 1577 1393 3144  # re-simulate failing chains over p_swap
python make_report_figures.py results_ad5/full_20261211T151810Z                     # report figures -> report_figures/
```

`results_ad5/full_20261211T151810Z/` holds the full run: `scenarios.csv` (one row per scenario), `trees.csv` (per-tree SKR, QBER and delivery time), `summary.csv`, `case_sweep_*.csv`, the pickled tables used by `--plot`, and the figures. Werner made a significant wrong choice in 4 of 1,364 random chains with key and in none of the structured chains with equal memory lifetimes. With a dephasing node at R2 it failed in 4 of 29 chains, losing up to 100% of the key.

## Checks and sources

`--self-test` compares Kraus-channel formulas, coherent Z rotation, source preparation and swapping against independent full-density-matrix calculations; also tests arbitrary complex X matrices, positivity and fidelity preservation of twirling, noiseless limits for all five channels, perfect-link limits, phase recovery under opposite rotations and the relative-error sign.

Reference conventions:
- T. Coopmans, *Tools for the design of quantum repeater networks*, section 6.3, eq. 6.16 (BB84 secret fraction divided by mean waiting time): https://repository.tudelft.nl/file/File_61cd524d-efac-44c6-8238-7325d6347190#page=127
- *Tools for quantum network design* (Werner-state twirling convention): https://doi.org/10.1116/5.0024062
- IBM Quantum Learning, *Noise and errors* (coherent errors as deterministic unitary misrotations): https://quantum.cloud.ibm.com/learning/en/courses/tools-for-quantum-advantage/noise-and-errors
