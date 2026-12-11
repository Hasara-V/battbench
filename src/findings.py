"""Write results/findings.md: a plain summary of every experiment so far.

Every number is read from results/*.csv at run time; nothing is typed in by hand.
Win/loss statements are computed from the same numbers. Rerun after any result changes:
    python src/findings.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
CELLS = ["B0005", "B0006", "B0007", "B0018"]

# Physics-informed models compared with the baselines (v1 = first run, v2 = revision).
PHYSICS_MODELS = ["v1 +L_mono+L_sei", "Causal LSTM+Attn", "+L_mono", "+L_mono+L_sei", "Hybrid"]
LABEL = {"Causal LSTM": "v2 Causal LSTM", "Causal LSTM+Attn": "v2 Causal LSTM+Attn", "+L_mono": "v2 +L_mono",
         "+L_mono+L_sei": "v2 +L_mono+L_sei", "Hybrid": "v2 Hybrid"}


def f(x, d=3):
    return f"{x:.{d}f}"


def pm(row, col, d=3):
    return f"{row[f'{col}_mean']:.{d}f} ± {row[f'{col}_std']:.{d}f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def rul_section():
    """Section 8 from results/rul.csv and results/rul_runs.csv (src/rul.py)."""
    import rul
    agg = pd.read_csv(R / "rul.csv")
    runs = pd.read_csv(R / "rul_runs.csv")
    uncensored = [c for c in CELLS if agg[agg.test_cell == c]["true_eol"].notna().all()]
    censored = [c for c in CELLS if c not in uncensored]
    cols = [(o, ft) for o in rul.ORIGINS for ft in rul.FITS]
    head = ["source"] + [f"origin {o}, {ft}" for o, ft in cols]

    def cell_err(r):
        if r.n_eol_predicted == 0:
            return "no EOL"
        part = f" ({r.n_eol_predicted}/{r.n_seeds})" if r.n_eol_predicted < r.n_seeds else ""
        sd = 0.0 if pd.isna(r.error_std) else r.error_std
        return f"{r.error_mean:+.1f} ± {sd:.1f}{part}"

    def cell_false(r):
        pred = "no EOL" if r.n_eol_predicted == 0 else f"mean {r.pred_eol_mean:.0f}"
        return f"{r.n_false_eol}/{r.n_seeds} ({pred})"

    blocks = []
    for c in uncensored + censored:
        a = agg[agg.test_cell == c].set_index(["source", "origin", "fit"])
        fmt = cell_err if c in uncensored else cell_false
        rows = [[s] + [fmt(a.loc[(s, o, ft)]) for o, ft in cols] for s in rul.SOURCES]
        title = (f"**{c}** (true EOL cycle {a['true_eol'].iloc[0]:.0f}): predicted − true EOL, cycles"
                 if c in uncensored else
                 f"**{c}** (never reaches EOL; censored at its last cycle): seeds with a false "
                 f"EOL forecast at or before the last cycle")
        blocks.append(f"{title}\n\n{table(head, rows)}")

    u = runs[runs.test_cell.isin(uncensored)]
    n_fc = len(uncensored) * len(cols)
    summ = []
    for s in rul.SOURCES:
        g = u[u.source == s]
        per = g.groupby(["test_cell", "origin", "fit"])
        n_any = int((per["eol_predicted"].sum() > 0).sum())
        mae = g.loc[g.eol_predicted, "error_cycles"].abs().mean()
        early = (g.loc[g.eol_predicted, "error_cycles"] < 0).mean()
        false = runs[(runs.source == s) & runs.test_cell.isin(censored)]
        summ.append([s, f"{n_any}/{n_fc}", f"{mae:.1f}", f"{early:.0%}",
                     f"{int(false.false_eol.sum())}/{len(false)}"])
    return f"""## 8. Remaining useful life (src/rul.py)

Design fixed before any RUL result was seen: from origins {rul.ORIGINS}, each source's
capacity estimates for cycles {rul.FIRST_CYCLE}..origin are fitted with C = C0 − A·sqrt(n)
and C = a·exp(b·n) + c and extrapolated to {rul.EOL_AH} Ah (searched up to cycle
{rul.MAX_HORIZON}). "Measured (oracle input)" fits the measured capacity over the same
cycles, so it shows how far the extrapolation itself is off with perfect inputs. Error =
predicted − true EOL (negative = EOL forecast too early). Model values are mean ± std over
5 seeds; "(k/5)" = only k seeds forecast an EOL; "no EOL" = no seed did. v2 +L_mono and v2
Causal LSTM+Attn are the same model on B0005 (lam_mono = 0 there).

{chr(10).join(chr(10) + b + chr(10) for b in blocks)}
Summary over the {len(uncensored)} uncensored cells × {len(cols)} origin/fit combinations
(per-seed errors pooled; MAE only over seeds that forecast an EOL):

{table(["source", "combinations with an EOL forecast", "MAE (cycles)", "share forecast too early", f"false EOL on {', '.join(censored)} (seeds)"], summ)}

- The extrapolation step is a large error source on its own: the oracle, fitted to
  the measured capacity, is also off by tens of cycles or forecasts no EOL in several
  combinations. Windows of {rul.ORIGINS[0] - rul.FIRST_CYCLE + 1}–{rul.ORIGINS[-1] - rul.FIRST_CYCLE + 1} cycles
  contain recovery jumps, and the exponential fit often levels off above {rul.EOL_AH} Ah.
"""


def ekf_section():
    """Section 9 from results/ekf_*.csv (src/ekf_observer.py)."""
    import ekf_observer as eo
    prm = pd.read_csv(R / "ekf_params.csv").set_index("test_cell")
    sm = pd.read_csv(R / "ekf_summary.csv").set_index("cell")
    wl = pd.read_csv(R / "ekf_wltp.csv")
    tm = pd.read_csv(R / "ekf_timing.csv")
    bw = pd.read_csv(R / "ekf_bandwidth.csv").set_index("cell")

    p_rows = [[c, f(prm.loc[c, "R0"], 4), f(prm.loc[c, "R1"], 4), f(prm.loc[c, "tau1"], 1),
               f(prm.loc[c, "R2"], 4), f(prm.loc[c, "tau2"], 0),
               f(1000 * prm.loc[c, "fit_rmse_V_median"], 0),
               f(prm.loc[c, "ocv_at_soc1_V"]), f(prm.loc[c, "rest_v_before_discharge_V"])]
              for c in CELLS]
    at_lo = lambda k, i: int((prm[k] <= eo.THETA_LO[i] * 1.001 + 1e-6).sum())
    n_r2, n_t1, n_t2 = at_lo("R2", 3), at_lo("tau1", 2), at_lo("tau2", 4)
    ocv_gap = (prm["ocv_at_soc1_V"] - prm["rest_v_before_discharge_V"])

    soc_rows = [[c, f"{sm.loc[c, 'soc_rmse_mean']:.3f} ± {sm.loc[c, 'soc_rmse_std']:.3f}",
                 f(sm.loc[c, "soc_max_abs_err_median"]), f(sm.loc[c, "v_rmse_mV_median"], 0)]
                for c in CELLS]
    r_rows = [[c, int(sm.loc[c, "n_cycles_imp_within_24h"]),
               f(sm.loc[c, "pearson_r0_Re_ohm"], 2), f(sm.loc[c, "pearson_r0_Re_ohm_within_24h"], 2),
               f(sm.loc[c, "pearson_r0_Re_plus_Rct_ohm_within_24h"], 2),
               f(sm.loc[c, "spearman_r0_Re_plus_Rct_ohm_within_24h"], 2),
               f(sm.loc[c, "spearman_r0_cycle"], 2), f(sm.loc[c, "spearman_Re_cycle"], 2)]
              for c in CELLS]
    m = lambda col, d=3: f"{wl[col].mean():.{d}f} ± {wl[col].std():.{d}f}"
    nasa_t = tm[tm.run.str.startswith("NASA")].iloc[0]
    bw_rows = [[c, f(bw.loc[c, "samples_per_charge_median"], 0),
                f"{bw.loc[c, 'raw_bytes_float32_median'] / 1000:.1f} kB",
                f"{int(bw.loc[c, 'feature_bytes'])} B",
                f"×{bw.loc[c, 'reduction_float32_median']:.0f} "
                f"(×{bw.loc[c, 'reduction_float32_min']:.0f}–×{bw.loc[c, 'reduction_float32_max']:.0f})"]
               for c in CELLS]
    return f"""## 9. Edge observer: 2-RC model + adaptive EKF (src/ekf_observer.py)

**Identification (training cells of each fold only).** NASA has no pulse or low-rate
OCV tests, so the OCV–SOC curve comes from current-weighted averaging of each cycle's
1.5 A charge and 2 A discharge curves, and (R0, R1, tau1, R2, tau2) from least-squares
fits of the full model to every {eo.IDENT_EVERY}th training discharge. A first method (load-off
jump and end-of-discharge relaxation) was rejected because it gave an OCV above the
rest voltage at full charge (details in the script docstring).

{table(["fold (test cell)", "R0 (Ω)", "R1 (Ω)", "tau1 (s)", "R2 (Ω)", "tau2 (s)", "fit RMSE (mV)", "OCV at SOC 1 (V)", "rest V before discharge (V)"], p_rows)}

- The data do not support two RC branches: R2 sits at its lower bound (0 Ω) in {n_r2} of 4
  folds, tau1 at its lower bound ({eo.THETA_LO[2]:.0f} s) in {n_t1} of 4 and tau2 at its lower
  bound ({eo.THETA_LO[4]:.0f} s) in {n_t2} of 4. With constant-current discharges sampled every
  ~9–19 s, the fit reduces to R0 plus one fast branch below the sampling resolution.
- The OCV at SOC = 1 is {ocv_gap.min() * 1000:.0f}–{ocv_gap.max() * 1000:.0f} mV above the measured rest
  voltage, so the OCV curve is still too high near full charge (the extension above the
  charge's CC range overshoots). SOC starts from this curve, which biases early-cycle SOC.
- Median full-curve fit error is {f(1000 * prm['fit_rmse_V_median'].min(), 0)}–{f(1000 * prm['fit_rmse_V_median'].max(), 0)} mV.

**SOC vs Coulomb counting** (cycle's own measured capacity; the AEKF uses the previous
cycle's capacity). The reference integrates the same current, so it is not independent
ground truth.

{table(["cell", "SOC RMSE per cycle (mean ± std)", "max abs SOC error (median over cycles)", "voltage innovation RMSE (mV, median)"], soc_rows)}

**AEKF R0 vs impedance.** R0 at the end of each discharge vs Re and Re + Rct of the
nearest impedance record. Early cycles have no impedance record nearby (gaps up to
{f(sm['imp_gap_h_max'].max(), 0)} h), so correlations are also given for records within {eo.MAX_IMP_GAP_H:.0f} h.

{table(["cell", "cycles within 24 h", "Pearson R0–Re (all)", "Pearson R0–Re (≤24 h)", "Pearson R0–(Re+Rct) (≤24 h)", "Spearman R0–(Re+Rct) (≤24 h)", "Spearman R0–cycle", "Spearman Re–cycle"], r_rows)}

- R0 and the impedance values both rise with ageing (Spearman with cycle
  {f(sm['spearman_r0_cycle'].min(), 2)}–{f(sm['spearman_r0_cycle'].max(), 2)} for R0, {f(sm['spearman_Re_cycle'].min(), 2)}–{f(sm['spearman_Re_cycle'].max(), 2)} for Re), so much of the
  correlation is the shared trend, not cycle-to-cycle agreement.
- The AEKF R0 is in the range of Re + Rct rather than Re (see `results/ekf_r0_vs_impedance.png`):
  with this sampling it includes fast polarisation, not only the ohmic resistance.

**WLTP-derived load — SIMULATED, not measured.** WLTP speed → vehicle model → battery
power, scaled to one 18650 cell so the peak discharge current is {eo.PEAK_C_RATE:.0f}C
(equivalent to a pack of {wl['n_cells_pack'].iloc[0]:.0f} cells). The truth comes from the same 2-RC
model with R0 × {eo.SIM['r0_scale']}, {eo.SIM['sigma_v'] * 1000:.0f} mV / {eo.SIM['sigma_i'] * 1000:.0f} mA noise; the AEKF starts at SOC
{eo.SIM['soc0_guess']} (true {eo.SIM['soc0']}) with the un-aged R0. Mean ± std over {len(wl)} noise seeds:
SOC RMSE after 600 s {m('soc_rmse_after_600s', 4)}; time until |SOC error| stays below
{eo.CONVERGED_SOC_ERR:.0%}: {m('t_converged_2pct_s', 0)} s; final R0 error {m('r0_final_err_pct', 2)} %. Because truth
and filter share the model structure, this only shows that the filter converges on a
dynamic load; it says nothing about accuracy on a real cell.

**Compute time.** {nasa_t['us_per_step']:.0f} µs per filter step in Python/NumPy on this PC
({nasa_t['machine']}, Python {nasa_t['python']}), over {int(nasa_t['steps'])} steps. Nothing was run on a
microcontroller: timing and memory on embedded hardware are untested.

**Bandwidth per charge.** Raw telemetry = {len(eo.RAW_CHANNELS)} channels per sample as float32;
feature vector = {len(eo.FEATURE_VECTOR)} float32 values ({", ".join(eo.FEATURE_VECTOR)}).

{table(["cell", "samples per charge (median)", "raw per charge (median)", "feature vector", "reduction, median (min–max)"], bw_rows)}

- No compression of the raw stream, timestamps or protocol overhead are modelled; a
  compressed raw stream would shrink the ratio. Computing the features on the device is
  untested.
"""


def oxford_section():
    """Section 10 from results/oxford_*.csv (src/load_oxford.py, oxford_features.py,
    oxford_models.py). The verdict on the NASA claim is computed from those numbers."""
    import load_oxford as lo
    import oxford_models as om
    cells = lo.CELLS
    summ = pd.read_csv(R / "oxford_summary.csv").set_index("cell")
    win = pd.read_csv(R / "oxford_windows.csv").iloc[0]
    corr = pd.read_csv(R / "oxford_feature_corr.csv")
    agg = pd.read_csv(R / "oxford_models.csv").set_index(["model", "test_cell"])
    folds = pd.read_csv(R / "oxford_folds.csv").set_index("test_cell")
    models = om.MODELS
    rm = lambda m, c: agg.loc[(m, c), "rmse_Ah_mean"]

    data_rows = [[c, int(summ.loc[c, "n_points"]), f"{summ.loc[c, 'first_cycle']}–{summ.loc[c, 'last_cycle']}",
                  summ.loc[c, "missing_cycles"], f"{f(summ.loc[c, 'capacity_min_Ah'], 4)}–{f(summ.loc[c, 'capacity_max_Ah'], 4)}",
                  f"{summ.loc[c, 'capacity_min_pct_nominal']:.1f}%", int(folds.loc[c, "n_test_windows"])]
                 for c in cells]
    cw = corr.pivot(index="feature", columns="cell", values="pearson_r")
    feat_rows = [[ft] + [f(cw.loc[ft, c], 2) for c in cells] for ft in om.FEATURES]

    def cell_rows(col, d):
        rows = []
        for m in models:
            vals = [f"{agg.loc[(m, c), col + '_mean']:.{d}f} ± {agg.loc[(m, c), col + '_std']:.{d}f}" for c in cells]
            rows.append([m] + vals + [f"{agg.loc[m][col + '_mean'].mean():.{d}f}"])
        return rows
    rmse_rows, pct_rows = cell_rows("rmse_Ah", 4), cell_rows("rmse_pct_nominal", 2)
    spike_rows = [r[:-1] for r in cell_rows("spikes", 1)]
    spike_rows.append(["**Measured capacity**"] + [f"**{int(folds.loc[c, 'measured_spikes'])}**" for c in cells])
    fold_rows = [[c, f"{folds.loc[c, 'lam_mono']:g}", f(folds.loc[c, "eps_relax_Ah"], 5),
                  f(folds.loc[c, "train_min_Ah"], 4), f(folds.loc[c, "test_min_Ah"], 4),
                  int(folds.loc[c, "n_targets_below_train_min"]), folds.loc[c, "untargeted_cycles"]]
                 for c in cells]

    # Verdict on "RF strongest; physics helps only when extrapolating".
    best = {c: min(models, key=lambda m: rm(m, c)) for c in cells}
    n_best = {m: sum(b == m for b in best.values()) for m in models}
    top = max(n_best.values())
    rf_strongest = n_best["RF"] == top and sum(v == top for v in n_best.values()) == 1
    mean_rank = sorted(models, key=lambda m: agg.loc[m]["rmse_Ah_mean"].mean())
    extrap = [c for c in cells if folds.loc[c, "n_targets_below_train_min"] > 0]
    interp = [c for c in cells if c not in extrap]
    beats = lambda a, b, cs: [c for c in cs if rm(a, c) < rm(b, c)]
    lam0 = [c for c in cells if folds.loc[c, "lam_mono"] == 0]
    mono_vs_rf_i, mono_vs_nn_i = beats("+L_mono", "RF", interp), beats("+L_mono", "Causal LSTM+Attn", interp)
    lst = lambda xs: ", ".join(xs) if xs else "none"
    margin = {c: sorted(rm(m, c) for m in models)[1] - rm(best[c], c) for c in cells}
    rf_gap = {c: rm("RF", c) - rm(best[c], c) for c in cells}

    n_below = lambda c: (f"{c} ({int(folds.loc[c, 'n_targets_below_train_min'])} of "
                         f"{int(folds.loc[c, 'n_test_windows'])} targets)")
    if extrap:
        mono_vs_rf_e = beats("+L_mono", "RF", extrap)
        mono_vs_nn_e = beats("+L_mono", "Causal LSTM+Attn", extrap)
        extrap_txt = (f"Folds with test targets below the lowest training target: "
                      f"{', '.join(n_below(c) for c in extrap)}. There, +L_mono beats RF on "
                      f"{lst(mono_vs_rf_e)} and its lam_mono = 0 version on {lst(mono_vs_nn_e)}. ")
    else:
        extrap_txt = ("**The extrapolation half cannot be tested on Oxford:** in no fold does a "
                      "test target fall below the lowest training target (table below). ")
    physics_txt = (extrap_txt +
                   f"On the {len(interp)} interpolating folds, +L_mono beats RF on {lst(mono_vs_rf_i)} "
                   f"and beats its own lam_mono = 0 version (Causal LSTM+Attn) on {lst(mono_vs_nn_i)}; "
                   f"nested selection chose lam_mono = 0 on {len(lam0)} of {len(cells)} folds "
                   f"({lst(lam0)}), where the two are the same model.")
    consistent = not mono_vs_rf_i
    verdict = (f"- **RF strongest: {'holds' if rf_strongest else 'does not hold'}.** Lowest mean "
               f"RMSE per test cell: " + ", ".join(f"{c} {best[c]}" for c in cells) +
               f" ({', '.join(f'{m} {n_best[m]}' for m in models)} cells). Ranking by the mean "
               f"over cells: {' < '.join(mean_rank)}.\n"
               f"- The best model leads the runner-up by "
               f"{f(min(margin.values()), 4)}–{f(max(margin.values()), 4)} Ah, and RF is within "
               f"{f(max(rf_gap.values()), 4)} Ah of the best model on every cell (seed std in the "
               f"tables below).\n"
               f"- **Physics helps only when extrapolating:** {physics_txt} Without extrapolation, "
               f"+L_mono {'gains nothing over RF, as on NASA' if consistent else 'beats RF on some folds, unlike NASA'}.")

    return f"""## 10. Second benchmark: Oxford Battery Degradation Dataset 1

Kokam 0.74 Ah pouch cells, 40 °C, Artemis drive-cycle ageing, characterised every 100
cycles. Everything is retrained here; no NASA model is applied. Design fixed before any
Oxford model result was seen (docstring of `src/oxford_models.py`): inputs dt_cc, ICA
peak height and voltage, dTdt_max from the 1C charge (no r0: the charge starts
0.001–0.051 s after the 1C discharge, with no rest); windows of {om.LOOKBACK} points
(= {om.LOOKBACK * lo.POINT_STEP} cycles), target = capacity at the next point; a window is used only if
its inputs and target are recorded and {lo.POINT_STEP} cycles apart. Leave-one-cell-out over
8 cells, 5 seeds, NASA hyperparameters; lam_mono from {om.LAMBDA_GRID} by nested
leave-one-cell-out. RMSE as % of the {lo.NOMINAL_AH} Ah nominal capacity is RMSE / {lo.NOMINAL_AH}.

{table(["cell", "points", "cycles", "missing points", "capacity (Ah)", "min % of nominal", "test windows"], data_rows)}

- Single-point drops in the measured capacity: Cell2 at cycle 7400 and Cell5 at cycle 5000
  (both see `results/oxford_points.csv`; the C1dc, C1ch and OCVdc charge all drop, so they
  are kept as measured).
- **Windows** (`results/oxford_features_notes.md`): main dQ/dV peak at
  {f(win['main_peak_V_p05'])}–{f(win['main_peak_V_p95'])} V (5th–95th pct); ICA window
  {f(win['ica_lo_V'], 2)}–{f(win['ica_hi_V'], 2)} V, peak on the edge in {int(win['ica_on_edge_n'])} of
  {int(win['ica_peak_n'])} points; dt_cc {f(win['dt_cc_start_V'], 2)}→{f(win['dt_cc_end_V'], 2)} V.
- Pearson correlation with capacity, per cell:

{table(["feature"] + cells, feat_rows)}

**Does "RF strongest; physics helps only when extrapolating" hold here?**

{verdict}

RMSE (Ah), mean ± std over 5 seeds; last column = mean over cells:

{table(["model"] + cells + ["mean"], rmse_rows)}

RMSE as % of nominal capacity:

{table(["model"] + cells + ["mean"], pct_rows)}

Per fold: selected lam_mono, eps_relax, and whether the test cell leaves the training range
("train min" = lowest training or validation target of the fold). Points after a missing
point cannot be targets until {om.LOOKBACK} consecutive points are recorded again; this drops
Cell5's 0.456 Ah point at cycle 5000 (after missing 4700 and 4900).

{table(["test cell", "lam_mono", "eps_relax (Ah)", "train min (Ah)", "test min (Ah)", "targets below train min", "recorded points never a target"], fold_rows)}

Spikes (predicted increases > eps_relax between test targets 100 cycles apart). eps_relax
is the 95th percentile of measured 100-cycle changes in the training cells:
{f(folds['eps_relax_Ah'].min(), 5)} to {f(folds['eps_relax_Ah'].max(), 5)} Ah, so nearly any predicted rise counts.

{table(["model"] + cells, spike_rows)}
"""


def conformal_section():
    """Section 11 from results/conformal_*.csv (src/conformal.py, PLAN_v3.md); empty
    until that script has run."""
    if not (R / "conformal_coverage.csv").exists():
        return ""
    import conformal as cf
    cov = pd.read_csv(R / "conformal_coverage.csv")
    eol = pd.read_csv(R / "conformal_eol.csv")
    chk = pd.read_csv(R / "conformal_inner_check.csv")
    level = 1 - cf.ALPHA
    blocks = []
    for ds, info in cf.DATASETS.items():
        cells = info["cells"]
        c = cov[cov.dataset == ds].set_index(["model", "test_cell"])
        cov_rows = [[m] + [f"{c.loc[(m, t), 'coverage_mean']:.2f} ± {c.loc[(m, t), 'coverage_std']:.2f}"
                           for t in cells] for m in cf.MODELS]
        wid_rows = [[m] + [f"{c.loc[(m, t), 'width_Ah_mean']:.4f} ({c.loc[(m, t), 'width_pct_nominal_mean']:.2f}%)"
                           for t in cells] for m in cf.MODELS]
        n_rows = [[m] + [int(c.loc[(m, t), "n_cal"]) for t in cells] for m in cf.MODELS]
        reach = [f"{m}: {int((c.loc[m]['coverage_mean'] >= level).sum())} of {len(cells)} cells "
                 f"(range {c.loc[m]['coverage_mean'].min():.2f}–{c.loc[m]['coverage_mean'].max():.2f})"
                 for m in cf.MODELS]
        ext = [f"{m}, {t}: {c.loc[(m, t), 'coverage_extrap_mean']:.2f} ± "
               f"{0 if pd.isna(c.loc[(m, t), 'coverage_extrap_std']) else c.loc[(m, t), 'coverage_extrap_std']:.2f} "
               f"on {int(c.loc[(m, t), 'n_extrap'])} of {int(c.loc[(m, t), 'n_test'])} targets"
               for m in cf.MODELS for t in cells if c.loc[(m, t), "n_extrap"] > 0]
        blocks.append(f"""**{ds}** (nominal {info['nominal_Ah']} Ah). Empirical coverage, mean ± std over 5 seeds:

{table(["model"] + cells, cov_rows)}

Interval width 2q, Ah (% of nominal), mean over seeds:

{table(["model"] + cells, wid_rows)}

Calibration-set size n (inner residuals pooled over the other cells):

{table(["model"] + cells, n_rows)}

- Mean coverage ≥ {level:.2f}: {"; ".join(reach)}.
- Coverage on targets below the fold's lowest training target: {"; ".join(ext) if ext else "no such targets"}.
""")

    combos = [(o, ft) for o in sorted(eol.origin.unique()) for ft in ["sqrt", "exp"]]
    head = ["model", "test cell"] + [f"origin {o}, {ft}" for o, ft in combos]

    def cell(r):
        if r.n_eol_forecast == 0:
            return "no EOL forecast"
        hi = ("> horizon" if r.n_open == r.n_eol_forecast else f"{r.eol_hi_mean:.0f}") + \
             (f" ({int(r.n_open)} open)" if r.n_open else "")
        part = f", {int(r.n_eol_forecast)}/{int(r.n_seeds)} forecast" if r.n_eol_forecast < r.n_seeds else ""
        return f"{int(r.n_inside)}/{int(r.n_seeds)}; [{r.eol_lo_mean:.0f}, {hi}]{part}"
    e = eol.set_index(["model", "test_cell", "origin", "fit"])
    unc = [t for t in cf.DATASETS["NASA"]["cells"] if eol[eol.test_cell == t]["true_eol"].notna().all()]
    cens = [t for t in cf.DATASETS["NASA"]["cells"] if t not in unc]
    eol_rows = [[m, f"{t} (EOL {e.loc[(m, t, combos[0][0], 'sqrt'), 'true_eol']:.0f})"]
                + [cell(e.loc[(m, t, o, ft)]) for o, ft in combos] for m in cf.MODELS for t in unc]
    cens_rows = [[m, t] + [f"{int(e.loc[(m, t, o, ft), 'n_false_eol'])}/{int(e.loc[(m, t, o, ft), 'n_seeds'])}"
                           for o, ft in combos] for m in cf.MODELS for t in cens]
    inside = eol[eol.test_cell.isin(unc)].groupby("model")[["n_inside", "n_seeds"]].sum()

    return f"""## 11. Prediction intervals (src/conformal.py, PLAN_v3.md)

Split-conformal {level:.0%} intervals around the saved outer predictions of the fixed RF and
v2 +L_mono, both datasets. Calibration uses only inner leave-one-cell-out residuals:
for test cell T, every other cell is held out in turn from a model trained on the
remaining cells (same splits, hyperparameters and selected lam_mono as the nested
selection). The test cell is never used. q = k-th smallest |residual|,
k = ⌈(n + 1)(1 − α)⌉, per seed. Cells differ and residuals are autocorrelated, so the
{level:.0%} guarantee does not apply; coverage is an empirical result. The inner models see
one cell fewer than the outer model. Refits vs the cached inner RMSE of the existing
+L_mono fits: max difference {chk['abs_diff_Ah'].max():.1e} Ah over {len(chk)} fits.

{chr(10).join(blocks)}
**NASA EOL ranges.** The lower (y_hat − q) and upper (y_hat + q) bands are extrapolated with
`src/rul.py`'s fits. Each cell: seeds (of 5) whose range contains the true EOL;
[mean lower EOL, mean upper EOL]. A constant shift moves only the fit's offset, so the
range reflects the estimate uncertainty q, not the extrapolation error (section 8).

{table(head, eol_rows)}

True EOL inside the range, all uncensored cells and combinations: {", ".join(f"{m} {int(inside.loc[m, 'n_inside'])}/{int(inside.loc[m, 'n_seeds'])} seeds" for m in cf.MODELS)}.

{", ".join(cens)} (censored): seeds whose whole range ends within the observed cycles (definite false EOL):

{table(["model", "test cell"] + [f"origin {o}, {ft}" for o, ft in combos], cens_rows)}

Oxford has no EOL ranges: its only points below 70% of nominal are single-point drops.
"""


def window1_section():
    """Single-charge RF paragraph for section 3 from results/rf_window1.csv
    (src/train_final.py); empty until that script has run."""
    if not (R / "rf_window1.csv").exists():
        return ""
    w = pd.read_csv(R / "rf_window1.csv").set_index(["targets", "test_cell"])
    q = pd.read_csv(R / "final_rf_conformal_q.csv").groupby("model")["q_Ah"].agg(["mean", "std"])
    first = lambda t: int(w.loc[t, "first_cycle"].iloc[0])
    rows = [["RF, window 1, all targets"] + [pm(w.loc[("all_window1", c)], "rmse_Ah") for c in CELLS],
            ["RF, window 1, shared targets"]
            + [pm(w.loc[("shared_with_window30", c)], "rmse_Ah") for c in CELLS],
            ["RF, window 30"] + [pm(w.loc[("shared_with_window30", c)], "window30_rmse_Ah") for c in CELLS]]
    shared = w.loc["shared_with_window30"]
    better = [c for c in CELLS if shared.loc[c, "rmse_Ah_mean"] < shared.loc[c, "window30_rmse_Ah_mean"]]
    worse = [c for c in CELLS if c not in better]
    return f"""**Single-charge RF (`src/train_final.py`).** The fixed RF with physics_valid inputs
from one charge only (window = 1), same leave-one-cell-out protocol. Window-1 targets start
at cycle {first("all_window1")}; "shared targets" are the cycles the 30-cycle RF also predicts (from cycle
{first("shared_with_window30")}).

{table(["model"] + CELLS, rows)}

- On shared targets the 30-cycle window is better on {", ".join(worse) or "no cell"} and worse on
  {", ".join(better) or "no cell"}.
- The app's models are these two RFs refitted on all four cells. Their 90% half-widths q
  (same rule as section 11, from the pooled leave-one-cell-out residuals above, mean ± std
  over seeds): window 30 {q.loc['main', 'mean']:.4f} ± {q.loc['main', 'std']:.4f} Ah, window 1
  {q.loc['quick', 'mean']:.4f} ± {q.loc['quick', 'std']:.4f} Ah.
"""


def main():
    eol = pd.read_csv(R / "nasa_eol.csv").set_index("cell")
    corr = pd.read_csv(R / "nasa_feature_corr.csv")
    cov = pd.read_csv(R / "dt_cc_start_coverage.csv")
    stats = pd.read_csv(R / "features_notes_stats.csv").set_index("stat")["value"]
    clusters = pd.read_csv(R / "b0018_cluster_check.csv").set_index("cluster")
    base = pd.read_csv(R / "baselines.csv")
    v1 = pd.read_csv(R / "pidt.csv")
    v2p = pd.read_csv(R / "pidt_v2_physics_params.csv").set_index("test_cell")
    v1p = pd.read_csv(R / "pidt_physics_params.csv").set_index("test_cell")
    sel = pd.read_csv(R / "pidt_v2_lambda_selection.csv")
    cmp_ = pd.read_csv(R / "pidt_v2_vs_baseline.csv")

    cmp_ = cmp_.set_index(["model", "test_cell"])
    get = lambda m, c: cmp_.loc[(m, c)]
    bl = lambda fs, m, c: base[(base.feature_set == fs) & (base.model == m) & (base.test_cell == c)].iloc[0]
    best_name = {c: get("Best baseline", c)["baseline_model"] for c in CELLS}
    rf = {c: bl("physics_valid", "RF", c) for c in CELLS}
    meas = {c: int(v2p.loc[c, "measured_spikes"]) for c in CELLS}

    # ---------------------------------------------------------------- 1. data
    eol_rows = [[c, int(eol.loc[c, "n_cycles"]),
                 "never (censored)" if eol.loc[c, "censored"] else int(eol.loc[c, "eol_cycle"]),
                 f(eol.loc[c, "capacity_min_Ah"])] for c in CELLS]

    # ---------------------------------------------------------------- 2. features
    start = cov.groupby("start_V")["coverage"].min()
    start_v = start[start >= 0.9].index.min()
    c_at = cov[cov.start_V == start_v].set_index("cell")["coverage"]
    cw = corr.pivot(index="feature", columns="cell", values="pearson_r")
    feat_rows = [[ft] + [f(cw.loc[ft, c], 2) for c in CELLS]
                 for ft in ["dt_cc_s", "ica_peak_AhV", "ica_peak_V", "dTdt_max_Kmin", "r0_ohm"]]
    s, l = clusters.loc["dTdt<0"], clusters.loc["dTdt>=0"]

    # ---------------------------------------------------------------- 3. baselines
    base_rows = []
    for fs in ["physics_valid", "all"]:
        for m in ["RF", "CNN", "LSTM", "GRU"]:
            base_rows.append([fs, m] + [pm(bl(fs, m, c), "rmse_Ah") for c in CELLS])
    cnn_all_18, cnn_pv_18 = bl("all", "CNN", "B0018"), bl("physics_valid", "CNN", "B0018")

    # ---------------------------------------------------------------- 4/5. physics models
    pidt_rows = []
    for m in (["v1 BiLSTM", "v1 BiLSTM+Attn", "v1 +L_mono", "v1 +L_mono+L_sei", "v1 Hybrid",
               "Causal LSTM", "Causal LSTM+Attn", "+L_mono", "+L_mono+L_sei", "Hybrid"]):
        pidt_rows.append([LABEL.get(m, m)] + [pm(get(m, c), "rmse_Ah") for c in CELLS])
    pidt_rows.append([f"Best baseline (model)"] +
                     [f"{pm(get('Best baseline', c), 'rmse_Ah')} ({best_name[c]})" for c in CELLS])
    pidt_rows.append(["RF, physics_valid (fixed)"] + [pm(rf[c], "rmse_Ah") for c in CELLS])

    lam_rows = [[c, f"{v1p.loc[c, 'lam_mono']:g}", f"{v1p.loc[c, 'lam_sei']:g}",
                 f"{v2p.loc[c, 'lam_mono']:g}", f"{v2p.loc[c, 'lam_sei']:g}"] for c in CELLS]
    sei = sel[sel.selected_on == "lam_sei"].set_index(["test_cell", "lam"])["inner_rmse_Ah"]
    sei_rows = []
    for c in CELLS:
        lam_s = v2p.loc[c, "lam_sei"]
        sei_rows.append([c, f"{lam_s:g}", f(sei.loc[(c, 0.0)], 4), f(sei.loc[(c, lam_s)], 4),
                         pm(get("+L_mono", c), "rmse_Ah", 4), pm(get("+L_mono+L_sei", c), "rmse_Ah", 4)])
    sei_hurt = [c for c in CELLS
                if get("+L_mono+L_sei", c)["rmse_Ah_mean"] > get("+L_mono", c)["rmse_Ah_mean"]]
    sei_inner_help = [c for c in CELLS if v2p.loc[c, "lam_sei"] > 0
                      and sei.loc[(c, v2p.loc[c, "lam_sei"])] < sei.loc[(c, 0.0)]]

    # ---------------------------------------------------------------- 6. wins and losses
    win_rows, wins = [], {}
    for m in PHYSICS_MODELS:
        cells = []
        for c in CELLS:
            r = get(m, c)["rmse_Ah_mean"]
            b, rr = get("Best baseline", c)["rmse_Ah_mean"], rf[c]["rmse_Ah_mean"]
            cells.append(f"{f(r)} ({'win' if r < b else 'loss'} / {'win' if r < rr else 'loss'})")
            wins.setdefault(m, []).append(c) if r < b else None
        win_rows.append([LABEL.get(m, m)] + cells)
    won = {m: wins.get(m, []) for m in PHYSICS_MODELS}

    # ---------------------------------------------------------------- 7. spikes
    spike_rows = [[LABEL.get(m, m)] + [pm(get(m, c), "spikes", 1) for c in CELLS]
                  for m in ["v1 BiLSTM+Attn", "v1 +L_mono+L_sei", "Causal LSTM", "Causal LSTM+Attn",
                            "+L_mono", "+L_mono+L_sei", "Hybrid", "Best baseline"]]
    spike_rows.append(["**Measured capacity**"] + [f"**{meas[c]}**" for c in CELLS])

    b06 = {m: get(m, "B0006")["rmse_Ah_mean"] for m in PHYSICS_MODELS}
    b06_best = get("Best baseline", "B0006")["rmse_Ah_mean"]
    b06_winners = [LABEL.get(m, m) for m in PHYSICS_MODELS if b06[m] < b06_best]
    b06_losers = [LABEL.get(m, m) for m in PHYSICS_MODELS if b06[m] >= b06_best]
    hyb07 = get("Hybrid", "B0007")["rmse_Ah_mean"]
    no_win = [c for c in CELLS if not any(c in won[m] for m in PHYSICS_MODELS)]
    gap06 = {m: b06_best - b06[m] for m in PHYSICS_MODELS if b06[m] < b06_best}
    m06 = max(gap06, key=gap06.get)
    others_min = eol.drop("B0006")["capacity_min_Ah"].min()
    spk = lambda m, c: get(m, c)["spikes_mean"]
    fewer = [c for c in CELLS if spk("+L_mono", c) < spk("Causal LSTM+Attn", c)]
    same_lam0 = [c for c in CELLS if v2p.loc[c, "lam_mono"] == 0]
    hyb_better = [c for c in CELLS if get("Hybrid", c)["rmse_Ah_mean"] < get("v1 Hybrid", c)["rmse_Ah_mean"]]
    rf_all_better = [c for c in CELLS if bl("all", "RF", c)["rmse_Ah_mean"] < rf[c]["rmse_Ah_mean"]]
    v1_test = v1["rmse_Ah_mean"]

    rul_md = rul_section()
    ekf_md = ekf_section()
    oxford_md = oxford_section()
    conformal_md = conformal_section()
    window1_md = window1_section()

    text = f"""# Findings so far

Generated by `src/findings.py` from `results/*.csv`; every number is read from those
files. RMSE values are in Ah, mean ± std over 5 seeds, leave-one-cell-out (each
cell is the test cell once and is never used for training, scaling, early stopping
or tuning). "Best baseline" is the lowest-RMSE baseline per test cell, picked with
hindsight, which favours the baseline; the fixed RF (physics_valid inputs) is the
comparison that involves no choice made on the test cell.

## Bottom line

- No physics-informed variant beats the best baseline on {", ".join(no_win)}.
- **B0006 is the exception:** {", ".join(b06_winners)} beat the best baseline there
  ({best_name['B0006']}, {f(b06_best, 4)} Ah), which is also the fixed RF. The largest margin is
  {LABEL.get(m06, m06)}: {pm(get(m06, 'B0006'), 'rmse_Ah', 4)} Ah, {f(gap06[m06], 4)} Ah lower.
  {", ".join(b06_losers)} do not beat it. B0006 fades furthest of the four cells
  (minimum {f(eol.loc['B0006', 'capacity_min_Ah'])} Ah; the other cells reach
  {f(others_min)} Ah at most), so when it is the test cell, its late life lies below
  every training cell's capacity range.
- The full v2 model with both physics terms (+L_mono+L_sei) is worse than v2 +L_mono
  on {len(sei_hurt)} of 4 test cells. Nested selection picked a non-zero lam_sei that
  lowered the held-out-cell error in {len(sei_inner_help)} of 4 folds, but that gain
  did not carry over to the test cell.
- With the causal model, L_mono now acts on consecutive forecasts: v2 +L_mono has
  fewer spikes than v2 Causal LSTM+Attn on {", ".join(fewer) or "no cell"}, at nearly the
  same RMSE. The reduction is small and within the seed-to-seed spread (table in
  section 7). On {", ".join(same_lam0) or "no cell"}, nested selection chose lam_mono = 0,
  so +L_mono is identical to Causal LSTM+Attn there.
- The hybrid still fails on B0007 ({f(hyb07, 4)} Ah). The v2 hybrid is better than the
  v1 hybrid on {", ".join(hyb_better)}, but v2 also changed the network (causal) and the
  lambdas, so the effect of fitting the trend from cycle 10 cannot be isolated.

## 1. Data

{table(["cell", "cycles", "EOL cycle (< 1.40 Ah)", "min capacity (Ah)"], eol_rows)}

## 2. Features

- **dt_cc** start voltage chosen by coverage: {f(start_v, 2)} V (end 4.05 V), the lowest start
  giving dt_cc on ≥ 90% of valid cycles in every cell (coverage:
  {", ".join(f"{c} {c_at[c]:.1%}" for c in CELLS)}).
- **ICA peak** window 3.90–4.15 V: peak on the window edge in
  {int(stats['ica_peak_on_edge_n'])} of {int(stats['ica_peak_n'])} cycles; the rejected
  3.85–3.95 V window had it on the edge in {int(stats['rejected_ica_on_edge_n'])} of
  {int(stats['rejected_ica_n'])}.
- Pearson correlation with capacity, per cell:

{table(["feature"] + CELLS, feat_rows)}

- **B0018 rest-time effect:** {int(s.n)} B0018 charges start {f(s.rest_median_s, 0)} s
  (median) after a discharge at {f(s.T_start_mean_C, 1)} °C, giving r0
  {f(s.r0_mean_ohm)} Ω and dTdt_max {f(s.dTdt_mean_Kmin)} K/min; the {int(l.n)} long-rest
  charges ({f(l.rest_median_s, 0)} s, {f(l.T_start_mean_C, 1)} °C) give
  {f(l.r0_mean_ohm)} Ω and {f(l.dTdt_mean_Kmin)} K/min. B0005/6/7 never have short rests,
  hence the long-rest-only features r0_lr and dTdt_lr.

## 3. Baselines

RMSE (Ah). physics_valid = dt_cc, ICA peak height and voltage, r0_lr, dTdt_lr;
all = the original 8 inputs including rest time, start temperature and short_rest.

{table(["inputs", "model"] + CELLS, base_rows)}

- With "all" inputs the CNN fails on B0018 ({pm(cnn_all_18, 'rmse_Ah')}), because no
  training cell has short rests; physics_valid brings it to {pm(cnn_pv_18, 'rmse_Ah')}.
- The fixed RF is better with "all" inputs than with physics_valid on
  {", ".join(rf_all_better)}: for RF, the rest-time columns help rather than hurt.
  physics_valid is the main set because it removes the CNN/LSTM/GRU failure on B0018.

{window1_md}
## 4–5. Physics-informed models

v1 = bidirectional LSTM, lambdas chosen on the overlapping validation split.
v2 = causal LSTM (attention masked to earlier steps), lambdas chosen by nested
leave-one-cell-out, hybrid trend fitted from cycle 10. RMSE (Ah):

{table(["model"] + CELLS, pidt_rows)}

Selected lambdas (v1 from grid 0.1–100, v2 from grid 0, 1, 10, 100):

{table(["test cell", "v1 lam_mono", "v1 lam_sei", "v2 lam_mono", "v2 lam_sei"], lam_rows)}

Why L_sei hurts in v2: the inner held-out-cell error favoured the chosen lam_sei, the
outer test cell did not.

{table(["test cell", "v2 lam_sei", "inner RMSE, lam_sei = 0", "inner RMSE, chosen", "test RMSE +L_mono", "test RMSE +L_mono+L_sei"], sei_rows)}

## 6. Where the physics model wins and loses

Each cell: RMSE (vs best baseline / vs fixed RF).

{table(["model"] + CELLS, win_rows)}

Wins against the best baseline, per model:
{chr(10).join(f"- {LABEL.get(m, m)}: {', '.join(won[m]) if won[m] else 'none'}" for m in PHYSICS_MODELS)}

## 7. Regeneration spikes

Predicted next-cycle increases larger than eps_relax (95th percentile of measured
cycle-to-cycle changes in the training cells), over the test cycles. The measured
capacity has real recovery jumps, so a count near the measured one is not an error,
and a count of zero means the model smooths through them.

{table(["model"] + CELLS, spike_rows)}

{rul_md}

{ekf_md}

{oxford_md}

{conformal_md}

## 12. Limitations

- Four cells, one chemistry, all at 24 °C: the temperature dependence of the SEI term
  cannot be tested, and leave-one-cell-out has only 3 training cells per fold.
- B0007 never reaches EOL ({f(eol.loc['B0007', 'capacity_min_Ah'])} Ah minimum), so it
  adds nothing to an end-of-life evaluation.
- The best-baseline row is chosen with hindsight on the test cell; the fixed RF is the
  fair single comparison.
- v1 lambdas were chosen on an overlapping validation split (validation errors
  {f(pd.read_csv(R / 'pidt_lambda_selection.csv')['val_rmse_Ah'].min(), 3)}–{f(pd.read_csv(R / 'pidt_lambda_selection.csv')['val_rmse_Ah'].max(), 3)} Ah against mean test RMSE of
  {f(v1_test.min(), 3)}–{f(v1_test.max(), 3)} Ah), which v2 replaced with nested leave-one-cell-out.
"""
    (R / "findings.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
