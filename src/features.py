"""Health features from the NASA charge curves (run src/load_nasa.py first).

Per valid charge cycle:
  dt_cc_s        time for V to rise from the dt_cc start voltage to DT_CC_END_V in
                 the CC phase (NaN if CC starts above the start voltage). The start
                 voltage is chosen by coverage, see choose_dt_cc_start().
  ica_peak_AhV,  height and voltage of the dQ/dV max in ICA_WINDOW_V, from the
  ica_peak_V     CC phase after Gaussian smoothing (NaN if CC starts above the window)
  dTdt_max_Kmin  max temperature rise rate in the first DTDT_WINDOW_S of CC
  r0_ohm         (V_cc0 - V_rest) / (I_cc0 - I_rest) across the step from rest to
                 CC current at charge start. The two samples are seconds apart
                 (see features_notes.md), so this includes fast polarisation, not
                 only the pure ohmic drop.
Extra model inputs (charge-start context; r0 and dTdt_max depend on them, see the
B0018 check):
  charge_rest_s, charge_T_start_C, short_rest, impedance_before_charge

Outputs: results/nasa_features.csv, results/nasa_feature_corr.csv,
         results/dt_cc_start_coverage.csv, results/feature_window_sensitivity.csv,
         results/b0018_cluster_check.csv, results/features_notes_stats.csv,
         results/nasa_features.png, results/features_notes.md
Usage:   python src/features.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

CELLS = ["B0005", "B0006", "B0007", "B0018"]

# Window constants. Set from charge-curve shape or feature coverage only, with no
# capacity labels, before any model training. Do not retune them against model or
# correlation results. Rationale for each: results/features_notes.md.
DT_CC_END_V = 4.05                              # V; dt_cc end voltage
DT_CC_START_GRID_V = np.round(np.arange(3.70, 4.0001, 0.01), 2)  # candidate starts
DT_CC_MIN_COVERAGE = 0.90     # every cell needs dt_cc on >= this share of valid cycles
ICA_WINDOW_V = (3.90, 4.15)   # V; dQ/dV peak search window
ICA_WINDOW_REJECTED_V = (3.85, 3.95)  # V; first window tried, reported in the notes only
SENSITIVITY_SHIFTS_V = (-0.05, 0.0, 0.05)  # whole-window shifts for the sensitivity check
DTDT_WINDOW_S = 1000.0        # s; "first part" of CC charging for dT/dt
SHORT_REST_S = 600.0          # s; rest below this = charge started on a warm cell

I_CC_MIN = 1.4            # A; CC phase = contiguous run with I above this (setpoint 1.5 A)
I_REST_MAX = 0.05         # A; |I| below this counts as rest
V_SANE = (2.0, 4.4)       # V; rest voltages outside this are logging glitches
ICA_DV = 0.002            # V; uniform voltage grid for dQ/dV
ICA_SIGMA_V = 0.010       # V; Gaussian smoothing width of dQ/dV
DTDT_DT = 5.0             # s; uniform time grid for dT/dt
DTDT_SIGMA_S = 30.0       # s; Gaussian smoothing width of T(t)
DTDT_MIN_S = 300.0        # s; shorter CC phases give no dT/dt

FEATURES = ["dt_cc_s", "ica_peak_AhV", "ica_peak_V", "dTdt_max_Kmin", "r0_ohm"]
WINDOWED = ["dt_cc_s", "ica_peak_AhV", "ica_peak_V"]
CONTEXT = ["charge_rest_s", "charge_T_start_C", "short_rest", "impedance_before_charge"]


def _cc_phase(t, v, i):
    """Index slice of the first contiguous run with I > I_CC_MIN, or None."""
    on = np.flatnonzero(i > I_CC_MIN)
    if on.size == 0:
        return None
    start = on[0]
    drop = np.flatnonzero(i[start:] <= I_CC_MIN)
    stop = start + (drop[0] if drop.size else i.size - start)
    return slice(start, stop) if stop - start >= 3 else None


def _crossing_time(t, v, level):
    """First time v reaches level, linearly interpolated; NaN if never."""
    k = np.flatnonzero(v >= level)
    if k.size == 0 or k[0] == 0:
        return np.nan
    k = k[0]
    return t[k - 1] + (level - v[k - 1]) * (t[k] - t[k - 1]) / (v[k] - v[k - 1])


def dt_cc(t, v, window):
    if v[0] > window[0]:
        return np.nan
    return _crossing_time(t, v, window[1]) - _crossing_time(t, v, window[0])


def ica_peak(t, v, i, window=ICA_WINDOW_V):
    """(height Ah/V, voltage V) of the smoothed dQ/dV max inside window."""
    lo, hi = window
    vm = np.maximum.accumulate(v)                 # Q(V) needs monotonic V
    if vm[0] > lo or vm[-1] < hi:
        return np.nan, np.nan
    q = np.concatenate([[0.0], np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(t))]) / 3600.0
    keep = np.concatenate([[True], np.diff(vm) > 0])
    pad = 3 * ICA_SIGMA_V        # smooth over a margin around the window where data exist
    grid = np.arange(max(lo - pad, vm[0]), min(hi + pad, vm[-1]) + ICA_DV / 2, ICA_DV)
    qg = np.interp(grid, vm[keep], q[keep])
    dqdv = gaussian_filter1d(np.gradient(qg, ICA_DV), ICA_SIGMA_V / ICA_DV, mode="nearest")
    win = (grid >= lo) & (grid <= hi)
    k = np.argmax(dqdv[win])
    return dqdv[win][k], grid[win][k]


def dTdt_max(t, temp):
    t0 = t - t[0]
    if t0[-1] < DTDT_MIN_S:
        return np.nan
    grid = np.arange(0.0, min(t0[-1], DTDT_WINDOW_S) + DTDT_DT / 2, DTDT_DT)
    tg = gaussian_filter1d(np.interp(grid, t0, temp), DTDT_SIGMA_S / DTDT_DT, mode="nearest")
    rate = np.gradient(tg, DTDT_DT) * 60.0
    edge = int(np.ceil(DTDT_SIGMA_S / DTDT_DT))   # drop smoothing edge effects
    return rate[edge:-edge].max() if rate.size > 2 * edge else np.nan


def r0(v, i, cc_start):
    rest = np.flatnonzero(np.abs(i[:cc_start]) < I_REST_MAX)
    if rest.size == 0:
        return np.nan
    k = rest[-1]
    if not (V_SANE[0] < v[k] < V_SANE[1] and V_SANE[0] < v[cc_start] < V_SANE[1]):
        return np.nan
    return (v[cc_start] - v[k]) / (i[cc_start] - i[k])


def split_curves(curves):
    """{(cell, cycle): (t, v, i, temp, cc_slice)} for every stored charge curve."""
    out = {}
    for key, g in curves.groupby(["cell", "cycle"], sort=False):
        t, v, i, temp = (g[c].to_numpy(float) for c in ("t_s", "V", "I", "T_C"))
        out[key] = (t, v, i, temp, _cc_phase(t, v, i))
    return out


def choose_dt_cc_start(cycles, curves_by_cycle):
    """Lowest candidate start voltage at which every cell has dt_cc on at least
    DT_CC_MIN_COVERAGE of its valid charge cycles. Uses no capacity labels."""
    valid = cycles.loc[cycles["charge_valid"], ["cell", "cycle"]]
    rows = []
    for start in DT_CC_START_GRID_V:
        for cell, g in valid.groupby("cell", sort=False):
            ok = 0
            for cy in g["cycle"]:
                c = curves_by_cycle.get((cell, cy))
                if c is not None and c[4] is not None:
                    t, v, s = c[0], c[1], c[4]
                    ok += np.isfinite(dt_cc(t[s], v[s], (start, DT_CC_END_V)))
            rows.append({"start_V": start, "cell": cell, "n_valid": len(g),
                         "n_dt_cc": ok, "coverage": ok / len(g)})
    cov = pd.DataFrame(rows)
    meets = cov.groupby("start_V")["coverage"].min() >= DT_CC_MIN_COVERAGE
    if not meets.any():
        raise RuntimeError("no candidate dt_cc start voltage reaches the coverage target")
    return float(meets[meets].index.min()), cov


def cycle_features(c, dt_window, ica_window=ICA_WINDOW_V):
    t, v, i, temp, cc = c
    out = dict.fromkeys(FEATURES, np.nan)
    out["charge_T_start_C"] = temp[0]
    if cc is None:
        return out
    tc, vc, ic = t[cc], v[cc], i[cc]
    out["dt_cc_s"] = dt_cc(tc, vc, dt_window)
    out["ica_peak_AhV"], out["ica_peak_V"] = ica_peak(tc, vc, ic, ica_window)
    out["dTdt_max_Kmin"] = dTdt_max(tc, temp[cc])
    out["r0_ohm"] = r0(v, i, cc.start)
    return out


def build_features(cycles, curves_by_cycle, dt_window, ica_window=ICA_WINDOW_V):
    valid = cycles.loc[cycles["charge_valid"],
                       ["cell", "cycle", "capacity_Ah", "charge_rest_s", "impedance_before_charge"]]
    empty = dict.fromkeys(FEATURES + ["charge_T_start_C"], np.nan)
    rows = []
    for r in valid.to_dict("records"):
        c = curves_by_cycle.get((r["cell"], r["cycle"]))
        rows.append({**r, **(cycle_features(c, dt_window, ica_window) if c else empty)})
    feats = pd.DataFrame(rows)
    # Unknown rest (first cycle of a cell) counts as not short.
    feats["short_rest"] = feats["charge_rest_s"] < SHORT_REST_S
    return feats[["cell", "cycle", "capacity_Ah"] + FEATURES + CONTEXT]


def correlations(feats, features=FEATURES):
    rows = []
    for cell, g in feats.groupby("cell", sort=False):
        for f in features:
            d = g[[f, "capacity_Ah"]].dropna()
            ok = len(d) >= 3 and d[f].nunique() > 1
            rows.append({
                "cell": cell, "feature": f, "n": len(d), "n_nan": len(g) - len(d),
                "pearson_r": pearsonr(d[f], d["capacity_Ah"])[0] if ok else np.nan,
                "spearman_rho": spearmanr(d[f], d["capacity_Ah"])[0] if ok else np.nan,
            })
    return pd.DataFrame(rows)


def window_sensitivity(cycles, curves_by_cycle, dt_window):
    """Correlations of the windowed features with each window shifted as a whole."""
    out = []
    for s in SENSITIVITY_SHIFTS_V:
        dt_w = (dt_window[0] + s, dt_window[1] + s)
        ica_w = (ICA_WINDOW_V[0] + s, ICA_WINDOW_V[1] + s)
        corr = correlations(build_features(cycles, curves_by_cycle, dt_w, ica_w), WINDOWED)
        corr.insert(0, "shift_V", s)
        corr.insert(1, "window_lo_V", np.where(corr["feature"] == "dt_cc_s", dt_w[0], ica_w[0]))
        corr.insert(2, "window_hi_V", np.where(corr["feature"] == "dt_cc_s", dt_w[1], ica_w[1]))
        out.append(corr)
    return pd.concat(out, ignore_index=True)


def b0018_cluster_check(feats):
    """Split B0018 at dTdt_max = 0 (the two clusters) and compare charge-start context."""
    g = feats[feats["cell"] == "B0018"].dropna(subset=["dTdt_max_Kmin"]).copy()
    g["cluster"] = np.where(g["dTdt_max_Kmin"] < 0, "dTdt<0", "dTdt>=0")
    return (g.groupby("cluster")
             .agg(n=("cycle", "size"),
                  rest_median_s=("charge_rest_s", "median"),
                  rest_min_s=("charge_rest_s", "min"),
                  rest_max_s=("charge_rest_s", "max"),
                  short_rest_frac=("short_rest", "mean"),
                  T_start_mean_C=("charge_T_start_C", "mean"),
                  impedance_before_frac=("impedance_before_charge", "mean"),
                  r0_mean_ohm=("r0_ohm", "mean"),
                  dTdt_mean_Kmin=("dTdt_max_Kmin", "mean"))
             .reset_index())


def _on_edge(peak_v, window):
    return (peak_v <= window[0] + ICA_DV / 2) | (peak_v >= window[1] - ICA_DV / 2)


def notes_stats(feats, curves_by_cycle):
    """Descriptive curve statistics quoted in features_notes.md (no capacity labels)."""
    valid = set(zip(feats["cell"], feats["cycle"]))
    rows = []
    for (cell, cy), (t, v, i, temp, cc) in curves_by_cycle.items():
        if (cell, cy) not in valid or cc is None:
            continue
        rest = np.flatnonzero(np.abs(i[:cc.start]) < I_REST_MAX)
        _, old_v = ica_peak(t[cc], v[cc], i[cc], ICA_WINDOW_REJECTED_V)
        rows.append({
            "cell": cell, "cycle": cy,
            "cc_start_V": v[cc.start],
            "cc_duration_s": t[cc.stop - 1] - t[cc.start],
            "r0_step_gap_s": t[cc.start] - t[rest[-1]] if rest.size else np.nan,
            "old_ica_peak_V": old_v,
        })
    d = pd.DataFrame(rows)
    old = d["old_ica_peak_V"].dropna()
    peak_v = feats["ica_peak_V"].dropna()
    peak_trend = feats.groupby("cell")[["cycle", "ica_peak_V"]].apply(
        lambda g: spearmanr(g["cycle"], g["ica_peak_V"], nan_policy="omit")[0])
    med_start = d.groupby("cell")["cc_start_V"].median().drop("B0018")

    stats = {
        "cc_start_median_V_min_B0005-7": med_start.min(),
        "cc_start_median_V_max_B0005-7": med_start.max(),
        "ica_peak_V_p05": peak_v.quantile(0.05),
        "ica_peak_V_p95": peak_v.quantile(0.95),
        "ica_peak_on_edge_n": int(_on_edge(peak_v, ICA_WINDOW_V).sum()),
        "ica_peak_n": len(peak_v),
        "ica_peak_V_vs_cycle_spearman_min": peak_trend.min(),
        "rejected_ica_on_edge_n": int(_on_edge(old, ICA_WINDOW_REJECTED_V).sum()),
        "rejected_ica_n": len(old),
        "cc_duration_s_p25": d["cc_duration_s"].quantile(0.25),
        "cc_duration_s_p75": d["cc_duration_s"].quantile(0.75),
        "r0_step_gap_s_p05": d["r0_step_gap_s"].quantile(0.05),
        "r0_step_gap_s_median": d["r0_step_gap_s"].median(),
        "r0_step_gap_s_p95": d["r0_step_gap_s"].quantile(0.95),
    }
    return pd.DataFrame({"stat": list(stats), "value": list(stats.values())})


def plot_features(feats, dt_window, path, figsize=None, fonts=None, ylabels=None,
                  suptitle=True, wspace=None):
    """ylabels overrides the y-labels; wspace (column gap) switches to constrained layout."""
    # Categorical slots 1-4 of the validated default palette, same as load_nasa.py.
    colors = dict(zip(CELLS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
    ink, muted, grid = "#0b0b0b", "#52514e", "#e5e4e0"
    # fonts overrides these sizes (figures_aimda.py passes print sizes)
    fs = {"suptitle": 11, "label": 9, "ylabel": 8, "tick": 7, "legend": 7, **(fonts or {})}
    labels = {
        "dt_cc_s": f"Δt CC {dt_window[0]:.2f}→{dt_window[1]:.2f} V (s)",
        "ica_peak_AhV": "ICA peak (Ah/V)",
        "ica_peak_V": "ICA peak voltage (V)",
        "dTdt_max_Kmin": "max dT/dt, early CC (K/min)",
        "r0_ohm": "R0 at charge start (Ω)",
        **(ylabels or {}),
    }

    fig, axes = plt.subplots(len(FEATURES), 2, figsize=figsize or (9, 2.4 * len(FEATURES)), dpi=150,
                             layout="constrained" if wspace is not None else None)
    for r, f in enumerate(FEATURES):
        for c, x in enumerate(["cycle", "capacity_Ah"]):
            ax = axes[r, c]
            for cell, g in feats.groupby("cell", sort=False):
                if x == "cycle":
                    ax.plot(g[x], g[f], lw=1.2, color=colors[cell], label=cell)
                else:
                    ax.scatter(g[x], g[f], s=8, color=colors[cell], label=cell,
                               edgecolors="none", alpha=0.85)
            ax.set_ylabel(labels[f] if c == 0 else "", fontsize=fs["ylabel"], color=ink)
            if r == len(FEATURES) - 1:
                ax.set_xlabel("Cycle" if x == "cycle" else "Capacity (Ah)", fontsize=fs["label"], color=ink)
            ax.grid(color=grid, lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(muted)
            ax.tick_params(colors=muted, labelsize=fs["tick"])
    if wspace is None:
        axes[0, 0].legend(frameon=False, fontsize=fs["legend"], ncol=4, loc="lower left",
                          bbox_to_anchor=(0, 1.02))
    else:
        # a figure legend, so the constrained layout does not widen the first column for it
        fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False,
                   fontsize=fs["legend"], ncol=4, loc="outside upper center")
    if suptitle:
        fig.suptitle("NASA charge-curve features vs cycle and vs capacity",
                     x=0.01, ha="left", fontsize=fs["suptitle"], color=ink)
    if wspace is None:
        fig.tight_layout()
    else:
        fig.align_ylabels(axes[:, 0])
        fig.get_layout_engine().set(wspace=wspace)
    fig.savefig(path)
    plt.close(fig)


def write_notes(path, dt_window, coverage, clusters, cycles, stats):
    """features_notes.md, with every number filled in from this run."""
    st = stats.set_index("stat")["value"]
    cov = coverage[coverage["start_V"] == dt_window[0]]
    cov_lines = "\n".join(f"| {r.cell} | {r.n_dt_cc} / {r.n_valid} | {r.coverage:.1%} |"
                          for r in cov.itertuples())
    prev = coverage[coverage["start_V"] == round(dt_window[0] - 0.01, 2)]
    prev_txt = (f"At {dt_window[0] - 0.01:.2f} V the worst cell ({prev.loc[prev.coverage.idxmin(), 'cell']}) "
                f"is at {prev.coverage.min():.1%}." if len(prev) else "")
    cl = clusters.set_index("cluster")
    s, l = cl.loc["dTdt<0"], cl.loc["dTdt>=0"]
    rest = cycles.loc[cycles["charge_valid"]].groupby("cell")["charge_rest_s"]
    others_min = rest.min().drop("B0018").min()
    b18 = cycles.loc[(cycles["cell"] == "B0018") & cycles["charge_valid"], "charge_rest_s"]
    b18_gap = (b18[b18 < SHORT_REST_S].max(), b18[b18 >= SHORT_REST_S].min())

    text = f"""# Health-indicator features: windows, thresholds and rationale

Generated by `src/features.py`; every number below comes from that run.
All windows and thresholds were set from **charge-curve shape** or **feature
coverage** only. None was chosen using capacity labels or correlation with
capacity. They were fixed before any model training.

## dt_cc: CC-phase time from {dt_window[0]:.2f} V to {dt_window[1]:.2f} V

- **End voltage {DT_CC_END_V:.2f} V (curve shape):** just past the main dQ/dV peak and
  below the 4.2 V CC cut-off, so the interval spans the flat, information-rich part of
  the CC voltage curve.
- **Start voltage {dt_window[0]:.2f} V (coverage):** dt_cc is undefined when CC charging
  starts above the start voltage, and the CC start voltage rises as cells age (the
  per-cell median is {st['cc_start_median_V_min_B0005-7']:.2f}-{st['cc_start_median_V_max_B0005-7']:.2f} V
  for B0005/6/7). Candidates from
  {DT_CC_START_GRID_V[0]:.2f} V to {DT_CC_START_GRID_V[-1]:.2f} V in 0.01 V steps were scanned, and the
  lowest one giving dt_cc on at least {DT_CC_MIN_COVERAGE:.0%} of valid charge cycles in
  **every** cell was taken. {prev_txt} Full scan: `results/dt_cc_start_coverage.csv`.

| cell | cycles with dt_cc | coverage |
|---|---|---|
{cov_lines}

## ICA peak: dQ/dV maximum in {ICA_WINDOW_V[0]:.2f}-{ICA_WINDOW_V[1]:.2f} V

- **Window (curve shape):** the main dQ/dV peak sits at
  {st['ica_peak_V_p05']:.2f}-{st['ica_peak_V_p95']:.2f} V (5th-95th percentile, all cells) and moves to
  higher voltage with ageing (Spearman of peak voltage vs cycle >=
  {st['ica_peak_V_vs_cycle_spearman_min']:.2f} in every cell). The window brackets it without
  reaching the 4.20 V CC cut-off; the maximum is on a window edge in
  {st['ica_peak_on_edge_n']:.0f} of {st['ica_peak_n']:.0f} cycles. The first window tried,
  {ICA_WINDOW_REJECTED_V[0]:.2f}-{ICA_WINDOW_REJECTED_V[1]:.2f} V, held only a shoulder: the maximum sat on
  its edge in {st['rejected_ica_on_edge_n']:.0f} of {st['rejected_ica_n']:.0f} cycles.
- **Smoothing:** dQ/dV on a {ICA_DV * 1000:.0f} mV voltage grid, Gaussian sigma
  {ICA_SIGMA_V * 1000:.0f} mV.
- **Sensitivity (`results/feature_window_sensitivity.csv`):** the window can be shifted
  by -0.05 V without effect. A +0.05 V shift (to 3.95-4.20 V) touches the CC cut-off, the
  maximum then lands on the 4.20 V edge for many cycles, and the feature degrades.

## dTdt_max: max temperature rise rate in the first {DTDT_WINDOW_S:.0f} s of CC

- **Window:** the first {DTDT_WINDOW_S:.0f} s, i.e. the first part of a CC phase that
  lasts {st['cc_duration_s_p25']:.0f}-{st['cc_duration_s_p75']:.0f} s (25th-75th percentile). T(t) is resampled to {DTDT_DT:.0f} s and smoothed with
  Gaussian sigma {DTDT_SIGMA_S:.0f} s; CC phases shorter than {DTDT_MIN_S:.0f} s give NaN.

## r0: resistance at the rest-to-CC current step at charge start

- (V at first CC sample - V at last rest sample) / (current step). Rest = |I| <
  {I_REST_MAX} A, CC = I > {I_CC_MIN} A. The two samples are {st['r0_step_gap_s_median']:.1f} s apart
  (median; 5th-95th percentile {st['r0_step_gap_s_p05']:.1f}-{st['r0_step_gap_s_p95']:.1f} s), so r0 includes
  fast polarisation as well as the ohmic drop. Rest voltages outside
  {V_SANE[0]}-{V_SANE[1]} V are logging glitches and give NaN.

## Other thresholds

- **CC phase:** the first contiguous run with I > {I_CC_MIN} A (setpoint 1.5 A).
- **short_rest = charge_rest_s < {SHORT_REST_S:.0f} s (rest-time distribution):** rest
  times fall into two separate groups. The longest short B0018 rest is {b18_gap[0]:.0f} s,
  the shortest long B0018 rest is {b18_gap[1]:.0f} s, and the shortest rest in
  B0005/6/7 is {others_min:.0f} s. {SHORT_REST_S:.0f} s lies in that gap. The first cycle of
  each cell has no preceding discharge (unknown rest) and counts as not short.

## B0018 finding: rest time drives the dTdt_max and r0 clusters

B0018's dTdt_max and r0 values alternate between two clusters. Splitting at
dTdt_max = 0 separates the charges exactly by how long the cell rested after the
previous discharge (`results/b0018_cluster_check.csv`):

| cluster | n | rest before charge (median, range) | start temp | impedance test before | r0 mean | dTdt_max mean |
|---|---|---|---|---|---|---|
| dTdt < 0 | {s.n:.0f} | {s.rest_median_s:.0f} s ({s.rest_min_s:.0f}-{s.rest_max_s:.0f} s) | {s.T_start_mean_C:.1f} °C | {s.impedance_before_frac:.0%} | {s.r0_mean_ohm:.3f} Ω | {s.dTdt_mean_Kmin:.3f} K/min |
| dTdt ≥ 0 | {l.n:.0f} | {l.rest_median_s:.0f} s ({l.rest_min_s:.0f}-{l.rest_max_s:.0f} s) | {l.T_start_mean_C:.1f} °C | {l.impedance_before_frac:.0%} | {l.r0_mean_ohm:.3f} Ω | {l.dTdt_mean_Kmin:.3f} K/min |

Most B0018 charges start {s.rest_median_s:.0f} s (median) after a discharge, on a cell that is still warm
and cooling: dT/dt is negative and r0 is lower. Charges after an impedance test
start after a long rest at ambient temperature and look like B0005/6/7, which always
rest at least {others_min:.0f} s. So r0 and dTdt_max are not comparable across cells
without the charge-start context.

**Handling:** r0 and dTdt_max are kept as features. `charge_rest_s`,
`charge_T_start_C` and `short_rest` are kept as extra model inputs so the model can
account for the rest-time effect.
"""
    path.write_text(text, encoding="utf-8")


def main():
    cycles = pd.read_csv(RESULTS_DIR / "nasa_cycles.csv")
    curves = split_curves(pd.read_csv(RESULTS_DIR / "nasa_charge_curves.csv.gz"))

    start, coverage = choose_dt_cc_start(cycles, curves)
    dt_window = (start, DT_CC_END_V)
    feats = build_features(cycles, curves, dt_window)
    corr = correlations(feats)
    sens = window_sensitivity(cycles, curves, dt_window)
    clusters = b0018_cluster_check(feats)
    stats = notes_stats(feats, curves)

    feats.to_csv(RESULTS_DIR / "nasa_features.csv", index=False)
    corr.to_csv(RESULTS_DIR / "nasa_feature_corr.csv", index=False)
    coverage.to_csv(RESULTS_DIR / "dt_cc_start_coverage.csv", index=False)
    sens.to_csv(RESULTS_DIR / "feature_window_sensitivity.csv", index=False)
    clusters.to_csv(RESULTS_DIR / "b0018_cluster_check.csv", index=False)
    stats.to_csv(RESULTS_DIR / "features_notes_stats.csv", index=False)
    plot_features(feats, dt_window, RESULTS_DIR / "nasa_features.png")
    write_notes(RESULTS_DIR / "features_notes.md", dt_window, coverage, clusters, cycles, stats)

    print(f"dt_cc start voltage (coverage rule, >= {DT_CC_MIN_COVERAGE:.0%} in every cell): "
          f"{start:.2f} V")
    print(coverage[coverage["start_V"] == start].to_string(index=False), "\n")

    print("NaN count per feature (of valid charge cycles):")
    nan = feats.groupby("cell", sort=False)[FEATURES].agg(lambda s: s.isna().sum())
    nan.insert(0, "n_valid", feats.groupby("cell", sort=False).size())
    print(nan.to_string(), "\n")

    lo, hi = ICA_WINDOW_V
    edge = feats["ica_peak_V"].le(lo + ICA_DV / 2) | feats["ica_peak_V"].ge(hi - ICA_DV / 2)
    print(f"ICA peak on window edge: {edge.sum()} of {feats['ica_peak_V'].notna().sum()}\n")

    print("Correlation with capacity (per cell):")
    wide = corr.pivot(index="feature", columns="cell", values=["pearson_r", "spearman_rho"])
    print(wide.reindex(FEATURES).round(3).to_string(), "\n")

    print("Window sensitivity (Pearson r / n):")
    s = sens.assign(v=sens["pearson_r"].round(3).astype(str) + " / " + sens["n"].astype(str))
    print(s.pivot(index=["feature", "shift_V"], columns="cell", values="v").to_string(), "\n")

    print("B0018 clusters (split at dTdt_max = 0):")
    print(clusters.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
