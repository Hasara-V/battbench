"""Health features from the Oxford 1C charge curves (C1ch), per characterisation point.

Same features and window rules as src/features.py (NASA), applied to this cell:
  dt_cc_s        time for V to rise from the start voltage to the end voltage.
  ica_peak_AhV,  height and voltage of the smoothed dQ/dV max in the ICA window
  ica_peak_V     (same grid step and smoothing as NASA; Q is the logged charge q).
  dTdt_max_Kmin  max temperature rise rate in the first DTDT_WINDOW_S of the charge
                 (NASA's function and constants). NaN when the C1ch temperature is
                 outside load_oxford.T_SANE_C (sensor fault).
No r0: every C1ch starts 0.001-0.051 s after the 1C discharge ends, with no rest,
so the voltage step at charge start mixes the -1C -> +1C current reversal with the
discharge's polarisation; there is no relaxed voltage to take the step from.
C1ch is CC throughout (current 0.74 A up to the 4.2 V end, no CV), so the whole
record is the CC phase.

Window rules (curve shape and coverage only, never capacity; pooled over all cells,
like NASA):
  main peak      global dQ/dV max of each C1ch in MAIN_PEAK_SEARCH_V.
  ICA window     [5th pct of main-peak voltage - ICA_MARGIN_V, 95th pct + ICA_MARGIN_V],
                 rounded outward to WINDOW_STEP_V. NASA's 3.90-4.15 V window spans its
                 peak's 3.97-4.09 V percentile range with 0.06-0.07 V margins.
  dt_cc end      "just past the main dQ/dV peak, below the cut-off": the 95th pct of
                 main-peak voltage rounded up to WINDOW_STEP_V. (NASA's 4.05 V was set
                 by eye and lies inside its peak range, 3.97-4.09 V; this states the
                 rule explicitly instead.)
  dt_cc start    NASA's coverage rule: lowest candidate in the NASA grid
                 (features.DT_CC_START_GRID_V) giving dt_cc on >= 90% of points in
                 every cell.

Outputs: results/oxford_features.csv, results/oxford_feature_corr.csv,
         results/oxford_dt_cc_start_coverage.csv,
         results/oxford_feature_window_sensitivity.csv, results/oxford_windows.csv,
         results/oxford_features.png, results/oxford_features_notes.md
Usage:   python src/oxford_features.py   (after src/load_oxford.py)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from features import (DT_CC_MIN_COVERAGE, DT_CC_START_GRID_V, DTDT_WINDOW_S, ICA_DV,
                      ICA_SIGMA_V, SENSITIVITY_SHIFTS_V, correlations, dTdt_max, dt_cc)
from load_oxford import CELLS, T_SANE_C, load_points

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

MAIN_PEAK_SEARCH_V = (3.40, 4.15)   # V; excludes the steep start and the 4.2 V cut-off
ICA_MARGIN_V = 0.05
WINDOW_STEP_V = 0.05
FEATURES = ["dt_cc_s", "ica_peak_AhV", "ica_peak_V", "dTdt_max_Kmin"]
WINDOWED = ["dt_cc_s", "ica_peak_AhV", "ica_peak_V"]


def dqdv(v, q, lo, hi):
    """(voltage grid, smoothed dQ/dV in Ah/V) over [lo, hi], NaN-free, or None if the
    curve does not span [lo, hi]."""
    vm = np.maximum.accumulate(v)            # Q(V) needs monotonic V
    if vm[0] > lo or vm[-1] < hi:
        return None
    keep = np.concatenate([[True], np.diff(vm) > 0])
    pad = 3 * ICA_SIGMA_V
    grid = np.arange(max(lo - pad, vm[0]), min(hi + pad, vm[-1]) + ICA_DV / 2, ICA_DV)
    d = gaussian_filter1d(np.gradient(np.interp(grid, vm[keep], q[keep]), ICA_DV),
                          ICA_SIGMA_V / ICA_DV, mode="nearest")
    win = (grid >= lo) & (grid <= hi)
    return grid[win], d[win]


def ica_peak(v, q, window):
    r = dqdv(v, q, *window)
    if r is None:
        return np.nan, np.nan
    k = np.argmax(r[1])
    return r[1][k], r[0][k]


def choose_windows(points):
    """ICA window and dt_cc end from the main-peak voltage distribution (no capacity)."""
    peak_v = np.array([ica_peak(p["C1ch"]["v"], p["C1ch"]["q_Ah"], MAIN_PEAK_SEARCH_V)[1]
                       for p in points.values()])
    p05, p95 = np.nanpercentile(peak_v, [5, 95])
    snap = lambda x, f: round(f(round(x / WINDOW_STEP_V, 6)) * WINDOW_STEP_V, 2)
    ica = (snap(p05 - ICA_MARGIN_V, np.floor), snap(p95 + ICA_MARGIN_V, np.ceil))
    return ica, snap(p95, np.ceil), {"main_peak_V_p05": p05, "main_peak_V_p95": p95,
                                     "main_peak_V_min": np.nanmin(peak_v),
                                     "main_peak_V_max": np.nanmax(peak_v)}


def choose_dt_cc_start(points, end_v):
    rows = []
    for start in DT_CC_START_GRID_V:
        if start >= end_v:
            continue
        for cell in CELLS:
            keys = [k for k in points if k[0] == cell]
            ok = sum(np.isfinite(dt_cc(points[k]["C1ch"]["t_s"], points[k]["C1ch"]["v"],
                                       (start, end_v))) for k in keys)
            rows.append({"start_V": start, "cell": cell, "n_points": len(keys),
                         "n_dt_cc": ok, "coverage": ok / len(keys)})
    cov = pd.DataFrame(rows)
    meets = cov.groupby("start_V")["coverage"].min() >= DT_CC_MIN_COVERAGE
    if not meets.any():
        raise RuntimeError("no candidate dt_cc start voltage reaches the coverage target")
    return float(meets[meets].index.min()), cov


def point_features(p, dt_window, ica_window):
    ch = p["C1ch"]
    t, v, q, temp = ch["t_s"], ch["v"], ch["q_Ah"], ch["T"]
    out = {"dt_cc_s": dt_cc(t, v, dt_window)}
    out["ica_peak_AhV"], out["ica_peak_V"] = ica_peak(v, q, ica_window)
    t_ok = temp.min() > T_SANE_C[0] and temp.max() < T_SANE_C[1]
    out["dTdt_max_Kmin"] = dTdt_max(t, temp) if t_ok else np.nan
    return out


def build_features(points, capacity, dt_window, ica_window):
    rows = [{"cell": c, "cycle": cy, "capacity_Ah": capacity[c, cy],
             **point_features(p, dt_window, ica_window)} for (c, cy), p in points.items()]
    return pd.DataFrame(rows).sort_values(["cell", "cycle"]).reset_index(drop=True)


def window_sensitivity(points, capacity, dt_window, ica_window):
    out = []
    for s in SENSITIVITY_SHIFTS_V:
        dt_w = (dt_window[0] + s, dt_window[1] + s)
        ica_w = (ica_window[0] + s, ica_window[1] + s)
        corr = correlations(build_features(points, capacity, dt_w, ica_w), WINDOWED)
        corr.insert(0, "shift_V", s)
        corr.insert(1, "window_lo_V", np.where(corr["feature"] == "dt_cc_s", dt_w[0], ica_w[0]))
        corr.insert(2, "window_hi_V", np.where(corr["feature"] == "dt_cc_s", dt_w[1], ica_w[1]))
        out.append(corr)
    return pd.concat(out, ignore_index=True)


def on_edge(peak_v, window):
    return (peak_v <= window[0] + ICA_DV / 2) | (peak_v >= window[1] - ICA_DV / 2)


def plot_features(feats, dt_window, ica_window, path):
    colors = dict(zip(CELLS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                              "#8f5bd6", "#d6457a", "#3fb6c6", "#7a7a75"]))
    ink, muted, grid = "#0b0b0b", "#52514e", "#e5e4e0"
    labels = {"dt_cc_s": f"Δt CC {dt_window[0]:.2f}→{dt_window[1]:.2f} V (s)",
              "ica_peak_AhV": f"ICA peak {ica_window[0]:.2f}–{ica_window[1]:.2f} V (Ah/V)",
              "ica_peak_V": "ICA peak voltage (V)",
              "dTdt_max_Kmin": f"max dT/dt, first {DTDT_WINDOW_S:.0f} s (K/min)"}
    fig, axes = plt.subplots(len(FEATURES), 2, figsize=(9, 2.4 * len(FEATURES)), dpi=150)
    for r, f in enumerate(FEATURES):
        for c, x in enumerate(["cycle", "capacity_Ah"]):
            ax = axes[r, c]
            for cell, g in feats.groupby("cell", sort=False):
                if x == "cycle":
                    ax.plot(g[x], g[f], lw=1.1, color=colors[cell], label=cell)
                else:
                    ax.scatter(g[x], g[f], s=7, color=colors[cell], edgecolors="none", alpha=0.85)
            ax.set_ylabel(labels[f] if c == 0 else "", fontsize=8, color=ink)
            if r == len(FEATURES) - 1:
                ax.set_xlabel("Drive cycle" if x == "cycle" else "Capacity (Ah)", fontsize=9, color=ink)
            ax.grid(color=grid, lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(muted)
            ax.tick_params(colors=muted, labelsize=7)
    axes[0, 0].legend(frameon=False, fontsize=7, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.02))
    fig.suptitle("Oxford C1ch features vs drive cycle and vs capacity", x=0.01, ha="left",
                 fontsize=11, color=ink)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_notes(path, dt_window, ica_window, shape, coverage, feats, corr, sens):
    edge = int(on_edge(feats["ica_peak_V"].dropna(), ica_window).sum())
    n_peak = int(feats["ica_peak_V"].notna().sum())
    cov = coverage[coverage["start_V"] == dt_window[0]]
    nan = feats[FEATURES].isna().sum()
    wide = corr.pivot(index="feature", columns="cell", values="pearson_r").reindex(FEATURES)[CELLS]
    corr_lines = "\n".join(f"| {f} | " + " | ".join(f"{wide.loc[f, c]:.2f}" for c in CELLS) + " |"
                           for f in FEATURES)
    sens_w = sens.pivot_table(index=["feature", "shift_V"], columns="cell", values="pearson_r")[CELLS]
    sens_lines = "\n".join(f"| {f} | {s:+.2f} | " + " | ".join(f"{sens_w.loc[(f, s), c]:.2f}" for c in CELLS) + " |"
                           for f, s in sens_w.index)
    text = f"""# Oxford features: windows and rationale

Generated by `src/oxford_features.py`; every number below comes from that run.
Windows follow the NASA rules (`results/features_notes.md`): curve shape and
coverage only, pooled over all cells, never capacity.

- **Main dQ/dV peak** (global max of each C1ch in {MAIN_PEAK_SEARCH_V[0]:.2f}–{MAIN_PEAK_SEARCH_V[1]:.2f} V):
  {shape['main_peak_V_min']:.3f}–{shape['main_peak_V_max']:.3f} V, 5th–95th percentile
  {shape['main_peak_V_p05']:.3f}–{shape['main_peak_V_p95']:.3f} V.
- **ICA window {ica_window[0]:.2f}–{ica_window[1]:.2f} V:** percentile range ± {ICA_MARGIN_V} V,
  rounded outward to {WINDOW_STEP_V} V. Peak on the window edge in {edge} of {n_peak} points.
  Same grid ({ICA_DV * 1000:.0f} mV) and smoothing (sigma {ICA_SIGMA_V * 1000:.0f} mV) as NASA.
- **dt_cc end {dt_window[1]:.2f} V:** 95th-percentile peak voltage rounded up to {WINDOW_STEP_V} V
  (just past the main peak, below the 4.2 V cut-off).
- **dt_cc start {dt_window[0]:.2f} V:** NASA's coverage rule (lowest start in
  {DT_CC_START_GRID_V[0]:.2f}–{DT_CC_START_GRID_V[-1]:.2f} V with ≥ {DT_CC_MIN_COVERAGE:.0%} coverage in every cell).
  Every C1ch starts at 2.7–2.8 V after a full discharge, so coverage is
  {cov['coverage'].min():.0%} at every candidate and the rule returns the lowest one.
- **dTdt_max:** NASA's function, first {DTDT_WINDOW_S:.0f} s of the charge. NaN where the C1ch
  temperature is outside {T_SANE_C[0]:.0f}–{T_SANE_C[1]:.0f} °C ({int(nan['dTdt_max_Kmin'])} point(s)).
  The cell warms by only ~0.1 K during a 1C charge in the 40 °C chamber, so this
  feature is small and noisy.
- **No r0:** C1ch begins 0.001–0.051 s after the 1C discharge, with no rest; the voltage
  step at charge start is not taken from a relaxed state.

NaN count per feature: {", ".join(f"{f} {int(nan[f])}" for f in FEATURES)} (of {len(feats)} points).

Pearson correlation with capacity, per cell:

| feature | {" | ".join(CELLS)} |
|---|{"---|" * len(CELLS)}
{corr_lines}

Window sensitivity, Pearson r with each window shifted as a whole:

| feature | shift (V) | {" | ".join(CELLS)} |
|---|---|{"---|" * len(CELLS)}
{sens_lines}
"""
    path.write_text(text, encoding="utf-8")


def main():
    points = load_points()
    pts = pd.read_csv(RESULTS_DIR / "oxford_points.csv")
    capacity = dict(zip(zip(pts["cell"], pts["cycle"]), pts["capacity_Ah"]))

    ica_window, end_v, shape = choose_windows(points)
    start_v, coverage = choose_dt_cc_start(points, end_v)
    dt_window = (start_v, end_v)
    feats = build_features(points, capacity, dt_window, ica_window)
    corr = correlations(feats, FEATURES)
    sens = window_sensitivity(points, capacity, dt_window, ica_window)
    windows = pd.DataFrame([{"dt_cc_start_V": start_v, "dt_cc_end_V": end_v,
                             "ica_lo_V": ica_window[0], "ica_hi_V": ica_window[1],
                             "ica_on_edge_n": int(on_edge(feats["ica_peak_V"].dropna(), ica_window).sum()),
                             "ica_peak_n": int(feats["ica_peak_V"].notna().sum()), **shape}])

    feats.to_csv(RESULTS_DIR / "oxford_features.csv", index=False)
    corr.to_csv(RESULTS_DIR / "oxford_feature_corr.csv", index=False)
    coverage.to_csv(RESULTS_DIR / "oxford_dt_cc_start_coverage.csv", index=False)
    sens.to_csv(RESULTS_DIR / "oxford_feature_window_sensitivity.csv", index=False)
    windows.to_csv(RESULTS_DIR / "oxford_windows.csv", index=False)
    plot_features(feats, dt_window, ica_window, RESULTS_DIR / "oxford_features.png")
    write_notes(RESULTS_DIR / "oxford_features_notes.md", dt_window, ica_window, shape,
                coverage, feats, corr, sens)

    print(windows.round(4).T.to_string(), "\n")
    print("NaN per feature:", feats[FEATURES].isna().sum().to_dict(), "\n")
    print("Pearson r with capacity:")
    print(corr.pivot(index="feature", columns="cell", values="pearson_r")
              .reindex(FEATURES)[CELLS].round(3).to_string())


if __name__ == "__main__":
    main()
