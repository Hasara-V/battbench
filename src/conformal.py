"""Split-conformal 90% prediction intervals for the fixed RF and v2 +L_mono, on NASA
and Oxford, propagated to NASA EOL ranges. Implements PLAN_v3.md (fixed before any
result); see it for the rationale and the limitations stated in advance.

Calibration (never the test cell T): for each other cell H, the model is trained on the
cells other than T and H (the existing inner splits of pidt_v2.setup() /
oxford_models.setup(), same hyperparameters; +L_mono with the lam_mono already selected
for T, lam_sei = 0) and predicts H. Scores = |y - y_hat| pooled over all H, per seed.
q = k-th smallest score, k = ceil((n + 1)(1 - ALPHA)); interval = [y_hat - q, y_hat + q]
around the existing outer predictions, which are used as saved (no retraining).

EOL range (NASA): rul.forecast() on (y_hat - q) and (y_hat + q) for cycles
FIRST_CYCLE..origin; range = [EOL of lower band, EOL of upper band], open if the upper
band does not cross within rul.MAX_HORIZON.

Each inner fit is cached in results/conformal_cache/; a restart skips cached fits.
No existing script, cache or results file is modified.

Outputs: results/conformal_inner_residuals.csv, conformal_quantiles.csv,
         conformal_coverage_runs.csv, conformal_coverage.csv, conformal_eol_runs.csv,
         conformal_eol.csv, conformal_inner_check.csv, conformal_nasa_bands.png
Usage:   python src/conformal.py                    inner fits (resumes), then summarise
         python src/conformal.py --summarise-only
"""
import json
import math
import os
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

import baselines
import load_oxford as lo
import oxford_models as om
import pidt_model as v1
import pidt_v2 as v2
import rul
from load_nasa import NOMINAL_AH as NASA_NOMINAL_AH

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "conformal_cache"

ALPHA = 0.10
SEEDS = baselines.SEEDS
MODELS = ["RF", "+L_mono"]
DATASETS = {"NASA": {"cells": v2.CELLS, "nominal_Ah": NASA_NOMINAL_AH},
            "Oxford": {"cells": lo.CELLS, "nominal_Ah": lo.NOMINAL_AH}}
N_JOBS = 12               # each fit is single-threaded, so results do not depend on N_JOBS
PROGRESS_EVERY = 20

CONFIG = {"NASA": {"nn": v2.CONFIG, "rf_trees": baselines.RF_TREES},
          "Oxford": om.CONFIG}


# ---------------------------------------------------------------- setup

def selected_lam():
    nasa = pd.read_csv(RESULTS_DIR / "pidt_v2_physics_params.csv").set_index("test_cell")["lam_mono"]
    ox = pd.read_csv(RESULTS_DIR / "oxford_folds.csv").set_index("test_cell")["lam_mono"]
    return {"NASA": nasa.astype(float).to_dict(), "Oxford": ox.astype(float).to_dict()}


def setup():
    """{dataset: (splits, params)}; splits[T] is the outer split, splits[T, H] the inner."""
    _, n_splits, n_params, _ = v2.setup()
    _, o_splits, o_params = om.setup()
    return {"NASA": (n_splits, n_params), "Oxford": (o_splits, o_params)}


# ---------------------------------------------------------------- inner fits
# spec: (dataset, model, T, H, lam_mono, seed); lam_mono is 0 for RF.

def inner_specs(lam):
    specs = []
    for ds in ["NASA", "Oxford"]:          # NASA nets are the slowest; start them first
        cells = DATASETS[ds]["cells"]
        for model in ["+L_mono", "RF"]:
            for t in cells:
                for h in cells:
                    if h != t:
                        for s in SEEDS:
                            specs.append((ds, model, t, h, lam[ds][t] if model == "+L_mono" else 0.0, s))
    return specs


def _cache_path(spec):
    ds, m, t, h, lm, s = spec
    name = f"{ds}_{'RF' if m == 'RF' else 'Lmono'}_{t}_{h}_lm{lm:g}_seed{s}"
    return CACHE_DIR / (re.sub(r"[^A-Za-z0-9._-]", "_", name) + ".json")


def load_fit(spec):
    try:
        d = json.loads(_cache_path(spec).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if d.get("config") == CONFIG[spec[0]] else None


def run_one(spec, split, p):
    torch.set_num_threads(1)
    ds, m, t, h, lm, seed = spec
    if m == "RF":
        pred = (baselines.fit_rf if ds == "NASA" else om.fit_rf)(split, seed)[0]
    else:
        pred = v1.fit_pidt(split, p, seed, True, lm, 0.0, False, model_cls=v2.CausalPIDT)[1]
    y = split["y_test"]
    pred = np.asarray(pred, float)
    out = {"config": CONFIG[ds], "spec": list(spec),
           "rmse_Ah": float(np.sqrt(np.mean((pred - y) ** 2))),
           "cycle": np.asarray(split["test_cycle"]).tolist(),
           "true_Ah": y.astype(float).tolist(), "pred_Ah": pred.tolist()}
    path = _cache_path(spec)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out), encoding="utf-8")
    os.replace(tmp, path)


def train(data, lam):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    specs = inner_specs(lam)
    todo = [s for s in specs if load_fit(s) is None]
    print(f"inner fits: {len(specs) - len(todo)}/{len(specs)} cached, {len(todo)} to run", flush=True)
    if not todo:
        return
    t0 = time.time()
    results = Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
        delayed(run_one)(s, data[s[0]][0][s[2], s[3]], data[s[0]][1][s[2], s[3]]) for s in todo)
    for done, _ in enumerate(results, 1):
        if done % PROGRESS_EVERY == 0 or done == len(todo):
            print(f"  {done}/{len(todo)} fits run, {time.time() - t0:.0f} s", flush=True)


def require(specs):
    out, missing = {}, []
    for s in specs:
        d = load_fit(s)
        (missing.append(s) if d is None else out.__setitem__(s, d))
    if missing:
        raise SystemExit(f"{len(missing)} inner fits missing from {CACHE_DIR} (first: {missing[0]}). "
                         "Run without --summarise-only first.")
    return out


# ---------------------------------------------------------------- calibration and coverage

def conformal_q(scores, alpha=ALPHA):
    """k-th smallest score, k = ceil((n + 1)(1 - alpha)); inf if k > n."""
    s = np.sort(np.asarray(scores, float))
    k = math.ceil((len(s) + 1) * (1 - alpha))
    return float(s[k - 1]) if k <= len(s) else np.inf


def outer_predictions():
    """{(dataset, model): DataFrame(test_cell, seed, cycle, true_Ah, pred_Ah)} as saved."""
    cols = ["test_cell", "seed", "cycle", "true_Ah", "pred_Ah"]
    base = pd.read_csv(RESULTS_DIR / "baselines_predictions.csv")
    nv2 = pd.read_csv(RESULTS_DIR / "pidt_v2_predictions.csv")
    ox = pd.read_csv(RESULTS_DIR / "oxford_models_predictions.csv")
    out = {("NASA", "RF"): base[(base.feature_set == "physics_valid") & (base.model == "RF")][cols],
           ("NASA", "+L_mono"): nv2[nv2.model == "+L_mono"][cols],
           ("Oxford", "RF"): ox[ox.model == "RF"][cols],
           ("Oxford", "+L_mono"): ox[ox.model == "+L_mono"][cols]}
    return {k: d[d.seed.isin(SEEDS)] for k, d in out.items()}


def inner_check(fits):
    """Refit vs cached held-out RMSE of the existing nested-selection +L_mono fits."""
    rows = []
    for (ds, m, t, h, lm, s), d in fits.items():
        if m != "+L_mono":
            continue
        old = (v2.load_fit((t, h, "lstm_attn", False, lm, 0.0, s)) if ds == "NASA"
               else om.load_fit(("lstm_attn", t, h, lm, s)))
        cached = old["run"]["rmse_Ah"] if old else np.nan
        rows.append({"dataset": ds, "test_cell": t, "inner_cell": h, "seed": s, "lam_mono": lm,
                     "refit_rmse_Ah": d["rmse_Ah"], "cached_rmse_Ah": cached,
                     "abs_diff_Ah": abs(d["rmse_Ah"] - cached)})
    return pd.DataFrame(rows)


def calibrate(fits):
    res = pd.concat([pd.DataFrame({"dataset": ds, "model": m, "test_cell": t, "inner_cell": h,
                                   "seed": s, "lam_mono": lm, "cycle": d["cycle"],
                                   "true_Ah": d["true_Ah"], "pred_Ah": d["pred_Ah"]})
                     for (ds, m, t, h, lm, s), d in fits.items()], ignore_index=True)
    res["abs_res_Ah"] = (res["true_Ah"] - res["pred_Ah"]).abs()
    q = (res.groupby(["dataset", "model", "test_cell", "seed"])["abs_res_Ah"]
            .agg(n_cal="size", q_Ah=conformal_q).reset_index())
    return res, q


def coverage(outer, q, data):
    qd = q.set_index(["dataset", "model", "test_cell", "seed"])
    rows = []
    for (ds, m), df in outer.items():
        splits = data[ds][0]
        nominal = DATASETS[ds]["nominal_Ah"]
        for (t, s), g in df.groupby(["test_cell", "seed"]):
            sp = splits[t]
            if len(g) != len(sp["y_test"]):
                raise SystemExit(f"{ds} {m} {t} seed {s}: {len(g)} saved predictions, "
                                 f"{len(sp['y_test'])} test windows")
            train_min = float(min(sp["y_train"].min(), sp["y_val"].min()))
            qq = qd.loc[(ds, m, t, s)]
            inside = (g["true_Ah"] - g["pred_Ah"]).abs() <= qq["q_Ah"]
            extrap = g["true_Ah"] < train_min
            rows.append({"dataset": ds, "model": m, "test_cell": t, "seed": s,
                         "n_cal": int(qq["n_cal"]), "q_Ah": qq["q_Ah"],
                         "width_Ah": 2 * qq["q_Ah"], "width_pct_nominal": 100 * 2 * qq["q_Ah"] / nominal,
                         "n_test": len(g), "coverage": inside.mean(),
                         "train_min_Ah": train_min, "n_extrap": int(extrap.sum()),
                         "coverage_extrap": inside[extrap].mean() if extrap.any() else np.nan})
    return pd.DataFrame(rows)


def agg_coverage(runs):
    cols = ["coverage", "width_Ah", "width_pct_nominal", "q_Ah", "coverage_extrap"]
    a = runs.groupby(["dataset", "model", "test_cell"], sort=False)[cols].agg(["mean", "std"])
    a.columns = [f"{x}_{y}" for x, y in a.columns]
    first = runs.groupby(["dataset", "model", "test_cell"], sort=False)[["n_cal", "n_test", "n_extrap"]].first()
    return a.join(first).reset_index()


# ---------------------------------------------------------------- EOL ranges (NASA)

def eol_ranges(outer, q):
    qd = q.set_index(["dataset", "model", "test_cell", "seed"])["q_Ah"]
    eol = rul.true_eol()
    rows = []
    for m in MODELS:
        for (t, s), g in outer["NASA", m].groupby(["test_cell", "seed"]):
            g = g.sort_values("cycle")
            n, c = g["cycle"].to_numpy(), g["pred_Ah"].to_numpy(float)
            qq = qd.loc[("NASA", m, t, s)]
            t_eol, last = eol[t]
            for origin in rul.ORIGINS:
                for fit in rul.FITS:
                    point = rul.forecast(n, c, origin, fit)[1]
                    lo_e = rul.forecast(n, c - qq, origin, fit)[1]
                    hi_e = rul.forecast(n, c + qq, origin, fit)[1]
                    forecast = not np.isnan(lo_e)
                    hi_bound = hi_e if not np.isnan(hi_e) else np.inf
                    rows.append({
                        "model": m, "test_cell": t, "origin": origin, "fit": fit, "seed": s,
                        "q_Ah": qq, "true_eol": t_eol, "last_cycle": last,
                        "point_eol": point, "eol_lo": lo_e, "eol_hi": hi_e,
                        "eol_forecast": forecast, "open_range": forecast and np.isnan(hi_e),
                        "range_width": hi_e - lo_e if forecast and not np.isnan(hi_e) else np.nan,
                        "inside": bool(forecast and not np.isnan(t_eol) and lo_e <= t_eol <= hi_bound),
                        # censored cell: definite false EOL if the whole range ends within the observed life
                        "false_eol": bool(np.isnan(t_eol) and forecast and hi_bound <= last),
                        "range_admits_eol_in_observed": bool(np.isnan(t_eol) and forecast and lo_e <= last)})
    return pd.DataFrame(rows)


def agg_eol(runs):
    g = runs.groupby(["model", "test_cell", "origin", "fit"], sort=False)
    return g.agg(true_eol=("true_eol", "first"), n_seeds=("seed", "size"),
                 n_inside=("inside", "sum"), n_eol_forecast=("eol_forecast", "sum"),
                 n_open=("open_range", "sum"), n_false_eol=("false_eol", "sum"),
                 eol_lo_mean=("eol_lo", "mean"), eol_hi_mean=("eol_hi", "mean"),
                 range_width_mean=("range_width", "mean"),
                 point_eol_mean=("point_eol", "mean")).reset_index()


# ---------------------------------------------------------------- plot

def plot_bands(outer, q, path):
    ink, muted, grid = "#0b0b0b", "#52514e", "#e5e4e0"
    colors = {"RF": "#2a78d6", "+L_mono": "#eb6834"}
    qd = q.set_index(["dataset", "model", "test_cell", "seed"])["q_Ah"]
    meas = pd.read_csv(RESULTS_DIR / "nasa_cycles.csv")
    cells = DATASETS["NASA"]["cells"]
    fig, axes = plt.subplots(len(MODELS), len(cells), figsize=(13, 6), dpi=150, sharey=True)
    for r, m in enumerate(MODELS):
        for ax, t in zip(axes[r], cells):
            g = outer["NASA", m]
            g = g[(g.test_cell == t) & (g.seed == SEEDS[0])].sort_values("cycle")
            qq = qd.loc[("NASA", m, t, SEEDS[0])]
            mt = meas[meas.cell == t]
            ax.plot(mt["cycle"], mt["capacity_Ah"], color=ink, lw=1.4, label="Measured")
            ax.plot(g["cycle"], g["pred_Ah"], color=colors[m], lw=1.1, label=f"{m}, seed {SEEDS[0]}")
            ax.fill_between(g["cycle"], g["pred_Ah"] - qq, g["pred_Ah"] + qq, color=colors[m],
                            alpha=0.18, lw=0, label=f"{100 * (1 - ALPHA):.0f}% interval")
            ax.axhline(rul.EOL_AH, color=muted, lw=0.9, ls=":")
            ax.set_title(f"{m}: test cell {t}", loc="left", fontsize=9, color=ink)
            ax.grid(color=grid, lw=0.6)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(muted)
            ax.tick_params(colors=muted, labelsize=7)
        axes[r, 0].legend(frameon=False, fontsize=7, loc="lower left")
        axes[r, 0].set_ylabel("Capacity (Ah)", fontsize=8, color=ink)
    for ax in axes[-1]:
        ax.set_xlabel("Cycle", fontsize=8, color=ink)
    fig.suptitle("NASA: split-conformal intervals calibrated on inner leave-one-cell-out residuals "
                 "(seed 0)", x=0.01, ha="left", fontsize=10, color=ink)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- main

def summarise(data, lam):
    fits = require(inner_specs(lam))
    res, q = calibrate(fits)
    outer = outer_predictions()
    cov_runs = coverage(outer, q, data)
    cov = agg_coverage(cov_runs)
    eol_runs = eol_ranges(outer, q)
    eol = agg_eol(eol_runs)
    check = inner_check(fits)

    res.to_csv(RESULTS_DIR / "conformal_inner_residuals.csv", index=False, float_format="%.6f")
    q.to_csv(RESULTS_DIR / "conformal_quantiles.csv", index=False)
    cov_runs.to_csv(RESULTS_DIR / "conformal_coverage_runs.csv", index=False)
    cov.to_csv(RESULTS_DIR / "conformal_coverage.csv", index=False)
    eol_runs.to_csv(RESULTS_DIR / "conformal_eol_runs.csv", index=False)
    eol.to_csv(RESULTS_DIR / "conformal_eol.csv", index=False)
    check.to_csv(RESULTS_DIR / "conformal_inner_check.csv", index=False)
    plot_bands(outer, q, RESULTS_DIR / "conformal_nasa_bands.png")

    pd.set_option("display.width", 250)
    print(f"inner check: max |refit - cached| RMSE = {check['abs_diff_Ah'].max():.2e} Ah "
          f"over {len(check)} fits ({check['cached_rmse_Ah'].isna().sum()} without a cached value)\n")
    for ds in DATASETS:
        c = cov[cov.dataset == ds]
        c = c.assign(v=c["coverage_mean"].map("{:.2f}".format) + " ± " + c["coverage_std"].map("{:.2f}".format)
                     + " | " + c["width_Ah_mean"].map("{:.4f}".format) + " Ah")
        print(f"{ds}: coverage | width\n"
              f"{c.pivot(index='model', columns='test_cell', values='v').to_string()}\n")
    print(eol[["model", "test_cell", "origin", "fit", "true_eol", "n_inside", "n_eol_forecast",
               "n_open", "n_false_eol", "eol_lo_mean", "eol_hi_mean"]].round(1).to_string(index=False))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarise-only", action="store_true")
    args = ap.parse_args()
    data, lam = setup(), selected_lam()
    if not args.summarise_only:
        train(data, lam)
    summarise(data, lam)
