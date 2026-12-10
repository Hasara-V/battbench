"""Second benchmark: next-point capacity on Oxford Dataset 1, trained from scratch.

No NASA-trained model is applied here (different cell, temperature and ageing).
Design fixed before any Oxford model result was seen:
  - inputs: dt_cc_s, ica_peak_AhV, ica_peak_V, dTdt_max_Kmin (src/oxford_features.py);
    no r0 (no rest before C1ch). NaN features are forward-filled within the cell.
  - one step = one characterisation point (100 drive cycles). A window is LOOKBACK
    consecutive points, target = capacity at the next point. Missing points are not
    filled: a window is used only if its LOOKBACK inputs and its target are all
    recorded and exactly POINT_STEP cycles apart.
  - leave-one-cell-out over the 8 cells, 5 seeds; scaling, early stopping, eps_relax
    and lambda selection use the training cells only.
  - early-stopping split: per training cell, windows in cycle order are cut into
    blocks of VAL_BLOCK; every VAL_EVERY-th block is validation (20%, as NASA, with
    blocks scaled to the shorter series: NASA has ~130 windows per cell, Oxford 25-60).
  - models, with NASA's hyperparameters:
      RF                fixed random forest on the flattened window (src/baselines.py)
      GRU               src/baselines.py fit_nn
      Causal LSTM+Attn  src/pidt_v2.py network, lam_mono = 0
      +L_mono           same, lam_mono chosen by nested leave-one-cell-out from
                        LAMBDA_GRID (for test cell T, each other cell H is held out in
                        turn and scored after training on the remaining six; lowest mean
                        RMSE over H and seeds wins, ties to the smaller lambda).
    The hybrid and L_sei are not run.
  - eps_relax = 95th percentile of measured point-to-point (100-cycle) capacity
    changes in the training cells. Spikes = predicted increases > eps_relax between
    test targets POINT_STEP cycles apart; the measured count uses the same rule.
  - extrapolation: share of a test cell's targets below the lowest training target
    (training + validation windows) of its fold.

Each finished fit is cached in results/oxford_cache/; a restart skips cached fits.
Outputs: results/oxford_models.csv, oxford_models_runs.csv, oxford_models_predictions.csv,
         oxford_inner_runs.csv, oxford_lambda_selection.csv, oxford_folds.csv,
         oxford_pred_vs_true.png
Usage:   python src/oxford_models.py                    train (resumes), then summarise
         python src/oxford_models.py --summarise-only
"""
import json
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
from sklearn.ensemble import RandomForestRegressor

import pidt_model as v1
import pidt_v2 as v2
from baselines import RF_TREES, SEEDS, fit_nn, metrics
from load_oxford import CELLS, NOMINAL_AH, POINT_STEP
from oxford_features import FEATURES

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "oxford_cache"

LOOKBACK = 5
VAL_BLOCK = 2
VAL_EVERY = 5
EPS_PCTL = v1.EPS_PCTL
LAMBDA_GRID = [0.0, 1.0, 10.0, 100.0]
N_JOBS = 12               # each fit is single-threaded, so results do not depend on N_JOBS
PROGRESS_EVERY = 50
MODELS = ["RF", "GRU", "Causal LSTM+Attn", "+L_mono"]

CONFIG = {"lookback": LOOKBACK, "val_block": VAL_BLOCK, "val_every": VAL_EVERY,
          "features": FEATURES, "eps_pctl": EPS_PCTL, "nn": v2.CONFIG, "rf_trees": RF_TREES}


# ---------------------------------------------------------------- data

def load_table():
    t = pd.read_csv(RESULTS_DIR / "oxford_features.csv").sort_values(["cell", "cycle"])
    t[FEATURES] = t.groupby("cell")[FEATURES].ffill()
    return t.reset_index(drop=True)


def _windows(g, features):
    x = g[features].to_numpy(float)
    cap, cyc = g["capacity_Ah"].to_numpy(float), g["cycle"].to_numpy()
    ends = [e for e in range(LOOKBACK - 1, len(g) - 1)
            if np.all(np.diff(cyc[e - LOOKBACK + 1:e + 2]) == POINT_STEP)
            and np.isfinite(x[e - LOOKBACK + 1:e + 1]).all()]
    ends = np.array(ends, int)
    X = np.stack([x[e - LOOKBACK + 1:e + 1] for e in ends])
    Y_seq = np.stack([cap[e - LOOKBACK + 2:e + 2] for e in ends])
    C_seq = np.stack([cyc[e - LOOKBACK + 2:e + 2] for e in ends])
    return X, cap[ends + 1], cyc[ends + 1], Y_seq, C_seq


def make_split(table, test_cell, features=FEATURES):
    """Same keys as dataset.make_split, so baselines.fit_nn and pidt_model.fit_pidt run as is."""
    train_rows = table[table["cell"] != test_cell]
    mean, std = train_rows[features].mean(), train_rows[features].std().replace(0, 1.0)
    scaled = table.copy()
    scaled[features] = (table[features] - mean) / std
    parts = {"train": [], "val": [], "test": []}
    for cell, g in scaled.groupby("cell", sort=False):
        X, y, cyc, Ys, Cs = _windows(g, features)
        if cell == test_cell:
            parts["test"].append((X, y, cyc, Ys, Cs, cell))
            continue
        val = (np.arange(len(y)) // VAL_BLOCK) % VAL_EVERY == VAL_EVERY - 1
        parts["train"].append((X[~val], y[~val], cyc[~val], Ys[~val], Cs[~val], cell))
        parts["val"].append((X[val], y[val], cyc[val], Ys[val], Cs[val], cell))
    out = {"features": list(features)}
    for name, items in parts.items():
        out[f"X_{name}"] = np.concatenate([p[0] for p in items]).astype(np.float32)
        out[f"y_{name}"] = np.concatenate([p[1] for p in items]).astype(np.float32)
        out[f"{name}_cycle"] = np.concatenate([p[2] for p in items])
        out[f"Y_{name}_seq"] = np.concatenate([p[3] for p in items]).astype(np.float32)
        out[f"{name}_cycle_seq"] = np.concatenate([p[4] for p in items])
        out[f"{name}_cell"] = np.concatenate([[p[5]] * len(p[1]) for p in items])
    return out


def step_diffs(cycles, values):
    """Changes between entries exactly POINT_STEP cycles apart (cycles sorted)."""
    cycles, values = np.asarray(cycles), np.asarray(values)
    o = np.argsort(cycles)
    cycles, values = cycles[o], values[o]
    ok = np.diff(cycles) == POINT_STEP
    return np.diff(values)[ok]


def fold_params(table, held_out):
    """eps_relax from 100-cycle capacity changes of the other cells. C0/A only feed
    the L_sei term of pidt_model.physics_losses, which is weighted 0 here."""
    train = table[table["cell"] != held_out]
    diffs = np.concatenate([step_diffs(g["cycle"], g["capacity_Ah"]) for _, g in train.groupby("cell")])
    slope, c0 = np.polyfit(np.sqrt(train["cycle"]), train["capacity_Ah"], 1)
    return {"eps_relax_Ah": float(np.percentile(diffs, EPS_PCTL)), "C0_Ah": float(c0),
            "A_Ah": float(-slope)}


def spikes(cycles, pred, eps):
    return int((step_diffs(cycles, pred) > eps).sum())


def setup():
    table = load_table()
    splits, params = {}, {}
    for t in CELLS:
        splits[t] = make_split(table, t)
        params[t] = fold_params(table, t)
        rest = table[table["cell"] != t]
        for h in CELLS:
            if h != t:
                splits[t, h] = make_split(rest, h)
                params[t, h] = fold_params(rest, h)
    return table, splits, params


# ---------------------------------------------------------------- fits
# spec: (model, outer T, inner H or "-", lam_mono, seed); model in RF, GRU, lstm_attn.

def _cache_path(spec):
    m, t, h, lm, seed = spec
    return CACHE_DIR / (re.sub(r"[^A-Za-z0-9._-]", "_", f"{m}_{t}_{h}_lm{lm:g}_seed{seed}") + ".json")


def load_fit(spec):
    try:
        d = json.loads(_cache_path(spec).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if d.get("config") == CONFIG else None


def fit_rf(split, seed):
    X = np.concatenate([split["X_train"], split["X_val"]])
    y = np.concatenate([split["y_train"], split["y_val"]])
    rf = RandomForestRegressor(n_estimators=RF_TREES, min_samples_leaf=2, max_features=0.33,
                               n_jobs=1, random_state=seed)
    rf.fit(X.reshape(len(y), -1), y)
    return rf.predict(split["X_test"].reshape(len(split["y_test"]), -1)), np.nan


def run_one(spec, split, p):
    torch.set_num_threads(1)
    m, t, h, lm, seed = spec
    if m == "RF":
        pred, epochs = fit_rf(split, seed)
    elif m == "GRU":
        pred, epochs = fit_nn("GRU", split, seed)
    else:
        _, pred, epochs = v1.fit_pidt(split, p, seed, True, lm, 0.0, False, model_cls=v2.CausalPIDT)
    y = split["y_test"]
    run = {**metrics(y, pred), "epochs": epochs}
    preds = None
    if h == "-":
        run["spikes"] = spikes(split["test_cycle"], pred, p["eps_relax_Ah"])
        preds = {"cycle": split["test_cycle"].tolist(), "true_Ah": y.astype(float).tolist(),
                 "pred_Ah": np.asarray(pred, float).tolist()}
    run = {k: v.item() if isinstance(v, np.generic) else v for k, v in run.items()}
    path = _cache_path(spec)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"config": CONFIG, "spec": list(spec), "run": run, "preds": preds}),
                   encoding="utf-8")
    os.replace(tmp, path)


def run_specs(specs, splits, params, name):
    specs = list(dict.fromkeys(specs))
    todo = [s for s in specs if load_fit(s) is None]
    print(f"  {name}: {len(specs) - len(todo)}/{len(specs)} fits cached, {len(todo)} to run", flush=True)
    if not todo:
        return
    t0 = time.time()
    key = lambda s: s[1] if s[2] == "-" else (s[1], s[2])
    results = Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
        delayed(run_one)(s, splits[key(s)], params[key(s)]) for s in todo)
    for done, _ in enumerate(results, 1):
        if done % PROGRESS_EVERY == 0 or done == len(todo):
            print(f"  {name}: {done}/{len(todo)} fits run, {time.time() - t0:.0f} s", flush=True)


def require(specs, stage):
    out, missing = {}, []
    for s in dict.fromkeys(specs):
        d = load_fit(s)
        (missing.append(s) if d is None else out.__setitem__(s, d))
    if missing:
        raise SystemExit(f"{stage}: {len(missing)} fits missing from {CACHE_DIR} "
                         f"(first: {missing[0]}). Run the training step first.")
    return out


def inner_specs():
    return [("lstm_attn", t, h, lm, s) for t in CELLS for lm in LAMBDA_GRID
            for h in CELLS if h != t for s in SEEDS]


def select(fits):
    df = pd.DataFrame([{"test_cell": s[1], "inner_cell": s[2], "lam_mono": s[3], "seed": s[4],
                        "inner_rmse_Ah": d["run"]["rmse_Ah"]} for s, d in fits.items()])
    mean = (df.groupby(["test_cell", "lam_mono"])["inner_rmse_Ah"].mean().reset_index()
              .sort_values(["test_cell", "lam_mono"]))
    best = mean.loc[mean.groupby("test_cell")["inner_rmse_Ah"].idxmin()]
    return dict(zip(best["test_cell"], best["lam_mono"])), df, mean


def outer_specs(lam_mono=None):
    specs = {}
    for t in CELLS:
        for s in SEEDS:
            specs["RF", t, s] = ("RF", t, "-", 0.0, s)
            specs["GRU", t, s] = ("GRU", t, "-", 0.0, s)
            specs["Causal LSTM+Attn", t, s] = ("lstm_attn", t, "-", 0.0, s)
            if lam_mono is not None:
                specs["+L_mono", t, s] = ("lstm_attn", t, "-", lam_mono[t], s)
    return specs


def train():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _, splits, params = setup()
    t0 = time.time()
    run_specs(inner_specs() + list(outer_specs().values()), splits, params,
              "stage A (lam_mono inner grid, RF, GRU, lam_mono = 0)")
    lam_mono, _, _ = select(require(inner_specs(), "stage A"))
    print(f"[{time.time() - t0:.0f}s] lam_mono per fold: {lam_mono}", flush=True)
    run_specs(list(outer_specs(lam_mono).values()), splits, params, "stage B (+L_mono outer fits)")
    print(f"[{time.time() - t0:.0f}s] training done", flush=True)


# ---------------------------------------------------------------- summary

def plot(preds, table, path):
    ink, muted, grid = "#0b0b0b", "#52514e", "#e5e4e0"
    colors = dict(zip(MODELS, ["#2a78d6", "#eb6834", "#1baf7a", "#8f5bd6"]))
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), dpi=150, sharey=True)
    for ax, cell in zip(axes.flat, CELLS):
        t = table[table["cell"] == cell]
        ax.plot(t["cycle"], t["capacity_Ah"], "o", ms=2, color=ink, label="True")
        for m in MODELS:
            g = preds[(preds["model"] == m) & (preds["test_cell"] == cell)].groupby("cycle")["pred_Ah"]
            mean, sd = g.mean(), g.std()
            ax.plot(mean.index, mean, color=colors[m], lw=1.1, label=m)
            ax.fill_between(mean.index, mean - sd, mean + sd, color=colors[m], alpha=0.15, lw=0)
        ax.set_title(f"Test cell {cell}", loc="left", fontsize=9, color=ink)
        ax.grid(color=grid, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(muted)
        ax.tick_params(colors=muted, labelsize=7)
    for ax in axes[1]:
        ax.set_xlabel("Drive cycle", fontsize=8, color=ink)
    for ax in axes[:, 0]:
        ax.set_ylabel("Capacity (Ah)", fontsize=8, color=ink)
    axes[0, 0].legend(frameon=False, fontsize=7, ncol=5, loc="lower left", bbox_to_anchor=(0, 1.12))
    fig.suptitle(f"Oxford Dataset 1, next-point capacity, leave-one-cell-out "
                 f"(mean ± std over {len(SEEDS)} seeds)", x=0.01, ha="left", fontsize=10, color=ink)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def summarise():
    table, splits, params = setup()
    lam_mono, inner, inner_mean = select(require(inner_specs(), "stage A"))
    outer = outer_specs(lam_mono)
    fits = require(outer.values(), "stage B")

    runs, preds = [], []
    for (m, t, s), spec in outer.items():
        d = fits[spec]
        runs.append({"model": m, "test_cell": t, "seed": s, "lam_mono": spec[3], **d["run"]})
        preds.append(pd.DataFrame({"model": m, "test_cell": t, "seed": s, **d["preds"]}))
    runs, preds = pd.DataFrame(runs), pd.concat(preds, ignore_index=True)
    runs["rmse_pct_nominal"] = 100 * runs["rmse_Ah"] / NOMINAL_AH
    cols = ["rmse_Ah", "rmse_pct_nominal", "mae_Ah", "mape_pct", "spikes", "epochs"]
    agg = runs.groupby(["model", "test_cell"], sort=False)[cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()

    folds = []
    for t in CELLS:
        sp, p = splits[t], params[t]
        train_min = float(min(sp["y_train"].min(), sp["y_val"].min()))
        folds.append({
            "test_cell": t, "n_train_windows": len(sp["y_train"]), "n_val_windows": len(sp["y_val"]),
            "n_test_windows": len(sp["y_test"]),
            "first_target_cycle": int(sp["test_cycle"].min()), "last_target_cycle": int(sp["test_cycle"].max()),
            "eps_relax_Ah": p["eps_relax_Ah"], "lam_mono": lam_mono[t],
            "measured_spikes": spikes(sp["test_cycle"], sp["y_test"], p["eps_relax_Ah"]),
            "train_min_Ah": train_min, "test_min_Ah": float(sp["y_test"].min()),
            "share_targets_below_train_min": float((sp["y_test"] < train_min).mean()),
            "n_targets_below_train_min": int((sp["y_test"] < train_min).sum()),
            # recorded points that are never a target (first LOOKBACK, or after a gap)
            "untargeted_cycles": " ".join(str(c) for c in sorted(
                set(table.loc[table["cell"] == t, "cycle"]) - set(sp["test_cycle"].tolist())))})
    folds = pd.DataFrame(folds)

    runs.to_csv(RESULTS_DIR / "oxford_models_runs.csv", index=False)
    agg.to_csv(RESULTS_DIR / "oxford_models.csv", index=False)
    preds.to_csv(RESULTS_DIR / "oxford_models_predictions.csv", index=False, float_format="%.5f")
    inner.to_csv(RESULTS_DIR / "oxford_inner_runs.csv", index=False)
    inner_mean.to_csv(RESULTS_DIR / "oxford_lambda_selection.csv", index=False)
    folds.to_csv(RESULTS_DIR / "oxford_folds.csv", index=False)
    plot(preds, table, RESULTS_DIR / "oxford_pred_vs_true.png")

    pd.set_option("display.width", 250)
    print(folds.round(4).to_string(index=False), "\n")
    for col, d in [("rmse_Ah", 4), ("rmse_pct_nominal", 2), ("spikes", 1)]:
        agg["v"] = (agg[f"{col}_mean"].map(f"{{:.{d}f}}".format) + " ± "
                    + agg[f"{col}_std"].map(f"{{:.{d}f}}".format))
        tab = agg.pivot(index="model", columns="test_cell", values="v").reindex(MODELS)[CELLS]
        if col == "spikes":
            tab.loc["Measured"] = folds.set_index("test_cell")["measured_spikes"].astype(str)[CELLS]
        print(f"{col}:\n{tab.to_string()}\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarise-only", action="store_true")
    if not ap.parse_args().summarise_only:
        train()
    summarise()
