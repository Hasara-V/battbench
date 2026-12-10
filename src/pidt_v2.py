"""Physics-informed model, revision 2 (run after src/pidt_model.py; changes decided
before seeing any v2 results).

Changes from the first run (src/pidt_model.py, kept intact for comparison):
 1. Causal network: unidirectional LSTM + self-attention masked to earlier steps.
    Step k of a window now sees only inputs up to step k, so every step is a genuine
    one-cycle-ahead forecast and L_mono (consecutive steps) acts on forecasts.
 2. Hybrid trend C = C0 - A*sqrt(n) is fitted on the training cells from cycle
    TREND_MIN_CYCLE onward (avoids the steep early drop that put C0 at 2.04-2.15 Ah).
    L_sei keeps the first run's full-range fit, which this revision does not change.
 3. lambda selection by nested leave-one-cell-out instead of the overlapping
    validation split: for test cell T, each remaining cell H is held out in turn, a
    model is trained on the other two (scaling, physics parameters and the early-
    stopping split from those two only) and scored on H. The lambda with the lowest
    RMSE on H, averaged over H and seeds, is chosen. T is never used. Grid:
    LAMBDA_GRID. lam_mono first, then lam_sei with lam_mono fixed; the hybrid reuses
    both (its lambdas are not selected separately).
 4. The measured capacity's own spike count (increases > eps_relax between
    consecutive test cycles) is reported next to each model's.

Unchanged: physics_valid inputs, 30-cycle windows, outer leave-one-cell-out, 5 seeds,
blocked validation split for early stopping, MAX_EPOCHS = 200, PATIENCE, eps_relax,
the SEI band, and the loss (see src/pidt_model.py). All NASA cells were cycled at
24 degC, so the Arrhenius factor of the SEI term is a constant folded into A: the
temperature dependence CANNOT be tested with this data.

Each finished fit is written to results/pidt_v2_cache/ as it completes; a restart
skips fits already there. Fits are keyed by their settings, so identical fits
(e.g. lam = 0 and the plain causal LSTM+attention) are run once.

Outputs: results/pidt_v2.csv, results/pidt_v2_runs.csv, results/pidt_v2_inner_runs.csv,
         results/pidt_v2_predictions.csv, results/pidt_v2_lambda_selection.csv,
         results/pidt_v2_physics_params.csv, results/pidt_v2_vs_baseline.csv,
         results/pidt_v2_pred_vs_true.png, results/pidt_v2_notes.md
Usage:   python src/pidt_v2.py                    train (resumes from cache), then summarise
         python src/pidt_v2.py --summarise-only   build the outputs from the cache only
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
from torch import nn

import pidt_model as v1
from dataset import CELLS, PHYSICS_VALID, load_table, make_split

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "pidt_v2_cache"   # one JSON file per finished fit

SEEDS = v1.SEEDS
HIDDEN = 64               # unidirectional; same width as v1's 2 x 32 BiLSTM
HEADS = v1.HEADS
TREND_MIN_CYCLE = 10      # hybrid trend fitted on training cycles >= this
LAMBDA_GRID = [0.0, 1.0, 10.0, 100.0]
N_JOBS = 3
PROGRESS_EVERY = 10

# Everything that changes a fit's result; cached fits with a different CONFIG are refitted.
CONFIG = {**v1.CONFIG, "version": "v2-causal", "hidden": HIDDEN,
          "trend_min_cycle": TREND_MIN_CYCLE}

# Outer variants: (architecture, hybrid, which lambdas). "sel" = nested-LOCO choice.
VARIANTS = {
    "Causal LSTM":       ("lstm", False, None),
    "Causal LSTM+Attn":  ("lstm_attn", False, None),
    "+L_mono":           ("lstm_attn", False, "mono"),
    "+L_mono+L_sei":     ("lstm_attn", False, "mono+sei"),
    "Hybrid":            ("lstm_attn", True, "mono+sei"),
}


# ---------------------------------------------------------------- model

class CausalPIDT(nn.Module):
    """Unidirectional LSTM + self-attention masked so step k attends to steps <= k."""

    def __init__(self, n_in, attention=True):
        super().__init__()
        self.lstm = nn.LSTM(n_in, HIDDEN, batch_first=True)
        self.attention = attention
        if attention:
            self.attn = nn.MultiheadAttention(HIDDEN, HEADS, batch_first=True)
            self.norm = nn.LayerNorm(HIDDEN)
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x):                     # x: (batch, time, features)
        h, _ = self.lstm(x)
        if self.attention:
            L = h.shape[1]
            future = torch.triu(torch.ones(L, L, dtype=torch.bool, device=h.device), diagonal=1)
            a, _ = self.attn(h, h, h, attn_mask=future, need_weights=False)
            h = self.norm(h + a)
        return self.head(h).squeeze(-1)       # (batch, time)


# ---------------------------------------------------------------- folds and params

def fold_params(table, held_out):
    """v1 physics params (eps_relax, full-range C0/A for L_sei) from the cells in
    `table` other than held_out, plus the hybrid trend fitted from TREND_MIN_CYCLE."""
    p = v1.physics_params(table, held_out)
    train = table[(table["cell"] != held_out) & (table["cycle"] >= TREND_MIN_CYCLE)]
    slope, c0 = np.polyfit(np.sqrt(train["cycle"]), train["capacity_Ah"], 1)
    p["trend"] = {"C0_Ah": float(c0), "A_Ah": float(-slope)}
    return p


def setup():
    """Outer folds keyed by T, inner folds keyed by (T, H); T never enters an inner fold."""
    table = load_table()
    splits, params = {}, {}
    for t in CELLS:
        splits[t] = make_split(table, t, PHYSICS_VALID)
        params[t] = fold_params(table, t)
        rest = table[table["cell"] != t]
        for h in CELLS:
            if h != t:
                splits[t, h] = make_split(rest, h, PHYSICS_VALID)
                params[t, h] = fold_params(rest, h)
    isos = {t: v1.monotone_trend(splits[t]["test_cycle"], splits[t]["y_test"]) for t in CELLS}
    return table, splits, params, isos


# ---------------------------------------------------------------- fits and cache
# A fit spec: (outer T, inner H or "-", arch, hybrid, lam_mono, lam_sei, seed).

def _cache_path(spec):
    t, h, arch, hybrid, lm, ls, seed = spec
    name = f"{t}_{h}_{arch}_{'hyb' if hybrid else 'net'}_lm{lm:g}_ls{ls:g}_seed{seed}"
    return CACHE_DIR / (re.sub(r"[^A-Za-z0-9._-]", "_", name) + ".json")


def load_fit(spec):
    try:
        d = json.loads(_cache_path(spec).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if d.get("config") == CONFIG else None


def run_one(spec, split, p, iso):
    """Fit one spec and write it to the cache (atomically)."""
    torch.set_num_threads(1)
    t, h, arch, hybrid, lm, ls, seed = spec
    _, pred, epochs = v1.fit_pidt(split, p, seed, arch == "lstm_attn", lm, ls, hybrid,
                                  model_cls=CausalPIDT)
    y = split["y_test"]
    if h == "-":
        run = v1.score(split["test_cycle"], y, pred, p["eps_relax_Ah"], iso)
        preds = {"cycle": split["test_cycle"].tolist(), "true_Ah": y.astype(float).tolist(),
                 "pred_Ah": pred.astype(float).tolist()}
    else:   # inner fold: only the held-out RMSE is needed for lambda selection
        run, preds = v1.metrics(y, pred), None
    run = {k: v.item() if isinstance(v, np.generic) else v for k, v in run.items()}
    run["epochs"] = epochs
    path = _cache_path(spec)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"config": CONFIG, "spec": list(spec), "run": run,
                               "preds": preds}), encoding="utf-8")
    os.replace(tmp, path)


def run_specs(specs, splits, params, isos, name):
    specs = list(dict.fromkeys(specs))        # identical fits run once
    todo = [s for s in specs if load_fit(s) is None]
    print(f"  {name}: {len(specs) - len(todo)}/{len(specs)} fits cached, {len(todo)} to run",
          flush=True)
    if not todo:
        return
    t0 = time.time()
    key = lambda s: s[0] if s[1] == "-" else (s[0], s[1])
    results = Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
        delayed(run_one)(s, splits[key(s)], params[key(s)], isos.get(s[0]) if s[1] == "-" else None)
        for s in todo)
    for done, _ in enumerate(results, 1):
        if done % PROGRESS_EVERY == 0 or done == len(todo):
            print(f"  {name}: {done}/{len(todo)} fits run, {time.time() - t0:.0f} s", flush=True)


def require(specs, stage):
    out, missing = {}, []
    for s in dict.fromkeys(specs):
        d = load_fit(s)
        if d is None:
            missing.append(s)
        else:
            out[s] = d
    if missing:
        raise SystemExit(f"{stage}: {len(missing)} fits missing from {CACHE_DIR} "
                         f"(first: {missing[0]}). Run the training step first.")
    return out


# ---------------------------------------------------------------- stages

def inner_specs(lam_pairs):
    """lam_pairs: {T: [(lam_mono, lam_sei), ...]} -> inner-fold specs for every H, seed."""
    return [(t, h, "lstm_attn", False, lm, ls, s)
            for t, pairs in lam_pairs.items() for lm, ls in pairs
            for h in CELLS if h != t for s in SEEDS]


def mono_grid():
    return {t: [(lm, 0.0) for lm in LAMBDA_GRID] for t in CELLS}


def sei_grid(lam_mono):
    return {t: [(lam_mono[t], ls) for ls in LAMBDA_GRID] for t in CELLS}


def select(fits, key_index):
    """Per outer T, the lambda (spec[key_index]) with the lowest inner RMSE, averaged
    over held-out cells and seeds. Ties go to the smaller lambda."""
    rows = [{"test_cell": s[0], "inner_cell": s[1], "lam_mono": s[4], "lam_sei": s[5],
             "seed": s[6], "inner_rmse_Ah": d["run"]["rmse_Ah"]} for s, d in fits.items()]
    df = pd.DataFrame(rows)
    lam = "lam_mono" if key_index == 4 else "lam_sei"
    mean = (df.groupby(["test_cell", lam])["inner_rmse_Ah"].mean().reset_index()
              .sort_values(["test_cell", lam]))
    best = mean.loc[mean.groupby("test_cell")["inner_rmse_Ah"].idxmin()]
    return dict(zip(best["test_cell"], best[lam])), df.assign(selected_on=lam)


def outer_specs(lam_mono=None, lam_sei=None):
    specs = {}
    for v, (arch, hybrid, which) in VARIANTS.items():
        if which and lam_mono is None:
            continue
        for t in CELLS:
            lm = lam_mono[t] if which else 0.0
            ls = lam_sei[t] if which == "mono+sei" else 0.0
            if which == "mono+sei" and lam_sei is None:
                continue
            for s in SEEDS:
                specs[(v, t, s)] = (t, "-", arch, hybrid, lm, ls, s)
    return specs


def train():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _, splits, params, isos = setup()
    t0 = time.time()

    stage_a = inner_specs(mono_grid()) + list(outer_specs().values())
    run_specs(stage_a, splits, params, isos, "stage A (lam_mono inner grid, causal ablations)")
    lam_mono, _ = select(require(inner_specs(mono_grid()), "stage A"), 4)
    print(f"[{time.time() - t0:.0f}s] lam_mono per fold: {lam_mono}", flush=True)

    run_specs(inner_specs(sei_grid(lam_mono)), splits, params, isos, "stage B (lam_sei inner grid)")
    lam_sei, _ = select(require(inner_specs(sei_grid(lam_mono)), "stage B"), 5)
    print(f"[{time.time() - t0:.0f}s] lam_sei per fold: {lam_sei}", flush=True)

    run_specs(list(outer_specs(lam_mono, lam_sei).values()), splits, params, isos,
              "stage C (outer fits with selected lambdas)")
    print(f"[{time.time() - t0:.0f}s] training done", flush=True)


# ---------------------------------------------------------------- summary

def measured_spikes(splits, params):
    return {t: v1.spikes(splits[t]["test_cycle"], splits[t]["y_test"], params[t]["eps_relax_Ah"])
            for t in CELLS}


def plot(preds, base_preds, best_base, table, path):
    ink, muted, grid = "#0b0b0b", "#52514e", "#e5e4e0"
    series = [("+L_mono+L_sei", "#2a78d6"), ("Hybrid", "#eb6834")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), dpi=150, sharey=True)
    for ax, cell in zip(axes.flat, CELLS):
        t = table[table["cell"] == cell]
        ax.plot(t["cycle"], t["capacity_Ah"], color=ink, lw=1.8, label="True")
        b = best_base[cell]
        lines = [(v, c, preds[(preds["model"] == v) & (preds["test_cell"] == cell)])
                 for v, c in series]
        lines.append(("Best baseline", "#1baf7a",
                      base_preds[(base_preds["model"] == b) & (base_preds["test_cell"] == cell)]))
        for label, color, g in lines:
            g = g.groupby("cycle")["pred_Ah"]
            mean, sd = g.mean(), g.std()
            ax.plot(mean.index, mean, color=color, lw=1.2, label=label)
            ax.fill_between(mean.index, mean - sd, mean + sd, color=color, alpha=0.15, lw=0)
        ax.set_title(f"Test cell {cell} (best baseline: {b})", loc="left", fontsize=10, color=ink)
        ax.grid(color=grid, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(muted)
        ax.tick_params(colors=muted, labelsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Cycle", fontsize=9, color=ink)
    for ax in axes[:, 0]:
        ax.set_ylabel("Capacity (Ah)", fontsize=9, color=ink)
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.1))
    fig.suptitle(f"Causal physics-informed model (v2) vs best physics_valid baseline "
                 f"(mean ± std over {len(SEEDS)} seeds)", x=0.01, ha="left", fontsize=11, color=ink)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fmt(m, s, d):
    return m.map(f"{{:.{d}f}}".format) + " ± " + s.map(f"{{:.{d}f}}".format)


def write_notes(path, params, lam_mono, lam_sei, inner_mean, comparison, meas):
    prm = "\n".join(
        f"| {t} | {params[t]['eps_relax_Ah']:.4f} | {params[t]['C0_Ah']:.3f} | {params[t]['A_Ah']:.4f} | "
        f"{params[t]['trend']['C0_Ah']:.3f} | {params[t]['trend']['A_Ah']:.4f} | "
        f"{lam_mono[t]:g} | {lam_sei[t]:g} |" for t in CELLS)
    sel = "\n".join(f"| {r.test_cell} | {r.selected_on} | {r.lam:g} | {r.inner_rmse_Ah:.4f} |"
                    for r in inner_mean.itertuples())
    label = lambda r: (f"Best baseline ({r.baseline_model})" if r.model == "Best baseline"
                       else r.model)
    cmp_lines = "\n".join(
        f"| {r.test_cell} | {label(r)} | {r.RMSE} | {r.RMSE_iso} | {r.spikes} | {meas[r.test_cell]} |"
        for r in comparison.itertuples())
    text = f"""# Physics-informed model, revision 2

Generated by `src/pidt_v2.py`; every number below comes from that run. The four
changes below were decided before any v2 result was seen.

1. **Causal network:** unidirectional LSTM ({HIDDEN} units) + {HEADS}-head self-attention
   masked to earlier steps, so every step is a one-cycle-ahead forecast and L_mono acts
   on consecutive forecasts.
2. **Hybrid trend:** C = C0 - A*sqrt(n) fitted on the training cells from cycle
   {TREND_MIN_CYCLE} onward (training cells only; never the test cell's capacity).
   L_sei keeps the full-range fit of the first run.
3. **lambda selection by nested leave-one-cell-out:** for test cell T, each remaining
   cell is held out in turn and scored after training on the other two; the lambda
   with the lowest held-out RMSE (mean over held-out cells and seeds) is chosen.
   Grid {LAMBDA_GRID}; lam_mono first, then lam_sei with lam_mono fixed; the hybrid
   reuses both.
4. **Spikes** (predicted increases > eps_relax between consecutive test cycles) are
   reported next to the measured capacity's own count.

The temperature dependence of the SEI term cannot be tested: all NASA cells were
cycled at 24 °C, so the Arrhenius factor is a constant folded into A.

## Per-fold parameters (outer training cells only) and selected lambdas

| test cell | eps_relax (Ah) | C0, L_sei (Ah) | A, L_sei (Ah) | C0, hybrid trend (Ah) | A, hybrid trend (Ah) | lam_mono | lam_sei |
|---|---|---|---|---|---|---|---|
{prm}

## Nested selection: mean held-out RMSE per lambda

| test cell | lambda | value | mean inner RMSE (Ah) |
|---|---|---|---|
{sel}

## Comparison (v2, v1 and the best physics_valid baseline per test cell)

The best baseline is chosen per test cell by test RMSE, which favours the baseline.
"v1" rows are the first run (bidirectional, overlapping-validation lambda selection).

| test cell | model | RMSE (Ah) | RMSE vs monotone trend (Ah) | spikes | measured spikes |
|---|---|---|---|---|---|
{cmp_lines}
"""
    path.write_text(text, encoding="utf-8")


def summarise():
    table, splits, params, isos = setup()
    fa = require(inner_specs(mono_grid()), "stage A")
    lam_mono, sel_m = select(fa, 4)
    fb = require(inner_specs(sei_grid(lam_mono)), "stage B")
    lam_sei, sel_s = select(fb, 5)
    outer = outer_specs(lam_mono, lam_sei)
    fits = require(outer.values(), "stage C")

    runs, preds = [], []
    for (v, t, s), spec in outer.items():
        d = fits[spec]
        runs.append({"model": v, "test_cell": t, "seed": s, "lam_mono": spec[4],
                     "lam_sei": spec[5], **d["run"]})
        preds.append(pd.DataFrame({"model": v, "test_cell": t, "seed": s, **d["preds"]}))
    runs, preds = pd.DataFrame(runs), pd.concat(preds, ignore_index=True)
    inner_runs = pd.concat([sel_m, sel_s], ignore_index=True)
    pidt = v1.aggregate(runs)

    first = pd.read_csv(RESULTS_DIR / "pidt.csv")
    first["model"] = "v1 " + first["model"]
    base_runs, base_preds = v1.baseline_comparison(table, params, isos)
    base = v1.aggregate(base_runs)
    best_base = base.loc[base.groupby("test_cell")["rmse_Ah_mean"].idxmin()]
    best = dict(zip(best_base["test_cell"], best_base["model"]))
    meas = measured_spikes(splits, params)
    comparison = pd.concat([pidt, first, best_base.assign(baseline_model=best_base["model"],
                                                          model="Best baseline")])
    comparison["measured_spikes"] = comparison["test_cell"].map(meas)
    comparison = comparison.sort_values("test_cell", kind="stable").reset_index(drop=True)

    inner_mean = (inner_runs.assign(lam=np.where(inner_runs["selected_on"] == "lam_mono",
                                                 inner_runs["lam_mono"], inner_runs["lam_sei"]))
                  .groupby(["test_cell", "selected_on", "lam"])["inner_rmse_Ah"].mean().reset_index())

    runs.to_csv(RESULTS_DIR / "pidt_v2_runs.csv", index=False)
    inner_runs.to_csv(RESULTS_DIR / "pidt_v2_inner_runs.csv", index=False)
    inner_mean.to_csv(RESULTS_DIR / "pidt_v2_lambda_selection.csv", index=False)
    pidt.to_csv(RESULTS_DIR / "pidt_v2.csv", index=False)
    preds.to_csv(RESULTS_DIR / "pidt_v2_predictions.csv", index=False, float_format="%.5f")
    pd.DataFrame([{"test_cell": t, "eps_relax_Ah": params[t]["eps_relax_Ah"],
                   "C0_sei_Ah": params[t]["C0_Ah"], "A_sei_Ah": params[t]["A_Ah"],
                   "C0_trend_Ah": params[t]["trend"]["C0_Ah"], "A_trend_Ah": params[t]["trend"]["A_Ah"],
                   "lam_mono": lam_mono[t], "lam_sei": lam_sei[t], "measured_spikes": meas[t]}
                  for t in CELLS]).to_csv(RESULTS_DIR / "pidt_v2_physics_params.csv", index=False)
    comparison.to_csv(RESULTS_DIR / "pidt_v2_vs_baseline.csv", index=False)
    plot(preds, base_preds, best, table, RESULTS_DIR / "pidt_v2_pred_vs_true.png")

    comparison["RMSE"] = _fmt(comparison.rmse_Ah_mean, comparison.rmse_Ah_std, 4)
    comparison["RMSE_iso"] = _fmt(comparison.rmse_iso_Ah_mean, comparison.rmse_iso_Ah_std, 4)
    comparison["spikes"] = _fmt(comparison.spikes_mean, comparison.spikes_std, 1)
    write_notes(RESULTS_DIR / "pidt_v2_notes.md", params, lam_mono, lam_sei, inner_mean,
                comparison, meas)

    print(f"lam_mono: {lam_mono}\nlam_sei:  {lam_sei}\n")
    order = list(VARIANTS) + list(first["model"].unique()) + ["Best baseline"]
    for metric in ["RMSE", "RMSE_iso", "spikes"]:
        tab = comparison.pivot(index="model", columns="test_cell", values=metric).reindex(order)
        if metric == "spikes":
            tab.loc["Measured capacity"] = [str(meas[c]) for c in tab.columns]
        print(f"{metric} per test cell:\n{tab.to_string()}\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarise-only", action="store_true",
                    help="skip training; build results/pidt_v2*.csv from the cache")
    if not ap.parse_args().summarise_only:
        train()
    summarise()
