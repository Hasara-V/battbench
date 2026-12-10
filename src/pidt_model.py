"""Physics-informed BiLSTM + multi-head self-attention for next-cycle capacity.

Setup matches src/baselines.py: physics_valid inputs, 30-cycle windows,
leave-one-cell-out, 5 seeds, the same validation split (training cells only) and
early stopping (on validation MSE of the last step, the next-cycle prediction),
except that training is capped at MAX_EPOCHS = 200 (baselines: 300).

The network is many-to-many: step k of a window predicts the capacity one cycle
after input step k. Only the last step is the next-cycle forecast that is scored.
The BiLSTM and attention see the whole window, so earlier steps also use later
inputs of the same window; those steps only feed the training loss.

Loss = MSE (all steps) + lam_mono * L_mono + lam_sei * L_sei, physics terms in Ah:
  L_mono  mean(relu(C[k+1] - C[k] - eps_relax)^2) over consecutive predicted steps.
          eps_relax = 95th percentile of all measured cycle-to-cycle capacity changes
          (signed) in the training cells of the fold.
  L_sei   sqrt-cycle fade-rate band. C = C0 - A*sqrt(n) is fitted to the training
          cells of the fold (pooled least squares). Per window, the predicted fade
          rate A_pred is the least-squares slope of -C_pred vs sqrt(n); it is
          penalised outside [SEI_BAND[0]*A, SEI_BAND[1]*A], relative to A.
          This stands in for an Arrhenius-scaled SEI growth law. All NASA cells
          here were cycled at 24 degC, so the Arrhenius factor is a constant folded
          into A: the temperature dependence of the SEI term CANNOT be tested with
          this data.
Hybrid: output = C0 - A*sqrt(n) (fitted per fold on the training cells only, never
on the test cell's capacity) + network residual, trained with the same loss.

lam_mono and lam_sei are chosen per fold from LAMBDA_GRID by validation RMSE of the
next-cycle prediction (mean over seeds): lam_mono first ("+L_mono"), then lam_sei
with that lam_mono fixed ("+L_mono+L_sei"); the hybrid reuses both. The test cell
is never used for fitting, scaling, early stopping or lambda selection.

Each finished fit is written to results/pidt_cache/ as it completes; a restart skips
fits already there, so the run can be stopped and resumed at any time.

Outputs: results/pidt_runs.csv, results/pidt.csv, results/pidt_predictions.csv,
         results/pidt_lambda_selection.csv, results/pidt_physics_params.csv,
         results/pidt_vs_baseline.csv, results/pidt_pred_vs_true.png,
         results/pidt_notes.md
Usage:   python src/pidt_model.py                    train (resumes from cache), then summarise
         python src/pidt_model.py --summarise-only   build the outputs from the cache only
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
from sklearn.isotonic import IsotonicRegression
from torch import nn

from baselines import BATCH, LR, PATIENCE, SEEDS, WEIGHT_DECAY, metrics, set_seed
from dataset import CELLS, LOOKBACK, PHYSICS_VALID, load_table, make_split

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "pidt_cache"   # one JSON file per finished fit

MAX_EPOCHS = 200          # cap (baselines use 300); early stopping usually ends sooner
HIDDEN = 32               # per LSTM direction; attention width = 2 * HIDDEN
HEADS = 4
EPS_PCTL = 95             # percentile of measured cycle-to-cycle changes -> eps_relax
SEI_BAND = (0.5, 2.0)     # allowed predicted fade rate, as multiples of the fitted A
LAMBDA_GRID = [0.1, 1.0, 10.0, 30.0, 100.0]
N_JOBS = 3                # parallel fits; each worker loads its own torch (memory),
                          # and runs single-threaded, so results do not depend on N_JOBS
PROGRESS_EVERY = 10       # print progress every this many finished fits

# Everything that changes a fit's result. Cached fits made with a different CONFIG
# are ignored and refitted. (The lambda grid is not part of it: each fit's own
# lambdas are in its cache key.)
CONFIG = {"max_epochs": MAX_EPOCHS, "patience": PATIENCE, "batch": BATCH, "lr": LR,
          "weight_decay": WEIGHT_DECAY, "hidden": HIDDEN, "heads": HEADS,
          "eps_pctl": EPS_PCTL, "sei_band": list(SEI_BAND), "lookback": LOOKBACK,
          "features": PHYSICS_VALID}

VARIANTS = ["BiLSTM", "BiLSTM+Attn", "+L_mono", "+L_mono+L_sei", "Hybrid"]
FEATURE_SET = "physics_valid"


# ---------------------------------------------------------------- physics params

def physics_params(table, test_cell):
    """eps_relax and the sqrt-cycle fit C0 - A*sqrt(n), from training cells only."""
    train = table[table["cell"] != test_cell]
    diffs = np.concatenate([np.diff(g["capacity_Ah"].to_numpy())
                            for _, g in train.groupby("cell")])
    slope, c0 = np.polyfit(np.sqrt(train["cycle"]), train["capacity_Ah"], 1)
    return {"test_cell": test_cell, "eps_relax_Ah": float(np.percentile(diffs, EPS_PCTL)),
            "C0_Ah": float(c0), "A_Ah": float(-slope)}


def sqrt_trend(cycles, p):
    return p["C0_Ah"] - p["A_Ah"] * np.sqrt(cycles)


# ---------------------------------------------------------------- model

class PIDT(nn.Module):
    def __init__(self, n_in, attention=True):
        super().__init__()
        self.lstm = nn.LSTM(n_in, HIDDEN, batch_first=True, bidirectional=True)
        self.attention = attention
        if attention:
            self.attn = nn.MultiheadAttention(2 * HIDDEN, HEADS, batch_first=True)
            self.norm = nn.LayerNorm(2 * HIDDEN)
        self.head = nn.Linear(2 * HIDDEN, 1)

    def forward(self, x):                     # x: (batch, time, features)
        h, _ = self.lstm(x)
        if self.attention:
            a, _ = self.attn(h, h, h, need_weights=False)
            h = self.norm(h + a)
        return self.head(h).squeeze(-1)       # (batch, time)


def physics_losses(pred_ah, sqrt_n, p):
    """(L_mono, L_sei) for predictions in Ah, shape (batch, time)."""
    rise = pred_ah[:, 1:] - pred_ah[:, :-1]
    l_mono = torch.relu(rise - p["eps_relax_Ah"]).pow(2).mean()
    s = sqrt_n - sqrt_n.mean(dim=1, keepdim=True)
    c = pred_ah - pred_ah.mean(dim=1, keepdim=True)
    a_pred = -(s * c).sum(dim=1) / s.pow(2).sum(dim=1)
    a = p["A_Ah"]
    out = torch.relu(SEI_BAND[0] * a - a_pred) + torch.relu(a_pred - SEI_BAND[1] * a)
    l_sei = (out / a).pow(2).mean()
    return l_mono, l_sei


def fit_pidt(split, p, seed, attention, lam_mono, lam_sei, hybrid, model_cls=None):
    """Train one model; return (next-cycle predictions on val and test in Ah, epochs).

    model_cls (default PIDT) and p["trend"] (default: p itself, the hybrid's
    C0/A) let src/pidt_v2.py reuse this loop; neither changes this file's runs.
    """
    torch.set_num_threads(1)
    set_seed(seed)
    model = (model_cls or PIDT)(split["X_train"].shape[2], attention)
    y_mu, y_sd = float(split["y_train"].mean()), float(split["y_train"].std())

    def tensors(name):
        X = torch.from_numpy(split[f"X_{name}"])
        Y = torch.from_numpy(split[f"Y_{name}_seq"])
        sq = torch.from_numpy(np.sqrt(split[f"{name}_cycle_seq"]).astype(np.float32))
        base = (torch.from_numpy(sqrt_trend(split[f"{name}_cycle_seq"], p.get("trend", p))
                                 .astype(np.float32))
                if hybrid else torch.zeros_like(Y))
        return X, Y, sq, base

    def predict_ah(X, base):                  # network output -> capacity in Ah
        return base + model(X) * y_sd + (0.0 if hybrid else y_mu)

    Xtr, Ytr, sqtr, btr = tensors("train")
    Xva, Yva, _, bva = tensors("val")
    Xte, _, _, bte = tensors("test")

    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, wait, epochs = np.inf, None, 0, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        for idx in torch.randperm(len(Ytr), generator=gen).split(BATCH):
            opt.zero_grad()
            pred = predict_ah(Xtr[idx], btr[idx])
            loss = ((pred - Ytr[idx]) / y_sd).pow(2).mean()
            if lam_mono or lam_sei:
                l_mono, l_sei = physics_losses(pred, sqtr[idx], p)
                loss = loss + lam_mono * l_mono + lam_sei * l_sei
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = ((predict_ah(Xva, bva)[:, -1] - Yva[:, -1]) / y_sd).pow(2).mean().item()
        epochs = epoch + 1
        if val < best:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return predict_ah(Xva, bva)[:, -1].numpy(), predict_ah(Xte, bte)[:, -1].numpy(), epochs


# ---------------------------------------------------------------- metrics

def spikes(cycles, pred, eps):
    """Predicted next-cycle increases larger than eps over consecutive test cycles."""
    order = np.argsort(cycles)
    return int((np.diff(np.asarray(pred)[order]) > eps).sum())


def monotone_trend(cycles, cap):
    return IsotonicRegression(increasing=False).fit_transform(cycles, cap)


def score(cycles, y, pred, eps, iso):
    m = metrics(y, pred)
    m["rmse_iso_Ah"] = float(np.sqrt(np.mean((pred - iso) ** 2)))
    m["spikes"] = spikes(cycles, pred, eps)
    return m


# ---------------------------------------------------------------- experiment

def _cache_path(variant, cell, seed, lam_mono, lam_sei):
    name = f"{variant}_{cell}_lm{lam_mono:g}_ls{lam_sei:g}_seed{seed}"
    return CACHE_DIR / (re.sub(r"[^A-Za-z0-9._-]", "_", name) + ".json")


def load_fit(variant, cell, seed, lam_mono, lam_sei):
    """(run, preds) from the cache, or None if missing, unreadable or made with a
    different configuration."""
    path = _cache_path(variant, cell, seed, lam_mono, lam_sei)
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if d.get("config") != CONFIG:
        return None
    return d["run"], pd.DataFrame(d["preds"])


def run_one(variant, cell, seed, lam_mono, lam_sei, split, p, iso):
    """Fit one model and write its result to the cache (atomically)."""
    torch.set_num_threads(1)
    attention = variant != "BiLSTM"
    hybrid = variant == "Hybrid"
    val_pred, pred, epochs = fit_pidt(split, p, seed, attention, lam_mono, lam_sei, hybrid)
    run = {"variant": variant, "test_cell": cell, "seed": seed, "lam_mono": lam_mono,
           "lam_sei": lam_sei, "epochs": epochs,
           "val_rmse_Ah": float(np.sqrt(np.mean((val_pred - split["y_val"]) ** 2))),
           **score(split["test_cycle"], split["y_test"], pred, p["eps_relax_Ah"], iso)}
    run = {k: v.item() if isinstance(v, np.generic) else v for k, v in run.items()}
    preds = {"variant": variant, "test_cell": cell, "seed": seed, "lam_mono": lam_mono,
             "lam_sei": lam_sei, "cycle": split["test_cycle"].tolist(),
             "true_Ah": split["y_test"].astype(float).tolist(),
             "pred_Ah": pred.astype(float).tolist()}
    path = _cache_path(variant, cell, seed, lam_mono, lam_sei)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"config": CONFIG, "run": run, "preds": preds}), encoding="utf-8")
    os.replace(tmp, path)   # a kill mid-write never leaves a half-written cache file


def _jobs(configs):
    return [(v, c, s, lm, ls) for v, c, lm, ls in configs for s in SEEDS]


def run_stage(configs, splits, params, isos, name):
    """Fit every (config, seed) not yet in the cache. configs: (variant, cell, lam_mono, lam_sei)."""
    jobs = _jobs(configs)
    todo = [j for j in jobs if load_fit(*j[:3], *j[3:]) is None]
    print(f"  {name}: {len(jobs) - len(todo)}/{len(jobs)} fits cached, {len(todo)} to run",
          flush=True)
    if not todo:
        return
    t0 = time.time()
    results = Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
        delayed(run_one)(v, c, s, lm, ls, splits[c], params[c], isos[c])
        for v, c, s, lm, ls in todo)
    for done, _ in enumerate(results, 1):
        if done % PROGRESS_EVERY == 0 or done == len(todo):
            print(f"  {name}: {done}/{len(todo)} fits run, {time.time() - t0:.0f} s", flush=True)


def collect(configs):
    """(runs, preds, missing) for all (config, seed) in a fixed order, from the cache."""
    runs, preds, missing = [], [], []
    for job in _jobs(configs):
        fit = load_fit(*job[:3], *job[3:])
        if fit is None:
            missing.append(job)
        else:
            runs.append(fit[0])
            preds.append(fit[1])
    return runs, preds, missing


def select(runs, variant, key):
    """Per cell, the grid value of `key` with the lowest mean validation RMSE."""
    r = pd.DataFrame(runs)
    r = r[r["variant"] == variant]
    sel = r.groupby(["test_cell", key])["val_rmse_Ah"].mean().reset_index()
    best = sel.loc[sel.groupby("test_cell")["val_rmse_Ah"].idxmin()]
    return dict(zip(best["test_cell"], best[key])), sel.assign(variant=variant, selected_on=key)


# Stage configs; each stage's lambdas come from the validation selection of the one before.
def stage1_configs():
    configs = [(v, c, 0.0, 0.0) for v in ["BiLSTM", "BiLSTM+Attn"] for c in CELLS]
    return configs + [("+L_mono", c, lm, 0.0) for c in CELLS for lm in LAMBDA_GRID]


def stage2_configs(lam_mono):
    return [("+L_mono+L_sei", c, lam_mono[c], ls) for c in CELLS for ls in LAMBDA_GRID]


def stage3_configs(lam_mono, lam_sei):
    return [("Hybrid", c, lam_mono[c], lam_sei[c]) for c in CELLS]


def aggregate(runs):
    cols = ["rmse_Ah", "mae_Ah", "mape_pct", "rmse_iso_Ah", "spikes", "epochs"]
    agg = runs.groupby(["model", "test_cell"], sort=False)[cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def baseline_comparison(table, params, isos):
    """Score the physics_valid baselines with the same extra metrics, per seed."""
    preds = pd.read_csv(RESULTS_DIR / "baselines_predictions.csv")
    preds = preds[preds["feature_set"] == FEATURE_SET]
    rows = []
    for (m, cell, seed), g in preds.groupby(["model", "test_cell", "seed"]):
        g = g.sort_values("cycle")
        rows.append({"model": m, "test_cell": cell, "seed": seed, "epochs": np.nan,
                     **score(g["cycle"].to_numpy(), g["true_Ah"].to_numpy(),
                             g["pred_Ah"].to_numpy(), params[cell]["eps_relax_Ah"], isos[cell])})
    return pd.DataFrame(rows), preds


def plot(pidt_preds, base_preds, best_base, table, path):
    # Categorical slots 1-3 of the validated default palette; truth in primary ink.
    ink, muted, grid = "#0b0b0b", "#52514e", "#e5e4e0"
    series = [("+L_mono+L_sei", "#2a78d6"), ("Hybrid", "#eb6834")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), dpi=150, sharey=True)
    for ax, cell in zip(axes.flat, CELLS):
        t = table[table["cell"] == cell]
        ax.plot(t["cycle"], t["capacity_Ah"], color=ink, lw=1.8, label="True")
        lines = [(v, c, pidt_preds[(pidt_preds["variant"] == v) & (pidt_preds["test_cell"] == cell)])
                 for v, c in series]
        b = best_base[cell]
        lines.append((f"Best baseline ({b})", "#1baf7a",
                      base_preds[(base_preds["model"] == b) & (base_preds["test_cell"] == cell)]))
        for label, color, g in lines:
            g = g.groupby("cycle")["pred_Ah"]
            mean, sd = g.mean(), g.std()
            ax.plot(mean.index, mean, color=color, lw=1.2,
                    label=label if not label.startswith("Best") else "Best baseline")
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
    fig.suptitle(f"Physics-informed model vs best physics_valid baseline "
                 f"(mean ± std over {len(SEEDS)} seeds)", x=0.01, ha="left", fontsize=11, color=ink)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_notes(path, params, lam_mono, lam_sei, comparison):
    prm = "\n".join(f"| {c} | {params[c]['eps_relax_Ah']:.4f} | {params[c]['C0_Ah']:.3f} | "
                    f"{params[c]['A_Ah']:.4f} | {lam_mono[c]:g} | {lam_sei[c]:g} |" for c in CELLS)
    label = lambda r: (f"Best baseline ({r.baseline_model})" if r.model == "Best baseline"
                       else r.model)
    cmp_lines = "\n".join(
        f"| {r.test_cell} | {label(r)} | {r.rmse_Ah_mean:.4f} ± {r.rmse_Ah_std:.4f} | "
        f"{r.rmse_iso_Ah_mean:.4f} ± {r.rmse_iso_Ah_std:.4f} | "
        f"{r.spikes_mean:.1f} ± {r.spikes_std:.1f} |" for r in comparison.itertuples())
    text = f"""# Physics-informed model: setup and per-fold physics parameters

Generated by `src/pidt_model.py`; every number below comes from that run.

## Physics terms

- **L_mono:** penalises predicted increases between consecutive cycles larger than
  eps_relax. eps_relax is the {EPS_PCTL}th percentile of all measured (signed)
  cycle-to-cycle capacity changes in the fold's training cells. The same eps_relax
  defines a "regeneration spike" in the metrics.
- **L_sei:** a sqrt-cycle fade-rate band. C = C0 - A*sqrt(n) is fitted (pooled least
  squares) to the fold's training cells; the predicted fade rate per window (slope of
  -C vs sqrt(n)) is penalised outside [{SEI_BAND[0]}x, {SEI_BAND[1]}x] the fitted A.
- **Temperature dependence cannot be tested.** The SEI term stands in for an
  Arrhenius-scaled growth law, but all four NASA cells were cycled at 24 °C, so the
  Arrhenius factor is a constant absorbed into A. Nothing in this data constrains or
  validates the temperature dependence.
- **Hybrid:** output = C0 - A*sqrt(n) + network residual, with C0 and A from the
  training cells of the fold only (never the test cell's measured capacity).

## Per-fold parameters (training cells only) and selected lambdas

lambda grid: {LAMBDA_GRID}; chosen by validation RMSE (training cells only),
lam_mono first, then lam_sei with lam_mono fixed.

| test cell | eps_relax (Ah) | C0 (Ah) | A (Ah) | lam_mono | lam_sei |
|---|---|---|---|---|---|
{prm}

## Comparison with the best physics_valid baseline per test cell

The "best baseline" is chosen per test cell by test RMSE, which favours the baseline.
rmse_iso is RMSE against a monotone (isotonic) trend of measured capacity; spikes =
predicted increases > eps_relax.

| test cell | model | RMSE (Ah) | RMSE vs monotone trend (Ah) | spikes |
|---|---|---|---|---|
{cmp_lines}
"""
    path.write_text(text, encoding="utf-8")


def setup():
    table = load_table()
    splits = {c: make_split(table, c, PHYSICS_VALID) for c in CELLS}
    params = {c: physics_params(table, c) for c in CELLS}
    isos = {c: monotone_trend(splits[c]["test_cycle"], splits[c]["y_test"]) for c in CELLS}
    return table, splits, params, isos


def _require(configs, stage):
    runs, preds, missing = collect(configs)
    if missing:
        raise SystemExit(f"{stage}: {len(missing)} fits missing from {CACHE_DIR} "
                         f"(first: {missing[0]}). Run the training step first.")
    return runs, preds


def train():
    """Run every stage, skipping fits already in the cache. Safe to stop and restart."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    table, splits, params, isos = setup()
    t0 = time.time()

    run_stage(stage1_configs(), splits, params, isos, "stage 1 (ablations, lam_mono grid)")
    lam_mono, _ = select(_require(stage1_configs(), "stage 1")[0], "+L_mono", "lam_mono")
    print(f"[{time.time() - t0:.0f}s] lam_mono per fold: {lam_mono}", flush=True)

    run_stage(stage2_configs(lam_mono), splits, params, isos, "stage 2 (lam_sei grid)")
    lam_sei, _ = select(_require(stage2_configs(lam_mono), "stage 2")[0], "+L_mono+L_sei", "lam_sei")
    print(f"[{time.time() - t0:.0f}s] lam_sei per fold: {lam_sei}", flush=True)

    run_stage(stage3_configs(lam_mono, lam_sei), splits, params, isos, "stage 3 (hybrid)")
    print(f"[{time.time() - t0:.0f}s] training done", flush=True)


def summarise():
    """Build results/pidt*.csv, the plot and the notes from the cache only."""
    table, splits, params, isos = setup()
    r1, p1 = _require(stage1_configs(), "stage 1")
    lam_mono, sel_mono = select(r1, "+L_mono", "lam_mono")
    r2, p2 = _require(stage2_configs(lam_mono), "stage 2")
    lam_sei, sel_sei = select(r2, "+L_mono+L_sei", "lam_sei")
    r3, p3 = _require(stage3_configs(lam_mono, lam_sei), "stage 3")

    runs = pd.DataFrame(r1 + r2 + r3)
    preds = pd.concat(p1 + p2 + p3, ignore_index=True)
    lam = {"+L_mono": (lam_mono, {c: 0.0 for c in CELLS}), "+L_mono+L_sei": (lam_mono, lam_sei)}
    keep = np.ones(len(runs), bool)
    for v, (lm, ls) in lam.items():
        is_v = runs["variant"] == v
        chosen = runs["test_cell"].map(lm).eq(runs["lam_mono"]) & runs["test_cell"].map(ls).eq(runs["lam_sei"])
        keep &= ~is_v | chosen
    runs["selected"] = keep
    final = runs[runs["selected"]].rename(columns={"variant": "model"})
    pidt = aggregate(final)

    base_runs, base_preds = baseline_comparison(table, params, isos)
    base = aggregate(base_runs)
    best_base = base.loc[base.groupby("test_cell")["rmse_Ah_mean"].idxmin()]
    best = dict(zip(best_base["test_cell"], best_base["model"]))
    comparison = pd.concat([pidt, best_base.assign(baseline_model=best_base["model"],
                                                   model="Best baseline")])
    comparison = comparison.sort_values("test_cell", kind="stable").reset_index(drop=True)

    sel_preds = preds.merge(runs[["variant", "test_cell", "seed", "lam_mono", "lam_sei", "selected"]],
                            on=["variant", "test_cell", "seed", "lam_mono", "lam_sei"])
    sel_preds = sel_preds[sel_preds["selected"]].drop(columns="selected")

    runs.to_csv(RESULTS_DIR / "pidt_runs.csv", index=False)
    pidt.to_csv(RESULTS_DIR / "pidt.csv", index=False)
    preds.to_csv(RESULTS_DIR / "pidt_predictions.csv", index=False, float_format="%.5f")
    pd.concat([sel_mono, sel_sei]).to_csv(RESULTS_DIR / "pidt_lambda_selection.csv", index=False)
    pd.DataFrame(params.values()).assign(lam_mono=lambda d: d.test_cell.map(lam_mono),
                                         lam_sei=lambda d: d.test_cell.map(lam_sei)) \
        .to_csv(RESULTS_DIR / "pidt_physics_params.csv", index=False)
    comparison.to_csv(RESULTS_DIR / "pidt_vs_baseline.csv", index=False)
    plot(sel_preds, base_preds, best, table, RESULTS_DIR / "pidt_pred_vs_true.png")
    write_notes(RESULTS_DIR / "pidt_notes.md", params, lam_mono, lam_sei, comparison)

    print(pd.DataFrame(params.values()).round(4).to_string(index=False), "\n")
    fmt = lambda m, s, d: m.map(f"{{:.{d}f}}".format) + " ± " + s.map(f"{{:.{d}f}}".format)
    comparison["RMSE"] = fmt(comparison.rmse_Ah_mean, comparison.rmse_Ah_std, 4)
    comparison["RMSE_iso"] = fmt(comparison.rmse_iso_Ah_mean, comparison.rmse_iso_Ah_std, 4)
    comparison["spikes"] = fmt(comparison.spikes_mean, comparison.spikes_std, 1)
    for metric in ["RMSE", "RMSE_iso", "spikes"]:
        print(f"{metric} per test cell:")
        print(comparison.pivot(index="model", columns="test_cell", values=metric).to_string(), "\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarise-only", action="store_true",
                    help="skip training; build results/pidt*.csv from the cache")
    if not ap.parse_args().summarise_only:
        train()
    summarise()
