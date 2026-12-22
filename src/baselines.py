"""Data-driven baselines for next-cycle capacity: RF, 1D-CNN, LSTM, GRU.

Leave-one-cell-out over CELLS, SEEDS seeds each, for every feature set in
dataset.FEATURE_SETS. Neural nets train for at most MAX_EPOCHS with early stopping
on the validation windows (training cells only, see dataset.py) and keep the best
weights. The random forest has no early stopping and fits train + validation
windows (flattened). The test cell is never used for fitting, scaling or stopping.

Outputs: results/baselines_runs.csv         one row per model/feature set/cell/seed
         results/baselines.csv              mean and std over seeds
         results/baselines_predictions.csv  test predictions per seed
         results/baselines_pred_vs_true.png      (main set, physics_valid)
         results/baselines_pred_vs_true_all.png  (ablation, all inputs)
Usage:   python src/baselines.py [--sets physics_valid ...]
         Runs for sets not given are kept from the existing results files.
"""
import random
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
from torch import nn

from dataset import CELLS, FEATURE_SETS, LOOKBACK, load_table, make_split

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

SEEDS = [0, 1, 2, 3, 4]
MODELS = ["RF", "CNN", "LSTM", "GRU"]

MAX_EPOCHS = 300
PATIENCE = 30
BATCH = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN = 32
RF_TREES = 200
N_JOBS = 12          # parallel runs; each run uses one thread, so results do not
                     # depend on N_JOBS


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class CNN(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_in, 16, 3, padding=1), nn.ReLU(),
            nn.Conv1d(16, 16, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(16, 1))

    def forward(self, x):                 # x: (batch, time, features)
        return self.net(x.transpose(1, 2)).squeeze(-1)


class RNN(nn.Module):
    def __init__(self, n_in, cell):
        super().__init__()
        self.rnn = {"LSTM": nn.LSTM, "GRU": nn.GRU}[cell](n_in, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).squeeze(-1)


def fit_nn(name, split, seed):
    """Train with early stopping on validation loss; return test predictions (Ah)."""
    set_seed(seed)
    n_in = split["X_train"].shape[2]
    model = CNN(n_in) if name == "CNN" else RNN(n_in, name)
    y_mu, y_sd = split["y_train"].mean(), split["y_train"].std()
    Xtr, Xva, Xte = (torch.from_numpy(split[k]) for k in ("X_train", "X_val", "X_test"))
    ytr = torch.from_numpy((split["y_train"] - y_mu) / y_sd)
    yva = torch.from_numpy((split["y_val"] - y_mu) / y_sd)

    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    best, best_state, wait, epochs = np.inf, None, 0, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        for idx in torch.randperm(len(ytr), generator=gen).split(BATCH):
            opt.zero_grad()
            loss_fn(model(Xtr[idx]), ytr[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(Xva), yva).item()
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
        pred = model(Xte).numpy() * y_sd + y_mu
    return pred, epochs


def fit_rf(split, seed):
    X = np.concatenate([split["X_train"], split["X_val"]]).reshape(-1, LOOKBACK * split["X_train"].shape[2])
    y = np.concatenate([split["y_train"], split["y_val"]])
    rf = RandomForestRegressor(n_estimators=RF_TREES, min_samples_leaf=2, max_features=0.33,
                               n_jobs=1, random_state=seed)
    rf.fit(X, y)
    return rf.predict(split["X_test"].reshape(len(split["y_test"]), -1)), np.nan


def metrics(y, p):
    err = p - y
    return {"rmse_Ah": np.sqrt(np.mean(err ** 2)),
            "mae_Ah": np.mean(np.abs(err)),
            "mape_pct": 100 * np.mean(np.abs(err) / y)}


def summarise(runs):
    agg = (runs.groupby(["feature_set", "model", "test_cell"], sort=False)
               [["rmse_Ah", "mae_Ah", "mape_pct", "epochs"]].agg(["mean", "std"]))
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def plot_predictions(preds, true, path, feature_set="all", figsize=(10, 6.5), fonts=None):
    # Categorical slots 1-4 of the validated default palette; truth in primary ink.
    colors = dict(zip(MODELS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
    ink, muted, grid = "#0b0b0b", "#52514e", "#e5e4e0"
    # fonts overrides these sizes (figures_aimda.py passes print sizes)
    fs = {"suptitle": 11, "title": 10, "label": 9, "tick": 8, "legend": 8, **(fonts or {})}
    p = preds[preds["feature_set"] == feature_set]

    fig, axes = plt.subplots(2, 2, figsize=figsize, dpi=150, sharey=True)
    for ax, cell in zip(axes.flat, CELLS):
        t = true[true["cell"] == cell]
        ax.plot(t["cycle"], t["capacity_Ah"], color=ink, lw=1.8, label="True")
        for m in MODELS:
            g = p[(p["test_cell"] == cell) & (p["model"] == m)].groupby("cycle")["pred_Ah"]
            mean, sd = g.mean(), g.std()
            ax.plot(mean.index, mean, color=colors[m], lw=1.2, label=m)
            ax.fill_between(mean.index, mean - sd, mean + sd, color=colors[m], alpha=0.15, lw=0)
        ax.set_title(f"Test cell {cell}", loc="left", fontsize=fs["title"], color=ink)
        ax.grid(color=grid, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(muted)
        ax.tick_params(colors=muted, labelsize=fs["tick"])
    for ax in axes[1]:
        ax.set_xlabel("Cycle", fontsize=fs["label"], color=ink)
    for ax in axes[:, 0]:
        ax.set_ylabel("Capacity (Ah)", fontsize=fs["label"], color=ink)
    axes[0, 0].legend(frameon=False, fontsize=fs["legend"], ncol=5, loc="lower left", bbox_to_anchor=(0, 1.1))
    fig.suptitle(f"Next-cycle capacity, leave-one-cell-out (inputs: {feature_set}; "
                 f"mean ± std over {len(SEEDS)} seeds)", x=0.01, ha="left", fontsize=fs["suptitle"], color=ink)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_one(fs_name, cell, model, seed, split):
    torch.set_num_threads(1)
    pred, epochs = fit_rf(split, seed) if model == "RF" else fit_nn(model, split, seed)
    run = {"feature_set": fs_name, "model": model, "test_cell": cell, "seed": seed,
           "epochs": epochs, **metrics(split["y_test"], pred)}
    pred = pd.DataFrame({"feature_set": fs_name, "model": model, "test_cell": cell,
                         "seed": seed, "cycle": split["test_cycle"],
                         "true_Ah": split["y_test"], "pred_Ah": pred})
    return run, pred


def merge_previous(new, path):
    """Replace this run's feature sets in an earlier results file, keep the rest."""
    if not path.exists():
        return new
    old = pd.read_csv(path)
    old = old[~old["feature_set"].isin(new["feature_set"].unique())]
    out = pd.concat([old, new], ignore_index=True)
    order = {fs: i for i, fs in enumerate(FEATURE_SETS)}
    return out.sort_values("feature_set", key=lambda s: s.map(order), kind="stable")


def main(sets=None):
    sets = sets or list(FEATURE_SETS)
    table = load_table()
    splits = {(fs, cell): make_split(table, cell, FEATURE_SETS[fs])
              for fs in sets for cell in CELLS}
    jobs = [(fs, cell, m, seed) for (fs, cell) in splits for m in MODELS for seed in SEEDS]
    t0 = time.time()
    out = Parallel(n_jobs=N_JOBS, verbose=5)(
        delayed(run_one)(fs, cell, m, seed, splits[fs, cell]) for fs, cell, m, seed in jobs)
    print(f"{len(jobs)} runs in {time.time() - t0:.0f} s")

    runs = merge_previous(pd.DataFrame([o[0] for o in out]), RESULTS_DIR / "baselines_runs.csv")
    preds = merge_previous(pd.concat([o[1] for o in out], ignore_index=True),
                           RESULTS_DIR / "baselines_predictions.csv")
    agg = summarise(runs)
    runs.to_csv(RESULTS_DIR / "baselines_runs.csv", index=False)
    agg.to_csv(RESULTS_DIR / "baselines.csv", index=False)
    preds.to_csv(RESULTS_DIR / "baselines_predictions.csv", index=False, float_format="%.5f")
    true = table[["cell", "cycle", "capacity_Ah"]]
    plot_predictions(preds, true, RESULTS_DIR / "baselines_pred_vs_true.png", "physics_valid")
    plot_predictions(preds, true, RESULTS_DIR / "baselines_pred_vs_true_all.png", "all")

    print("\nRMSE (Ah), mean ± std over seeds:")
    agg["rmse"] = (agg["rmse_Ah_mean"].map("{:.4f}".format) + " ± "
                   + agg["rmse_Ah_std"].map("{:.4f}".format))
    print(agg.pivot(index=["feature_set", "model"], columns="test_cell", values="rmse")
             .reindex(list(FEATURE_SETS), level=0).to_string())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", choices=list(FEATURE_SETS),
                    help="feature sets to (re)run; others are kept from earlier results")
    main(ap.parse_args().sets)
