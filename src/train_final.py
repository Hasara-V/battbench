"""Final fixed RF for the battbench app, plus a single-charge (window = 1) RF check.

1. Final model: the fixed RF of src/baselines.py (physics_valid inputs, LOOKBACK-cycle
   windows, same hyperparameters), trained on every window of all four NASA cells
   (no test cell; the leave-one-cell-out results stay those of src/baselines.py).
   Scaler mean/std come from all four cells, as make_split() does for training cells.
   Seed FINAL_SEED.

   Conformal half-width q: results/conformal_quantiles.csv holds q per test fold,
   calibrated for models trained on three cells. For a model trained on all four, the
   same rule (q = k-th smallest |residual|, k = ceil((n + 1)(1 - ALPHA))) is applied
   to the saved outer leave-one-cell-out residuals of the fixed RF
   (results/baselines_predictions.csv): each comes from a model that never saw that
   cell. Per seed; the bundle stores the FINAL_SEED value. Cells differ and residuals
   are autocorrelated, so 90% is a target, not a guarantee (as in section 11).

2. Single-charge RF: same RF, physics_valid inputs, window = 1, leave-one-cell-out,
   5 seeds. Window-1 targets start at cycle 3 rather than 32, so RMSE is reported on
   all window-1 targets and on the targets shared with the 30-cycle RF.

No existing results file is modified.

Outputs: models/rf_final.joblib            model + metadata bundle (see bundle keys)
         results/final_rf_conformal_q.csv  q per seed for the four-cell model
         results/rf_window1_runs.csv       one row per test cell / seed / target set
         results/rf_window1.csv            mean and std over seeds, next to the 30-cycle RF
Usage:   python src/train_final.py
"""
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor

import baselines
from conformal import ALPHA
from dataset import CELLS, FEATURE_SETS, LOOKBACK, _windows, load_table, make_split

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

FEATURE_SET = "physics_valid"
FEATURES = FEATURE_SETS[FEATURE_SET]
FINAL_SEED = 0
SEEDS = baselines.SEEDS


def make_rf(seed):
    # Same settings as baselines.fit_rf.
    return RandomForestRegressor(n_estimators=baselines.RF_TREES, min_samples_leaf=2,
                                 max_features=0.33, n_jobs=1, random_state=seed)


# ---------------------------------------------------------------- final model

def train_final(table):
    mean = table[FEATURES].mean()
    std = table[FEATURES].std().replace(0, 1.0)
    scaled = table.copy()
    scaled[FEATURES] = (table[FEATURES] - mean) / std
    X, y = [], []
    for _, g in scaled.groupby("cell", sort=False):
        Xc, yc, _, _, _ = _windows(g, FEATURES, LOOKBACK)
        X.append(Xc)
        y.append(yc)
    X = np.concatenate(X).astype(np.float32)
    y = np.concatenate(y).astype(np.float32)
    rf = make_rf(FINAL_SEED).fit(X.reshape(len(y), -1), y)
    return rf, mean, std, X, y


def conformal_q():
    """q per seed from the pooled outer leave-one-cell-out residuals of the fixed RF."""
    p = pd.read_csv(RESULTS_DIR / "baselines_predictions.csv")
    p = p[(p["feature_set"] == FEATURE_SET) & (p["model"] == "RF")]
    rows = []
    for seed, g in p.groupby("seed"):
        scores = np.sort(np.abs(g["pred_Ah"] - g["true_Ah"]).to_numpy())
        n = len(scores)
        k = math.ceil((n + 1) * (1 - ALPHA))
        rows.append({"seed": seed, "n_cal": n, "k": k, "alpha": ALPHA,
                     "q_Ah": scores[min(k, n) - 1]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- window = 1

def run_window1(cell, seed, split, shared_cycles):
    rf = make_rf(seed).fit(np.concatenate([split["X_train"], split["X_val"]]).reshape(
        -1, len(FEATURES)), np.concatenate([split["y_train"], split["y_val"]]))
    pred = rf.predict(split["X_test"].reshape(len(split["y_test"]), -1))
    y, cyc = split["y_test"], split["test_cycle"]
    out = []
    for targets, mask in [("all_window1", np.ones(len(y), bool)),
                          ("shared_with_window30", np.isin(cyc, shared_cycles))]:
        err = pred[mask] - y[mask]
        out.append({"test_cell": cell, "seed": seed, "targets": targets,
                    "n_targets": int(mask.sum()), "first_cycle": int(cyc[mask].min()),
                    "rmse_Ah": float(np.sqrt(np.mean(err ** 2))),
                    "mae_Ah": float(np.mean(np.abs(err)))})
    return out


def window1(table):
    w30 = pd.read_csv(RESULTS_DIR / "baselines_predictions.csv")
    w30 = w30[(w30["feature_set"] == FEATURE_SET) & (w30["model"] == "RF")]
    splits = {c: make_split(table, c, FEATURES, lookback=1) for c in CELLS}
    shared = {c: w30.loc[w30["test_cell"] == c, "cycle"].unique() for c in CELLS}
    out = Parallel(n_jobs=baselines.N_JOBS)(
        delayed(run_window1)(c, s, splits[c], shared[c]) for c in CELLS for s in SEEDS)
    runs = pd.DataFrame([r for o in out for r in o])

    agg = (runs.groupby(["targets", "test_cell"], sort=False)
               .agg(n_targets=("n_targets", "first"), first_cycle=("first_cycle", "first"),
                    rmse_Ah_mean=("rmse_Ah", "mean"), rmse_Ah_std=("rmse_Ah", "std"))
               .reset_index())
    # The 30-cycle RF, read from the existing leave-one-cell-out results.
    ref = pd.read_csv(RESULTS_DIR / "baselines.csv")
    ref = ref[(ref["feature_set"] == FEATURE_SET) & (ref["model"] == "RF")].set_index("test_cell")
    agg["window30_rmse_Ah_mean"] = agg["test_cell"].map(ref["rmse_Ah_mean"])
    agg["window30_rmse_Ah_std"] = agg["test_cell"].map(ref["rmse_Ah_std"])
    return runs, agg


def main():
    table = load_table()

    rf, mean, std, X, y = train_final(table)
    q = conformal_q()
    q_final = float(q.loc[q["seed"] == FINAL_SEED, "q_Ah"].iloc[0])
    fold_q = pd.read_csv(RESULTS_DIR / "conformal_quantiles.csv")
    fold_q = fold_q[(fold_q["dataset"] == "NASA") & (fold_q["model"] == "RF")]

    bundle = {
        "model": rf,
        "features": FEATURES,
        "feature_set": FEATURE_SET,
        "lookback": LOOKBACK,
        "scaler_mean": mean,                 # pd.Series indexed by feature
        "scaler_std": std,
        # Scaled training windows (n, LOOKBACK, features) and their targets (Ah).
        "X_train": X,
        "y_train": y,
        "train_cells": CELLS,
        "train_capacity_range_Ah": (float(y.min()), float(y.max())),
        "conformal_q_Ah": q_final,
        "conformal_alpha": ALPHA,
        "conformal_q_source": "outer leave-one-cell-out RF residuals, "
                              "results/final_rf_conformal_q.csv",
        "conformal_q_per_fold_Ah": fold_q[["test_cell", "seed", "q_Ah"]].to_dict("records"),
        "seed": FINAL_SEED,
        "sklearn_version": sklearn.__version__,
    }
    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / "rf_final.joblib"
    joblib.dump(bundle, path, compress=3)
    q.to_csv(RESULTS_DIR / "final_rf_conformal_q.csv", index=False)
    print(f"final RF: {len(y)} windows, {X.shape[2]} features x {LOOKBACK} cycles, "
          f"capacity {y.min():.4f}-{y.max():.4f} Ah -> {path} "
          f"({path.stat().st_size / 1e6:.1f} MB)")
    print(f"q (alpha {ALPHA}): seed {FINAL_SEED} {q_final:.4f} Ah; over seeds "
          f"{q['q_Ah'].mean():.4f} ± {q['q_Ah'].std():.4f} Ah (n = {q['n_cal'].iloc[0]}); "
          f"per-fold q {fold_q['q_Ah'].min():.4f}-{fold_q['q_Ah'].max():.4f} Ah")

    runs, agg = window1(table)
    runs.to_csv(RESULTS_DIR / "rf_window1_runs.csv", index=False)
    agg.to_csv(RESULTS_DIR / "rf_window1.csv", index=False)
    print("\nRF RMSE (Ah), mean ± std over seeds, leave-one-cell-out:")
    for _, r in agg.iterrows():
        print(f"  {r['targets']:<22} {r['test_cell']}  from cycle {r['first_cycle']:>3}  "
              f"window 1: {r['rmse_Ah_mean']:.4f} ± {r['rmse_Ah_std']:.4f}   "
              f"window 30: {r['window30_rmse_Ah_mean']:.4f} ± {r['window30_rmse_Ah_std']:.4f}")


if __name__ == "__main__":
    main()
