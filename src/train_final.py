"""Final RF models for the battbench app, plus the single-charge (window = 1) RF check.

1. Final models: the fixed RF of src/baselines.py (physics_valid inputs, same
   hyperparameters), trained on every window of all four NASA cells (no test cell; the
   leave-one-cell-out results stay those of src/baselines.py and of part 2 below):
     main  = LOOKBACK-cycle window  -> models/rf_final.joblib
     quick = single charge (window 1) -> models/rf_quick.joblib, "quick estimate, less accurate"
   Scaler mean/std come from all four cells, as make_split() does for training cells.
   Seed FINAL_SEED.

   Conformal half-width q: results/conformal_quantiles.csv holds q per test fold,
   calibrated for models trained on three cells. For a model trained on all four, the
   same rule (q = k-th smallest |residual|, k = ceil((n + 1)(1 - ALPHA))) is applied
   to that model's outer leave-one-cell-out residuals, pooled over the four cells: each
   comes from a model that never saw that cell. Main: results/baselines_predictions.csv;
   quick: the window-1 predictions of part 2 (all window-1 targets). q per seed; the
   bundle stores the mean over seeds. Cells differ and residuals are autocorrelated,
   so 90% is a target, not a guarantee (as in section 11).

2. Single-charge RF: same RF, physics_valid inputs, window = 1, leave-one-cell-out,
   5 seeds. Window-1 targets start at cycle 3 rather than 32, so RMSE is reported on
   all window-1 targets and on the targets shared with the 30-cycle RF.

No results file of another script is modified.

Outputs: models/rf_final.joblib, models/rf_quick.joblib   model + metadata bundles
         results/final_rf_conformal_q.csv  q per model and seed
         results/rf_window1_runs.csv       one row per test cell / seed / target set
         results/rf_window1.csv            mean and std over seeds, next to the 30-cycle RF
         results/rf_window1_predictions.csv  test predictions per seed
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
import features as F
from conformal import ALPHA
from dataset import CELLS, FEATURE_SETS, LOOKBACK, _windows, load_table, make_split
from load_nasa import NOMINAL_AH

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

FEATURE_SET = "physics_valid"
FEATURES = FEATURE_SETS[FEATURE_SET]
FINAL_SEED = 0
SEEDS = baselines.SEEDS
LABELS = {"main": f"{LOOKBACK}-cycle RF", "quick": "quick estimate, less accurate"}
LOOKBACKS = {"main": LOOKBACK, "quick": 1}


def make_rf(seed):
    # Same settings as baselines.fit_rf.
    return RandomForestRegressor(n_estimators=baselines.RF_TREES, min_samples_leaf=2,
                                 max_features=0.33, n_jobs=1, random_state=seed)


def dt_cc_window():
    """dt_cc window of results/nasa_features.csv: features.py's coverage rule applied to
    its saved coverage scan."""
    cov = pd.read_csv(RESULTS_DIR / "dt_cc_start_coverage.csv")
    meets = cov.groupby("start_V")["coverage"].min() >= F.DT_CC_MIN_COVERAGE
    return float(meets[meets].index.min()), F.DT_CC_END_V


# ---------------------------------------------------------------- final models

def train_final(table, lookback):
    mean = table[FEATURES].mean()
    std = table[FEATURES].std().replace(0, 1.0)
    scaled = table.copy()
    scaled[FEATURES] = (table[FEATURES] - mean) / std
    X, y, cyc, cell = [], [], [], []
    for c, g in scaled.groupby("cell", sort=False):
        Xc, yc, cc, _, _ = _windows(g, FEATURES, lookback)
        X.append(Xc)
        y.append(yc)
        cyc.append(cc)
        cell += [c] * len(yc)
    X = np.concatenate(X).astype(np.float32)
    y = np.concatenate(y).astype(np.float32)
    rf = make_rf(FINAL_SEED).fit(X.reshape(len(y), -1), y)
    return rf, mean, std, X, y, np.concatenate(cyc), np.array(cell)


def conformal_q(preds):
    """q per seed from pooled outer leave-one-cell-out residuals (true_Ah, pred_Ah)."""
    rows = []
    for seed, g in preds.groupby("seed"):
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
    pred = pd.DataFrame({"test_cell": cell, "seed": seed, "cycle": cyc,
                         "true_Ah": y, "pred_Ah": pred})
    return out, pred


def window1(table, w30):
    splits = {c: make_split(table, c, FEATURES, lookback=1) for c in CELLS}
    shared = {c: w30.loc[w30["test_cell"] == c, "cycle"].unique() for c in CELLS}
    out = Parallel(n_jobs=baselines.N_JOBS)(
        delayed(run_window1)(c, s, splits[c], shared[c]) for c in CELLS for s in SEEDS)
    runs = pd.DataFrame([r for o in out for r in o[0]])
    preds = pd.concat([o[1] for o in out], ignore_index=True)

    agg = (runs.groupby(["targets", "test_cell"], sort=False)
               .agg(n_targets=("n_targets", "first"), first_cycle=("first_cycle", "first"),
                    rmse_Ah_mean=("rmse_Ah", "mean"), rmse_Ah_std=("rmse_Ah", "std"))
               .reset_index())
    # The 30-cycle RF, read from the existing leave-one-cell-out results.
    ref = pd.read_csv(RESULTS_DIR / "baselines.csv")
    ref = ref[(ref["feature_set"] == FEATURE_SET) & (ref["model"] == "RF")].set_index("test_cell")
    agg["window30_rmse_Ah_mean"] = agg["test_cell"].map(ref["rmse_Ah_mean"])
    agg["window30_rmse_Ah_std"] = agg["test_cell"].map(ref["rmse_Ah_std"])
    return runs, agg, preds


def main():
    table = load_table()
    w30 = pd.read_csv(RESULTS_DIR / "baselines_predictions.csv")
    w30 = w30[(w30["feature_set"] == FEATURE_SET) & (w30["model"] == "RF")]

    runs, agg, w1 = window1(table, w30)
    runs.to_csv(RESULTS_DIR / "rf_window1_runs.csv", index=False)
    agg.to_csv(RESULTS_DIR / "rf_window1.csv", index=False)
    w1.to_csv(RESULTS_DIR / "rf_window1_predictions.csv", index=False, float_format="%.5f")

    q = pd.concat([conformal_q(w30).assign(model="main"), conformal_q(w1).assign(model="quick")],
                  ignore_index=True)
    q = q[["model"] + [c for c in q.columns if c != "model"]]
    q.to_csv(RESULTS_DIR / "final_rf_conformal_q.csv", index=False)
    fold_q = pd.read_csv(RESULTS_DIR / "conformal_quantiles.csv")
    fold_q = fold_q[(fold_q["dataset"] == "NASA") & (fold_q["model"] == "RF")]

    MODELS_DIR.mkdir(exist_ok=True)
    for name, lookback in LOOKBACKS.items():
        rf, mean, std, X, y, cyc, cell = train_final(table, lookback)
        qm = q[q["model"] == name]
        bundle = {
            "model": rf,
            "label": LABELS[name],
            "features": FEATURES,
            "feature_set": FEATURE_SET,
            "lookback": lookback,
            "scaler_mean": mean,             # pd.Series indexed by feature
            "scaler_std": std,
            # Unscaled per-cycle inputs of the training cells (forward-filled).
            "feature_min": table[FEATURES].min(),
            "feature_max": table[FEATURES].max(),
            # Scaled training windows (n, lookback, features), targets (Ah), and the
            # cell and target cycle of each window.
            "X_train": X,
            "y_train": y,
            "train_cell": cell,
            "train_cycle": cyc,
            "train_cells": CELLS,
            "train_capacity_range_Ah": (float(y.min()), float(y.max())),
            "nominal_Ah": NOMINAL_AH,
            "dt_cc_window_V": dt_cc_window(),
            "short_rest_s": F.SHORT_REST_S,
            "conformal_q_Ah": float(qm["q_Ah"].mean()),
            "conformal_q_std_Ah": float(qm["q_Ah"].std()),
            "conformal_alpha": ALPHA,
            "conformal_q_source": f"outer leave-one-cell-out residuals, mean over {len(qm)} "
                                  "seeds, results/final_rf_conformal_q.csv",
            "seed": FINAL_SEED,
            "sklearn_version": sklearn.__version__,
        }
        if name == "main":
            bundle["conformal_q_per_fold_Ah"] = fold_q[["test_cell", "seed", "q_Ah"]].to_dict("records")
        path = MODELS_DIR / f"rf_{'final' if name == 'main' else 'quick'}.joblib"
        joblib.dump(bundle, path, compress=3)
        print(f"{name} ({LABELS[name]}): {len(y)} windows, {X.shape[2]} features x {lookback} "
              f"cycles, capacity {y.min():.4f}-{y.max():.4f} Ah, q {bundle['conformal_q_Ah']:.4f} "
              f"± {bundle['conformal_q_std_Ah']:.4f} Ah (n = {qm['n_cal'].iloc[0]}) -> {path.name} "
              f"({path.stat().st_size / 1e6:.1f} MB)")

    print("\nRF RMSE (Ah), mean ± std over seeds, leave-one-cell-out:")
    for _, r in agg.iterrows():
        print(f"  {r['targets']:<22} {r['test_cell']}  from cycle {r['first_cycle']:>3}  "
              f"window 1: {r['rmse_Ah_mean']:.4f} ± {r['rmse_Ah_std']:.4f}   "
              f"window 30: {r['window30_rmse_Ah_mean']:.4f} ± {r['window30_rmse_Ah_std']:.4f}")


if __name__ == "__main__":
    main()
