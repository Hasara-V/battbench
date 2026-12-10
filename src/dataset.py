"""Sliding-window datasets for next-cycle capacity prediction (run src/features.py first).

Each sample: the input features of LOOKBACK consecutive cycles (ending at cycle c)
-> capacity at cycle c + 1. Past capacity is never an input.

Preprocessing, per cell, in cycle order:
  - every cycle in nasa_cycles.csv is kept (cycles without a valid charge have no
    features and are filled like any other gap);
  - feature NaNs are forward-filled from the last valid value in the same cell
    (no future values);
  - windows start at the first cycle where every input is defined after the fill
    (cycle 2 in all four cells: cycle 1 has no previous discharge, so no rest time,
    and no earlier value to fill from);
  - r0_lr / dTdt_lr: r0 and dTdt_max are only physically valid once the cell has
    relaxed after the previous discharge, so these take r0_ohm / dTdt_max_Kmin from
    long-rest cycles only (short_rest == False) and forward-fill from earlier
    long-rest cycles of the same cell;
  - charge_rest_s is log1p-transformed (it spans ~80 s to ~1e6 s);
  - inputs are standardised with mean/std from the training cells only.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

CELLS = ["B0005", "B0006", "B0007", "B0018"]
LOOKBACK = 30
# Validation split (training cells only): each training cell's windows, in cycle order,
# are cut into blocks of VAL_BLOCK; every VAL_EVERY-th block goes to validation (20%).
# Blocks keep validation spread over the whole life, so training still sees late-life
# (low-capacity) cycles.
VAL_BLOCK = 10
VAL_EVERY = 5

INPUTS = ["dt_cc_s", "ica_peak_AhV", "ica_peak_V", "r0_ohm", "dTdt_max_Kmin",
          "charge_rest_s", "charge_T_start_C", "short_rest"]
PHYSICS_VALID = ["dt_cc_s", "ica_peak_AhV", "ica_peak_V", "r0_lr", "dTdt_lr"]
ALL_COLUMNS = INPUTS + ["r0_lr", "dTdt_lr"]
# "physics_valid" is the main set; "all" is kept as an ablation. dt_cc_s and
# ica_peak_AhV are nearly collinear (r ~ 0.99 within cell), so each model also runs
# with only one of the pair: alongside the other "all" inputs ("*_pair"), and as the
# sole input ("*_solo").
FEATURE_SETS = {
    "physics_valid": PHYSICS_VALID,
    "all": INPUTS,
    "dt_cc_pair": [f for f in INPUTS if f != "ica_peak_AhV"],
    "ica_pair": [f for f in INPUTS if f != "dt_cc_s"],
    "dt_cc_solo": ["dt_cc_s"],
    "ica_solo": ["ica_peak_AhV"],
}


def load_table():
    """One row per (cell, cycle) with capacity and forward-filled, transformed inputs."""
    cycles = pd.read_csv(RESULTS_DIR / "nasa_cycles.csv")[["cell", "cycle", "capacity_Ah"]]
    feats = pd.read_csv(RESULTS_DIR / "nasa_features.csv").drop(columns="capacity_Ah")
    t = (cycles.merge(feats, on=["cell", "cycle"], how="left")
               .sort_values(["cell", "cycle"]).reset_index(drop=True))
    t["short_rest"] = t["short_rest"].astype(float)
    long_rest = t["short_rest"] == 0.0          # NaN (no valid charge) is not long-rest
    t["r0_lr"] = t["r0_ohm"].where(long_rest)
    t["dTdt_lr"] = t["dTdt_max_Kmin"].where(long_rest)
    t[ALL_COLUMNS] = t.groupby("cell")[ALL_COLUMNS].ffill()
    t["charge_rest_s"] = np.log1p(t["charge_rest_s"])
    return t


def _windows(g, features, lookback):
    """Windows for one cell: X (n, lookback, f), y (n,), target cycles (n,), and the
    per-step targets Y_seq / cycle_seq (n, lookback): step k of a window targets the
    capacity one cycle after input step k, so the last step equals y."""
    x = g[features].to_numpy(float)
    # Same start for every feature set, so all sets are scored on the same targets.
    first = int(np.argmax(np.isfinite(g[ALL_COLUMNS].to_numpy(float)).all(axis=1)))
    cap, cyc = g["capacity_Ah"].to_numpy(float), g["cycle"].to_numpy()
    ends = np.arange(first + lookback - 1, len(g) - 1)
    X = np.stack([x[e - lookback + 1:e + 1] for e in ends])
    Y_seq = np.stack([cap[e - lookback + 2:e + 2] for e in ends])
    C_seq = np.stack([cyc[e - lookback + 2:e + 2] for e in ends])
    return X, cap[ends + 1], cyc[ends + 1], Y_seq, C_seq


def make_split(table, test_cell, features=INPUTS, lookback=LOOKBACK):
    """Leave-one-cell-out split. Scaling stats come from the training cells only.

    Returns a dict of arrays: X_train, y_train, X_val, y_val (validation = every
    VAL_EVERY-th block of VAL_BLOCK windows of each training cell), X_test, y_test,
    the matching *_cell / *_cycle metadata, and per-step targets Y_*_seq /
    *_cycle_seq for many-to-many models.
    """
    train_rows = table[table["cell"] != test_cell]
    mean = train_rows[features].mean()
    std = train_rows[features].std().replace(0, 1.0)
    scaled = table.copy()
    scaled[features] = (table[features] - mean) / std

    parts = {"train": [], "val": [], "test": []}
    for cell, g in scaled.groupby("cell", sort=False):
        X, y, cyc, Ys, Cs = _windows(g, features, lookback)
        if cell == test_cell:
            parts["test"].append((X, y, cyc, Ys, Cs, cell))
            continue
        val = (np.arange(len(y)) // VAL_BLOCK) % VAL_EVERY == VAL_EVERY - 1
        parts["train"].append((X[~val], y[~val], cyc[~val], Ys[~val], Cs[~val], cell))
        parts["val"].append((X[val], y[val], cyc[val], Ys[val], Cs[val], cell))

    out = {"features": list(features), "scaler_mean": mean, "scaler_std": std}
    for name, items in parts.items():
        out[f"X_{name}"] = np.concatenate([p[0] for p in items]).astype(np.float32)
        out[f"y_{name}"] = np.concatenate([p[1] for p in items]).astype(np.float32)
        out[f"{name}_cycle"] = np.concatenate([p[2] for p in items])
        out[f"Y_{name}_seq"] = np.concatenate([p[3] for p in items]).astype(np.float32)
        out[f"{name}_cycle_seq"] = np.concatenate([p[4] for p in items])
        out[f"{name}_cell"] = np.concatenate([[p[5]] * len(p[1]) for p in items])
    return out


if __name__ == "__main__":
    table = load_table()
    for cell in CELLS:
        s = make_split(table, cell)
        print(f"test {cell}: train {s['X_train'].shape}, val {s['X_val'].shape}, "
              f"test {s['X_test'].shape}, test target cycles "
              f"{s['test_cycle'].min()}-{s['test_cycle'].max()}")
