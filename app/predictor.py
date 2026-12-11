"""battbench predictor: next-cycle capacity from uploaded charge curves.

Input: one table of charge curves, columns time_s, voltage_V, current_A (charge
positive), temperature_C, cycle, and optionally rest_before_s (rest time before each
charge). Features are computed with src/features.py (imported, not copied) and
preprocessed as in src/dataset.py:
  - every cycle from the first to the last given is a row; a cycle with no charge, too
    few samples or no CC phase has no features, which are carried forward from the
    last earlier value (as in training);
  - r0_lr / dTdt_lr are r0 / dT/dt from long-rest charges only (rest_before_s >=
    features.SHORT_REST_S or unknown), carried forward over short-rest charges. Without
    rest_before_s every charge is taken as long-rest;
  - inputs are scaled with the training scaler stored in the model bundle.

Models (models/, written by src/train_final.py): the 30-cycle RF ("main") predicts from
the last LOOKBACK rows once at least LOOKBACK valid charges are available; before that
the single-charge RF ("quick estimate, less accurate") predicts from the row alone.
Both predict the capacity of the next cycle (cycle + 1), as in training. Interval =
prediction ± q, nominal 90% (split-conformal, leave-one-cell-out residuals; a target,
not a guarantee). SOH = capacity / nominal capacity.

Usage:  from predictor import predict
        result = predict("charges.csv")    # path, buffer or DataFrame
        result.table, result.warnings, result.features
"""
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import features as F  # noqa: E402
from load_nasa import MIN_CHARGE_POINTS  # noqa: E402

MODELS_DIR = ROOT / "models"
REQUIRED = ["time_s", "voltage_V", "current_A", "temperature_C", "cycle"]
REST_COL = "rest_before_s"
FEATURES = ["dt_cc_s", "ica_peak_AhV", "ica_peak_V", "r0_lr", "dTdt_lr"]
RAW = {"dt_cc_s": "dt_cc_s", "ica_peak_AhV": "ica_peak_AhV", "ica_peak_V": "ica_peak_V",
       "r0_lr": "r0_ohm", "dTdt_lr": "dTdt_max_Kmin"}
INPUTS = [f"in_{f}" for f in FEATURES]   # model inputs, carried forward
CC_CURRENT_A = 1.5        # NASA CC setpoint
CC_CURRENT_TOL_A = 0.05   # NASA per-charge median CC current is 1.490-1.516 A

REST_UNKNOWN = ("Rest time before each charge is unknown (no rest_before_s column): every "
                "charge is taken as a long rest, so the resistance (r0) and heating-rate "
                "(dT/dt) features may be biased if the cell was charged while still warm.")


@dataclass
class Result:
    table: pd.DataFrame                # one row per cycle: prediction, interval, warnings
    warnings: list = field(default_factory=list)   # apply to the whole input
    features: pd.DataFrame = None      # per-cycle: raw charge features, in_* model inputs


@lru_cache(maxsize=None)
def load_models(models_dir=MODELS_DIR):
    d = Path(models_dir)
    return {"main": joblib.load(d / "rf_final.joblib"), "quick": joblib.load(d / "rf_quick.joblib")}


def read_charges(src):
    """Validated copy of the input table; raises ValueError with a readable message."""
    df = src.copy() if isinstance(src, pd.DataFrame) else pd.read_csv(src)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing column(s): {', '.join(missing)}; required: {', '.join(REQUIRED)}")
    cols = REQUIRED + ([REST_COL] if REST_COL in df.columns else [])
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad = df[REQUIRED].isna().any(axis=1)
    if bad.all():
        raise ValueError("no row has numeric values in every required column")
    df = df.loc[~bad, cols]
    if (df["cycle"] % 1 != 0).any():
        raise ValueError("cycle must be an integer")
    df["cycle"] = df["cycle"].astype(int)
    return df


def charge_features(g, dt_window):
    """Features and input checks for one cycle's charge curve."""
    g = g.sort_values("time_s", kind="stable")
    t, v, i, temp = (g[c].to_numpy(float) for c in ("time_s", "voltage_V", "current_A", "temperature_C"))
    cc = F._cc_phase(t, v, i)
    out = dict.fromkeys(F.FEATURES, np.nan)
    out.update(n_samples=len(t), valid=False, cc_current_A=np.nan, V_max=v.max(), warnings=[])
    w = out["warnings"]
    if len(t) < MIN_CHARGE_POINTS:
        w.append(f"only {len(t)} samples (< {MIN_CHARGE_POINTS}): charge not used")
        return out
    if cc is None:
        if (i < -F.I_CC_MIN).sum() >= 3:
            w.append("charging current is negative: current_A must be positive while charging")
        else:
            w.append(f"no constant-current phase above {F.I_CC_MIN} A "
                     f"(training: {CC_CURRENT_A} A): charge not used")
        return out
    out.update(F.cycle_features((t, v, i, temp, cc), dt_window), valid=True)
    out["cc_current_A"] = np.median(i[cc])
    if abs(out["cc_current_A"] - CC_CURRENT_A) > CC_CURRENT_TOL_A:
        w.append(f"CC current {out['cc_current_A']:.2f} A is not near the {CC_CURRENT_A} A "
                 "of the training data")
    if out["V_max"] < F.DT_CC_END_V:
        w.append(f"voltage never reaches {F.DT_CC_END_V} V (max {out['V_max']:.3f} V): "
                 "dt_cc and ICA peak are undefined")
    return out


def capacity_warning(pred, q, cap_min):
    """Warning when the interval reaches below the lowest training capacity: the RF
    averages training targets, so it cannot predict below it."""
    if pred - q < cap_min:
        return (f"capacity is near or below the lowest training capacity ({cap_min:.3f} Ah); "
                "the model cannot predict below it, so the true capacity may be lower")
    return None


def build_features(df, bundle):
    """Per-cycle feature table (unscaled, carried forward) with per-cycle warnings."""
    dt_window = bundle["dt_cc_window_V"]
    rows = {cy: charge_features(g, dt_window) for cy, g in df.groupby("cycle")}
    cycles = np.arange(min(rows), max(rows) + 1)
    feats = pd.DataFrame([{"cycle": cy, **rows.get(cy, {
        "valid": False, "n_samples": 0,
        "warnings": ["no charge data for this cycle: features carried forward"]})}
        for cy in cycles])
    for c in F.FEATURES:
        if c not in feats:
            feats[c] = np.nan

    if REST_COL in df.columns:
        rest = df.groupby("cycle")[REST_COL].first()
        feats["rest_before_s"] = feats["cycle"].map(rest)
        # Unknown rest counts as not short, as in features.build_features.
        feats["short_rest"] = feats["rest_before_s"] < bundle["short_rest_s"]
    else:
        feats["rest_before_s"] = np.nan
        feats["short_rest"] = False
    for f, raw in RAW.items():
        feats[f"in_{f}"] = feats[raw].where(~feats["short_rest"]) if raw != f else feats[raw]

    # Features missing from a valid charge (short-rest r0/dT/dt are expected to be) and
    # carried forward from an earlier one.
    filled = feats[INPUTS].ffill()
    for k in feats.index[feats["valid"]]:
        miss = [f for f in FEATURES if pd.isna(feats.at[k, RAW[f]]) and pd.notna(filled.at[k, f"in_{f}"])]
        if miss:
            feats.at[k, "warnings"] = feats.at[k, "warnings"] + [
                f"could not compute {', '.join(miss)}: carried forward from an earlier charge"]
    feats[INPUTS] = filled
    return feats


def predict(src, models=None):
    models = models or load_models()
    main, quick = models["main"], models["quick"]
    df = read_charges(src)
    feats = build_features(df, main)
    warnings = [] if REST_COL in df.columns else [REST_UNKNOWN]

    x = feats[INPUTS].to_numpy(float)
    ready = np.isfinite(x).all(axis=1)
    start = int(np.argmax(ready)) if ready.any() else len(feats)
    lookback = main["lookback"]
    n_valid = np.where(np.arange(len(feats)) >= start,
                       np.cumsum(feats["valid"].to_numpy() & (np.arange(len(feats)) >= start)), 0)

    out = []
    for k, r in feats.iterrows():
        w = list(r["warnings"])
        row = {"cycle": int(r["cycle"]), "predicts_cycle": int(r["cycle"]) + 1,
               "n_valid_charges": int(n_valid[k]), "model": None}
        if k < start or not ready[k]:
            missing = [f for f in FEATURES if not np.isfinite(r[f"in_{f}"])]
            reason = ("no long-rest charge yet" if set(missing) <= {"r0_lr", "dTdt_lr"}
                      and r["short_rest"] else "no value yet")
            w.append(f"no prediction: {', '.join(missing)} unavailable ({reason})")
            out.append({**row, "warnings": w})
            continue
        b = main if n_valid[k] >= lookback else quick
        z = ((x[k - b["lookback"] + 1:k + 1] - b["scaler_mean"][FEATURES].to_numpy())
             / b["scaler_std"][FEATURES].to_numpy()).astype(np.float32)
        pred = float(b["model"].predict(z.reshape(1, -1))[0])
        q, nom, cap_min = b["conformal_q_Ah"], b["nominal_Ah"], b["train_capacity_range_Ah"][0]
        for f in FEATURES:
            lo, hi = main["feature_min"][f], main["feature_max"][f]
            if not lo <= r[f"in_{f}"] <= hi:
                w.append(f"{f} = {r[f'in_{f}']:.4g} is outside the training range {lo:.4g}-{hi:.4g}")
        cw = capacity_warning(pred, q, cap_min)
        if cw:
            w.append(cw)
        out.append({**row, "model": b["label"], "capacity_Ah": pred,
                    "lower_Ah": pred - q, "upper_Ah": pred + q,
                    "soh_pct": 100 * pred / nom, "soh_lower_pct": 100 * (pred - q) / nom,
                    "soh_upper_pct": 100 * (pred + q) / nom, "warnings": w})

    table = pd.DataFrame(out, columns=["cycle", "predicts_cycle", "model", "capacity_Ah",
                                       "lower_Ah", "upper_Ah", "soh_pct", "soh_lower_pct",
                                       "soh_upper_pct", "n_valid_charges", "warnings"])
    table["warnings"] = table["warnings"].map("; ".join)
    return Result(table=table, warnings=warnings,
                  features=feats.drop(columns="warnings"))
