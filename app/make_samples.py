"""Write the app's sample inputs from the NASA charge curves (run src/load_nasa.py first).

  app/samples/nasa_B0018_full_history.csv  every stored B0018 charge, with rest_before_s
  app/samples/nasa_B0005_single_charge.csv one B0005 charge (cycle SINGLE_CYCLE), no rest column

Both cells are training cells of the app's models, so predictions on them are not a test.
Values are written as stored in results/nasa_charge_curves.csv.gz. To keep the full
history small, each charge keeps every sample up to and including the first one after
the CC phase (all that src/features.py reads: the rest before CC, the CC phase and its
end) and every CV_EVERY-th sample after it, plus the last, unless that leaves fewer
than MIN_CHARGE_POINTS samples (the charge would count as invalid); rest_before_s is rounded to
1 s (short/long rest is split at features.SHORT_REST_S). Features are unchanged
(tests/test_predictor.py checks them against results/nasa_features.csv).
Usage:  python app/make_samples.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import features as F  # noqa: E402
from load_nasa import MIN_CHARGE_POINTS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUT_DIR = Path(__file__).resolve().parent / "samples"

FULL_CELL = "B0018"
SINGLE_CELL, SINGLE_CYCLE = "B0005", 80
CV_EVERY = 50
COLUMNS = {"t_s": "time_s", "V": "voltage_V", "I": "current_A", "T_C": "temperature_C"}


def thin_cv(g):
    """Rows of one charge: everything through the CC phase's end, then every CV_EVERY-th."""
    t, v, i = (g[c].to_numpy(float) for c in ("time_s", "voltage_V", "current_A"))
    cc = F._cc_phase(t, v, i)
    keep = np.ones(len(g), bool)
    if cc is not None:
        tail = np.arange(len(g)) > cc.stop
        keep[tail] = (np.arange(len(g))[tail] - cc.stop) % CV_EVERY == 0
        keep[-1] = True
    return g[keep] if keep.sum() >= MIN_CHARGE_POINTS else g


def main():
    curves = pd.read_csv(RESULTS_DIR / "nasa_charge_curves.csv.gz")
    rest = pd.read_csv(RESULTS_DIR / "nasa_cycles.csv")[["cell", "cycle", "charge_rest_s"]]
    OUT_DIR.mkdir(exist_ok=True)

    full = (curves[curves["cell"] == FULL_CELL]
            .merge(rest, on=["cell", "cycle"], how="left")
            .rename(columns={**COLUMNS, "charge_rest_s": "rest_before_s"}))
    full = full[["cycle", *COLUMNS.values(), "rest_before_s"]]
    full = pd.concat([thin_cv(g) for _, g in full.groupby("cycle", sort=False)])
    full["rest_before_s"] = full["rest_before_s"].round().astype("Int64")
    single = curves[(curves["cell"] == SINGLE_CELL) & (curves["cycle"] == SINGLE_CYCLE)]
    single = single.rename(columns=COLUMNS)[["cycle", *COLUMNS.values()]]

    for name, d in [(f"nasa_{FULL_CELL}_full_history.csv", full),
                    (f"nasa_{SINGLE_CELL}_single_charge.csv", single)]:
        d.to_csv(OUT_DIR / name, index=False)
        print(f"{name}: {d['cycle'].nunique()} charges, {len(d)} rows, "
              f"{(OUT_DIR / name).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
