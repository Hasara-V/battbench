"""Write the app's sample inputs from the NASA charge curves (run src/load_nasa.py first).

  app/samples/nasa_B0018_full_history.csv  every stored B0018 charge, with rest_before_s
  app/samples/nasa_B0005_single_charge.csv one B0005 charge (cycle SINGLE_CYCLE), no rest column

Both cells are training cells of the app's models, so predictions on them are not a test.
Values are written as stored in results/nasa_charge_curves.csv.gz.
Usage:  python app/make_samples.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUT_DIR = Path(__file__).resolve().parent / "samples"

FULL_CELL = "B0018"
SINGLE_CELL, SINGLE_CYCLE = "B0005", 80
COLUMNS = {"t_s": "time_s", "V": "voltage_V", "I": "current_A", "T_C": "temperature_C"}


def main():
    curves = pd.read_csv(RESULTS_DIR / "nasa_charge_curves.csv.gz")
    rest = pd.read_csv(RESULTS_DIR / "nasa_cycles.csv")[["cell", "cycle", "charge_rest_s"]]
    OUT_DIR.mkdir(exist_ok=True)

    full = (curves[curves["cell"] == FULL_CELL]
            .merge(rest, on=["cell", "cycle"], how="left")
            .rename(columns={**COLUMNS, "charge_rest_s": "rest_before_s"}))
    full = full[["cycle", *COLUMNS.values(), "rest_before_s"]]
    single = curves[(curves["cell"] == SINGLE_CELL) & (curves["cycle"] == SINGLE_CYCLE)]
    single = single.rename(columns=COLUMNS)[["cycle", *COLUMNS.values()]]

    for name, d in [(f"nasa_{FULL_CELL}_full_history.csv", full),
                    (f"nasa_{SINGLE_CELL}_single_charge.csv", single)]:
        d.to_csv(OUT_DIR / name, index=False)
        print(f"{name}: {d['cycle'].nunique()} charges, {len(d)} rows, "
              f"{(OUT_DIR / name).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
