from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import baselines
import features
import load_nasa
import load_oxford
import rul
from dataset import load_table

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUT_DIR = ROOT / "figures" / "aimda"

plt.rcParams.update({
    "font.size": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "figure.titlesize": 9,
    "savefig.dpi": 300,
})
# The plot functions set sizes per call, so the rcParams are passed on explicitly.
rc = plt.rcParams
FONTS = {"suptitle": rc["figure.titlesize"], "title": rc["axes.titlesize"],
         "label": rc["axes.labelsize"], "ylabel": rc["axes.labelsize"],
         "tick": rc["xtick.labelsize"], "legend": rc["legend.fontsize"],
         "note": rc["legend.fontsize"]}

# Short y-labels for the print grid (the full definitions are in the caption).
HI_YLABELS = {"dt_cc_s": r"$\Delta t_\mathrm{CC}$ (s)", "ica_peak_AhV": "ICA peak (Ah/V)",
              "ica_peak_V": "ICA peak V (V)", "dTdt_max_Kmin": "dT/dt max (K/min)",
              "r0_ohm": "R0 (Ω)"}


def scaled(width, original):
    """figsize of the given width with the aspect ratio of the original figsize."""
    w, h = original
    return (width, width * h / w)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cycles = pd.read_csv(RESULTS_DIR / "nasa_cycles.csv")

    load_nasa.plot_capacity(cycles, OUT_DIR / "fig1_nasa_capacity.png",
                            figsize=scaled(4.9, (7, 4.2)), fonts=FONTS)

    load_oxford.plot_capacity(pd.read_csv(RESULTS_DIR / "oxford_points.csv"),
                              OUT_DIR / "fig2_oxford_capacity.png",
                              figsize=scaled(4.6, (8, 4.5)), fonts=FONTS)

    curves = features.split_curves(pd.read_csv(RESULTS_DIR / "nasa_charge_curves.csv.gz"))
    start, _ = features.choose_dt_cc_start(cycles, curves)
    features.plot_features(pd.read_csv(RESULTS_DIR / "nasa_features.csv"),
                           (start, features.DT_CC_END_V), OUT_DIR / "fig3_health_indicators.png",
                           figsize=scaled(6.0, (9, 2.4 * len(features.FEATURES))), fonts=FONTS,
                           ylabels=HI_YLABELS, suptitle=False, wspace=0.3)

    true = load_table()[["cell", "cycle", "capacity_Ah"]]
    baselines.plot_predictions(pd.read_csv(RESULTS_DIR / "baselines_predictions.csv"), true,
                               OUT_DIR / "fig4_baseline_predictions.png", "physics_valid",
                               figsize=scaled(6.2, (10, 6.5)), fonts=FONTS)

    _, rul_curves = rul.run()
    rul.plot_cell("B0006", rul_curves, rul.load_sources(), rul.true_eol(),
                  OUT_DIR / "fig5_eol_extrapolation_B0006.png",
                  figsize=(6.2, 2.8), fonts=FONTS, suptitle=False, origin_left=(70,),
                  bottom=0.24)

    for p in sorted(OUT_DIR.glob("*.png")):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
