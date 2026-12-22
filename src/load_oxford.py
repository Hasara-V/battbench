"""Parse the Oxford Battery Degradation Dataset 1 into tidy tables.

Eight Kokam 0.74 Ah pouch cells (SLPB533459H4), cycled at 40 degC with the Artemis
urban drive cycle and characterised every 100 drive cycles. Each characterisation
point holds four records, each with t (MATLAB datenum, days), v (V), q (mAh, charge
since the record start) and T (degC, cell surface):
  C1ch / C1dc   1C constant-current charge / discharge (2.7-4.2 V)
  OCVch / OCVdc pseudo-OCV charge / discharge at C/24 (2.7-4.2 V)
There is no current channel; current is dq/dt.

One "point" = one characterisation (cell, cycle). Capacity = charge passed in the
1C discharge (C1dc). Some points were never recorded (e.g. cycles 1500, 1700, 3400,
4700, 4900 in every cell); they are listed, not filled.

Outputs: results/oxford_points.csv   one row per (cell, cycle): capacities from C1dc,
                                     OCVdc and C1ch, record durations, temperatures
         results/oxford_summary.csv  per cell: points, cycle range, missing points,
                                     capacity range
         results/oxford_capacity.png capacity vs cycle
Usage:   python src/load_oxford.py
Other scripts call load_points() for the raw curves.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "oxford" / "Oxford_Battery_Degradation_Dataset_1.mat"
RESULTS_DIR = ROOT / "results"

CELLS = [f"Cell{i}" for i in range(1, 9)]
NOMINAL_AH = 0.74
POINT_STEP = 100           # drive cycles between characterisation points
RECORDS = ["C1ch", "C1dc", "OCVch", "OCVdc"]
T_SANE_C = (30.0, 50.0)    # chamber at 40 degC; surface T outside this is a sensor fault


def load_points():
    """{(cell, cycle): {record: dict(t_s, v, q_Ah, T, start_datenum)}} for every point.
    t_s is seconds from the record start."""
    m = loadmat(DATA_PATH, squeeze_me=True, struct_as_record=False)
    out = {}
    for cell in CELLS:
        c = m[cell]
        for name in c._fieldnames:
            p = getattr(c, name)
            recs = {}
            for r in RECORDS:
                s = getattr(p, r)
                t = np.asarray(s.t, float)
                recs[r] = {"t_s": (t - t[0]) * 86400.0, "v": np.asarray(s.v, float),
                           "q_Ah": np.asarray(s.q, float) / 1000.0, "T": np.asarray(s.T, float),
                           "start_datenum": t[0], "end_datenum": t[-1]}
            out[cell, int(name[3:])] = recs
    return out


def point_table(points):
    rows = []
    for (cell, cycle), p in points.items():
        ch, dc, ocv = p["C1ch"], p["C1dc"], p["OCVdc"]
        i_ch = np.gradient(ch["q_Ah"], ch["t_s"]) * 3600.0          # A
        rows.append({
            "cell": cell, "cycle": cycle,
            "capacity_Ah": np.abs(dc["q_Ah"]).max(),
            "capacity_ocv_dc_Ah": np.abs(ocv["q_Ah"]).max(),
            "c1ch_charge_Ah": ch["q_Ah"].max(),
            "c1ch_duration_s": ch["t_s"][-1],
            "c1ch_I_median_A": np.median(i_ch),
            "c1ch_I_last60s_A": i_ch[ch["t_s"] >= ch["t_s"][-1] - 60].mean(),
            "c1ch_v_start_V": ch["v"][0], "c1ch_v_end_V": ch["v"][-1],
            "rest_dc_to_ch_s": (ch["start_datenum"] - dc["end_datenum"]) * 86400.0,
            "c1ch_T_mean_C": ch["T"].mean(), "c1ch_T_min_C": ch["T"].min(),
            "c1ch_T_valid": bool((ch["T"].min() > T_SANE_C[0]) & (ch["T"].max() < T_SANE_C[1])),
        })
    return pd.DataFrame(rows).sort_values(["cell", "cycle"]).reset_index(drop=True)


def summary(pts):
    rows = []
    for cell, g in pts.groupby("cell", sort=False):
        expected = set(range(0, g["cycle"].max() + 1, POINT_STEP))
        rows.append({
            "cell": cell, "n_points": len(g), "first_cycle": g["cycle"].min(),
            "last_cycle": g["cycle"].max(),
            "missing_cycles": " ".join(str(c) for c in sorted(expected - set(g["cycle"]))),
            "capacity_max_Ah": g["capacity_Ah"].max(), "capacity_min_Ah": g["capacity_Ah"].min(),
            "capacity_first_Ah": g["capacity_Ah"].iloc[0], "capacity_last_Ah": g["capacity_Ah"].iloc[-1],
            "capacity_min_pct_nominal": 100 * g["capacity_Ah"].min() / NOMINAL_AH,
            "n_T_invalid": int((~g["c1ch_T_valid"]).sum()),
        })
    return pd.DataFrame(rows)


def plot_capacity(pts, path, figsize=(8, 4.5), fonts=None):
    # Categorical palette slots 1-8 of the validated default palette.
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8f5bd6", "#d6457a", "#3fb6c6", "#7a7a75"]
    ink, muted, grid = "#0b0b0b", "#52514e", "#e5e4e0"
    # fonts overrides these sizes (figures_aimda.py passes print sizes)
    fs = {"title": 10, "label": 9, "tick": 8, "legend": 8, **(fonts or {})}
    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    for cell, col in zip(CELLS, colors):
        g = pts[pts["cell"] == cell]
        ax.plot(g["cycle"], g["capacity_Ah"], "-o", ms=2.5, lw=1.2, color=col, label=cell)
    ax.set_xlabel("Drive cycle", fontsize=fs["label"], color=ink)
    ax.set_ylabel("Capacity, 1C discharge (Ah)", fontsize=fs["label"], color=ink)
    ax.grid(color=grid, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(muted)
    ax.tick_params(colors=muted, labelsize=fs["tick"])
    ax.legend(frameon=False, fontsize=fs["legend"], ncol=4)
    ax.set_title("Oxford Dataset 1: capacity at each characterisation point (40 °C)",
                 loc="left", fontsize=fs["title"], color=ink)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    pts = point_table(load_points())
    summ = summary(pts)
    pts.to_csv(RESULTS_DIR / "oxford_points.csv", index=False)
    summ.to_csv(RESULTS_DIR / "oxford_summary.csv", index=False)
    plot_capacity(pts, RESULTS_DIR / "oxford_capacity.png")

    pd.set_option("display.width", 200)
    print(summ.round(4).to_string(index=False), "\n")
    print(f"total points: {len(pts)}; capacity {pts['capacity_Ah'].min():.4f}-"
          f"{pts['capacity_Ah'].max():.4f} Ah")
    print(f"C1ch: median current {pts['c1ch_I_median_A'].min():.3f}-{pts['c1ch_I_median_A'].max():.3f} A, "
          f"last-60-s current {pts['c1ch_I_last60s_A'].min():.3f}-{pts['c1ch_I_last60s_A'].max():.3f} A "
          f"(no CV phase if equal), end voltage {pts['c1ch_v_end_V'].min():.3f}-{pts['c1ch_v_end_V'].max():.3f} V")
    print(f"gap between C1dc end and C1ch start: {pts['rest_dc_to_ch_s'].min():.3f}-"
          f"{pts['rest_dc_to_ch_s'].max():.3f} s")
    print(f"C1ch with invalid temperature: "
          f"{pts.loc[~pts['c1ch_T_valid'], ['cell', 'cycle', 'c1ch_T_min_C']].to_dict('records')}")


if __name__ == "__main__":
    main()
