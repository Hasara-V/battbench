"""Parse the NASA PCoE battery .mat files (B0005/6/7/18) into tidy tables.

One "cycle" = one discharge (where capacity is measured), paired with the most
recent charge record that precedes it. Outputs:

  results/nasa_cycles.csv            one row per (cell, cycle): capacity, charge/discharge
                                     durations and temperature summaries, rest time
                                     before the charge
  results/nasa_charge_curves.csv.gz  long table of the paired charge curves
                                     (cell, cycle, t_s, V, I, T)
  results/nasa_eol.csv               first cycle with capacity < EOL_AH per cell
                                     (censored if never reached, e.g. B0007)
  results/nasa_capacity.png          capacity vs cycle

Usage:  python src/load_nasa.py
"""
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "nasa"
RESULTS_DIR = ROOT / "results"

CELLS = ["B0005", "B0006", "B0007", "B0018"]
NOMINAL_AH = 2.0
EOL_AH = 1.40          # 70% of nominal
V_CC_END = 4.19        # measured voltage at which the CC phase is taken to end (charger target 4.2 V)
MIN_CHARGE_POINTS = 100  # shorter charge records are truncated logs (e.g. B0005-7 charge #169)


def _datevec(v):
    """MATLAB datevec [Y M D h m s.frac] -> datetime."""
    y, mo, d, h, mi, s = (float(x) for x in v)
    return datetime(int(y), int(mo), int(d), int(h), int(mi)) + timedelta(seconds=s)


def _charge_features(ch):
    """Scalar summaries of one charge record (NaN if it is truncated)."""
    d = ch["data"]
    t = np.asarray(d["Time"], float)
    v = np.asarray(d["Voltage_measured"], float)
    temp = np.asarray(d["Temperature_measured"], float)
    valid = t.size >= MIN_CHARGE_POINTS
    out = {
        "charge_start": _datevec(ch["time"]),
        "charge_valid": valid,
        "charge_duration_s": t[-1] - t[0] if valid else np.nan,
        "charge_t_cc_s": np.nan,
        "charge_T_mean_C": temp.mean() if valid else np.nan,
        "charge_T_max_C": temp.max() if valid else np.nan,
    }
    if valid:
        hit = np.flatnonzero(v >= V_CC_END)
        if hit.size:
            out["charge_t_cc_s"] = t[hit[0]] - t[0]
    return out


def load_cell(cell):
    """Return (cycles, charge_curves) DataFrames for one cell."""
    raw = loadmat(DATA_DIR / f"{cell}.mat", simplify_cells=True)[cell]["cycle"]

    rows, curves = [], []
    last_charge = None
    last_dis_end, imp_since_dis = None, False
    for rec in raw:
        if rec["type"] == "charge":
            last_charge = rec           # back-to-back charges: keep the latest
            # context of this charge: rest since the last discharge, and whether an
            # impedance test ran in between
            charge_ctx = {
                "charge_rest_s": ((_datevec(rec["time"]) - last_dis_end).total_seconds()
                                  if last_dis_end is not None else np.nan),
                "impedance_before_charge": imp_since_dis,
            }
            continue
        if rec["type"] == "impedance":
            imp_since_dis = True        # impedance data are not used otherwise
            continue
        if rec["type"] != "discharge":
            continue

        d = rec["data"]
        t = np.asarray(d["Time"], float)
        temp = np.asarray(d["Temperature_measured"], float)
        cycle = len(rows) + 1
        row = {
            "cell": cell,
            "cycle": cycle,
            "capacity_Ah": float(d["Capacity"]),
            "ambient_T_C": rec["ambient_temperature"],
            "discharge_start": _datevec(rec["time"]),
            "discharge_duration_s": t[-1] - t[0],
            "discharge_V_min": np.min(d["Voltage_measured"]),
            "discharge_T_mean_C": temp.mean(),
            "discharge_T_max_C": temp.max(),
            "discharge_T_end_C": temp[-1],
        }
        if last_charge is None:
            row["charge_valid"] = False
        else:
            row.update(_charge_features(last_charge))
            row.update(charge_ctx)
            if row["charge_valid"]:
                cd = last_charge["data"]
                ct = np.asarray(cd["Time"], float)
                curves.append(pd.DataFrame({
                    "cell": cell,
                    "cycle": cycle,
                    "t_s": (ct - ct[0]).astype(np.float32),
                    "V": np.asarray(cd["Voltage_measured"], np.float32),
                    "I": np.asarray(cd["Current_measured"], np.float32),
                    "T_C": np.asarray(cd["Temperature_measured"], np.float32),
                }))
        last_charge = None              # each charge pairs with at most one discharge
        last_dis_end = row["discharge_start"] + timedelta(seconds=float(t[-1]))
        imp_since_dis = False
        rows.append(row)

    cycles = pd.DataFrame(rows)
    cycles["soh"] = cycles["capacity_Ah"] / NOMINAL_AH
    return cycles, pd.concat(curves, ignore_index=True)


def load_all(cells=CELLS):
    parts = [load_cell(c) for c in cells]
    return (pd.concat([p[0] for p in parts], ignore_index=True),
            pd.concat([p[1] for p in parts], ignore_index=True))


def eol_table(cycles, threshold=EOL_AH):
    """First cycle below threshold per cell; censored=True if never reached."""
    out = []
    for cell, g in cycles.groupby("cell", sort=False):
        below = g.loc[g["capacity_Ah"] < threshold, "cycle"]
        out.append({
            "cell": cell,
            "n_cycles": len(g),
            "eol_cycle": int(below.iloc[0]) if len(below) else np.nan,
            "censored": below.empty,
            "capacity_min_Ah": g["capacity_Ah"].min(),
        })
    return pd.DataFrame(out)


def plot_capacity(cycles, path, threshold=EOL_AH, figsize=(7, 4.2), fonts=None):
    # Categorical slots 1-4 of the validated default palette (light mode).
    colors = dict(zip(CELLS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
    ink, muted = "#0b0b0b", "#52514e"
    # fonts overrides these sizes (figures_aimda.py passes print sizes)
    fs = {"title": 11, "label": None, "tick": 8, "legend": 8, "note": 8, **(fonts or {})}

    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    for cell, g in cycles.groupby("cell", sort=False):
        ax.plot(g["cycle"], g["capacity_Ah"], lw=1.6, color=colors.get(cell), label=cell)
        ax.annotate(cell, (g["cycle"].iloc[-1], g["capacity_Ah"].iloc[-1]),
                    xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=fs["note"], color=ink)
    ax.axhline(threshold, color=muted, lw=1, ls="--")
    ax.text(1, threshold, f"EOL {threshold:.2f} Ah", va="bottom", fontsize=fs["note"], color=muted)

    ax.set_xlabel("Cycle (discharge #)", fontsize=fs["label"], color=ink)
    ax.set_ylabel("Capacity (Ah)", fontsize=fs["label"], color=ink)
    ax.set_title("NASA PCoE cells: capacity fade", loc="left", fontsize=fs["title"], color=ink)
    ax.grid(axis="y", color="#e5e4e0", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(muted)
    ax.tick_params(colors=muted, labelsize=fs["tick"])
    ax.set_xlim(right=cycles["cycle"].max() * 1.08)
    ax.legend(frameon=False, fontsize=fs["legend"], ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    cycles, curves = load_all()
    eol = eol_table(cycles)

    cycles.to_csv(RESULTS_DIR / "nasa_cycles.csv", index=False)
    curves.to_csv(RESULTS_DIR / "nasa_charge_curves.csv.gz", index=False, float_format="%.5g")
    eol.to_csv(RESULTS_DIR / "nasa_eol.csv", index=False)
    plot_capacity(cycles, RESULTS_DIR / "nasa_capacity.png")

    print(eol.to_string(index=False))
    print(f"\n{len(cycles)} cycles, {(~cycles['charge_valid']).sum()} without a valid charge, "
          f"{len(curves)} charge-curve samples")


if __name__ == "__main__":
    main()
