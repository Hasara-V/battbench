"""Remaining-useful-life (RUL) forecasts from capacity estimates (design fixed before
any RUL result was seen).

For each test cell (leave-one-cell-out predictions already saved by baselines.py and
pidt_v2.py) and each prediction origin in ORIGINS:
  1. take a source's capacity estimates for cycles FIRST_CYCLE..origin only;
  2. fit C = C0 - A*sqrt(n) and C = a*exp(b*n) + c to them;
  3. extrapolate to EOL_AH; predicted EOL = first cycle > origin with C < EOL_AH,
     searched up to MAX_HORIZON (beyond that: no EOL predicted).
Sources: fixed RF (physics_valid), v2 +L_mono, v2 Causal LSTM+Attn (per seed), and
measured capacity over the same cycles ("oracle-input extrapolation", one value).
The models' estimates up to the origin use only inputs up to the origin, so no
information after the origin enters a forecast.

FIRST_CYCLE = 32 is the first cycle with a model estimate (30-cycle window starting at
cycle 2); the oracle uses the same cycles so that it differs only in its inputs.
The exponential fit is deterministic: for each b on B_GRID, a and c are solved by
linear least squares; the b with the lowest squared error is kept.

RUL error = predicted EOL - true EOL (= predicted RUL - true RUL). B0007 never reaches
EOL (censored at its last cycle, 168): a forecast is wrong if it predicts EOL at or
before cycle 168. Mean ± std over the 5 seeds; seeds that predict no EOL are counted
and left out of the error statistics.

Outputs: results/rul_runs.csv (one row per source/cell/origin/fit/seed),
         results/rul.csv (aggregated), results/rul_<cell>.png
Usage:   python src/rul.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

CELLS = ["B0005", "B0006", "B0007", "B0018"]
ORIGINS = [50, 70]
FIRST_CYCLE = 32
EOL_AH = 1.40
MAX_HORIZON = 1000
B_GRID = np.round(np.arange(-0.1, 0.1 + 1e-9, 0.0005), 4)
B_GRID = B_GRID[np.abs(B_GRID) >= 1e-4]      # b = 0 is degenerate (C = a + c)
FITS = ["sqrt", "exp"]
SOURCES = ["Measured (oracle input)", "RF (physics_valid)", "v2 +L_mono", "v2 Causal LSTM+Attn"]


# ---------------------------------------------------------------- fits

def fit_sqrt(n, c):
    slope, c0 = np.polyfit(np.sqrt(n), c, 1)
    return {"C0": c0, "A": -slope}


def fit_exp(n, c):
    best = None
    for b in B_GRID:
        X = np.column_stack([np.exp(b * n), np.ones_like(n)])
        (a, cc), res, *_ = np.linalg.lstsq(X, c, rcond=None)
        sse = float(np.sum((X @ [a, cc] - c) ** 2))
        if best is None or sse < best[0]:
            best = (sse, a, b, cc)
    return {"a": best[1], "b": best[2], "c": best[3]}


def curve(fit, params, n):
    n = np.asarray(n, float)
    if fit == "sqrt":
        return params["C0"] - params["A"] * np.sqrt(n)
    return params["a"] * np.exp(params["b"] * n) + params["c"]


def forecast(n, c, origin, fit):
    """(params, predicted EOL cycle or NaN) from estimates at cycles n <= origin."""
    keep = (n >= FIRST_CYCLE) & (n <= origin)
    params = (fit_sqrt if fit == "sqrt" else fit_exp)(n[keep].astype(float), c[keep])
    future = np.arange(origin + 1, MAX_HORIZON + 1)
    below = np.flatnonzero(curve(fit, params, future) < EOL_AH)
    return params, float(future[below[0]]) if below.size else np.nan


# ---------------------------------------------------------------- data

def load_sources():
    """{source: DataFrame(test_cell, seed, cycle, cap_Ah)}."""
    cycles = pd.read_csv(RESULTS_DIR / "nasa_cycles.csv")
    meas = cycles.rename(columns={"cell": "test_cell", "capacity_Ah": "cap_Ah"})
    meas = meas.assign(seed=-1)[["test_cell", "seed", "cycle", "cap_Ah"]]
    base = pd.read_csv(RESULTS_DIR / "baselines_predictions.csv")
    rf = base[(base.feature_set == "physics_valid") & (base.model == "RF")]
    v2 = pd.read_csv(RESULTS_DIR / "pidt_v2_predictions.csv")
    pick = lambda d: d.rename(columns={"pred_Ah": "cap_Ah"})[["test_cell", "seed", "cycle", "cap_Ah"]]
    return {"Measured (oracle input)": meas, "RF (physics_valid)": pick(rf),
            "v2 +L_mono": pick(v2[v2.model == "+L_mono"]),
            "v2 Causal LSTM+Attn": pick(v2[v2.model == "Causal LSTM+Attn"])}


def true_eol():
    eol = pd.read_csv(RESULTS_DIR / "nasa_eol.csv").set_index("cell")
    return {c: (np.nan if eol.loc[c, "censored"] else float(eol.loc[c, "eol_cycle"]),
                int(eol.loc[c, "n_cycles"])) for c in CELLS}


# ---------------------------------------------------------------- run

def run():
    sources, eol = load_sources(), true_eol()
    rows, curves = [], []
    for src, df in sources.items():
        for (cell, seed), g in df.groupby(["test_cell", "seed"]):
            g = g.sort_values("cycle")
            n, c = g["cycle"].to_numpy(), g["cap_Ah"].to_numpy(float)
            t_eol, last = eol[cell]
            for origin in ORIGINS:
                for fit in FITS:
                    params, p_eol = forecast(n, c, origin, fit)
                    censored = np.isnan(t_eol)
                    rows.append({
                        "source": src, "test_cell": cell, "origin": origin, "fit": fit,
                        "seed": seed, "true_eol": t_eol, "pred_eol": p_eol,
                        "eol_predicted": not np.isnan(p_eol),
                        "true_rul": t_eol - origin, "pred_rul": p_eol - origin,
                        "error_cycles": p_eol - t_eol,
                        # censored cell: wrong if EOL is forecast within the observed cycles
                        "false_eol": bool(censored and not np.isnan(p_eol) and p_eol <= last),
                        **{f"p_{k}": v for k, v in params.items()}})
                    grid = np.arange(FIRST_CYCLE, MAX_HORIZON + 1)
                    curves.append(pd.DataFrame({"source": src, "test_cell": cell, "origin": origin,
                                                "fit": fit, "seed": seed, "cycle": grid,
                                                "cap_Ah": curve(fit, params, grid)}))
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def aggregate(runs):
    g = runs.groupby(["source", "test_cell", "origin", "fit"], sort=False)
    agg = g.agg(true_eol=("true_eol", "first"), n_seeds=("seed", "size"),
                n_eol_predicted=("eol_predicted", "sum"), n_false_eol=("false_eol", "sum"),
                pred_eol_mean=("pred_eol", "mean"), pred_eol_std=("pred_eol", "std"),
                error_mean=("error_cycles", "mean"), error_std=("error_cycles", "std"),
                abs_error_mean=("error_cycles", lambda e: e.abs().mean()))
    return agg.reset_index()


def plot_cell(cell, runs_curves, sources, eol, path, figsize=(11, 4), fonts=None,
              suptitle=True, origin_left=(), bottom=0.12):
    """origin_left: origins whose label goes left of the line; bottom: legend margin."""
    # Categorical slots 1-3 of the validated default palette; measured in primary ink.
    colors = {"Measured (oracle input)": "#0b0b0b", "RF (physics_valid)": "#2a78d6",
              "v2 +L_mono": "#eb6834", "v2 Causal LSTM+Attn": "#1baf7a"}
    ink, muted, grid = "#0b0b0b", "#52514e", "#e5e4e0"
    # fonts overrides these sizes (figures_aimda.py passes print sizes)
    fs = {"suptitle": 10, "title": 10, "label": 9, "tick": 8, "legend": 7, "note": 7, **(fonts or {})}
    meas = sources["Measured (oracle input)"]
    meas = meas[meas.test_cell == cell]
    t_eol, last = eol[cell]
    xmax = max(last, t_eol if not np.isnan(t_eol) else 0) + 60

    fig, axes = plt.subplots(1, len(ORIGINS), figsize=figsize, dpi=150, sharey=True)
    for ax, origin in zip(axes, ORIGINS):
        ax.plot(meas["cycle"], meas["cap_Ah"], color="#b4b2ac", lw=1.6,
                label="Measured capacity" if origin == ORIGINS[0] else None)
        for src in SOURCES:
            for fit, ls in [("sqrt", "-"), ("exp", "--")]:
                cv = runs_curves[(runs_curves.source == src) & (runs_curves.test_cell == cell)
                                 & (runs_curves.origin == origin) & (runs_curves.fit == fit)]
                m = cv.groupby("cycle")["cap_Ah"].mean()
                m = m[m.index <= xmax]
                ax.plot(m.index, m.values, color=colors[src], lw=1.1, ls=ls,
                        label=f"{src}, {fit}" if origin == ORIGINS[0] else None)
        ax.axhline(EOL_AH, color=muted, lw=0.9, ls=":")
        ax.axvline(origin, color=muted, lw=0.9)
        if origin in origin_left:
            ax.text(origin, 2.02, f"origin {origin} ", fontsize=fs["note"], color=muted,
                    va="top", ha="right")
        else:
            ax.text(origin, 2.02, f" origin {origin}", fontsize=fs["note"], color=muted, va="top")
        if not np.isnan(t_eol):
            ax.axvline(t_eol, color=ink, lw=0.9, ls=":")
            ax.text(t_eol, 2.02, f" true EOL {t_eol:.0f}", fontsize=fs["note"], color=ink, va="top")
        else:
            ax.text(last, 2.02, f" censored at {last}", fontsize=fs["note"], color=ink, va="top")
        ax.set_xlim(0, xmax)
        ax.set_ylim(1.0, 2.05)
        ax.set_title(f"{cell}, forecast from cycle {origin}", loc="left", fontsize=fs["title"], color=ink)
        ax.set_xlabel("Cycle", fontsize=fs["label"], color=ink)
        ax.grid(color=grid, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(muted)
        ax.tick_params(colors=muted, labelsize=fs["tick"])
    axes[0].set_ylabel("Capacity (Ah)", fontsize=fs["label"], color=ink)
    fig.legend(frameon=False, fontsize=fs["legend"], ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    if suptitle:
        fig.suptitle(f"{cell}: capacity extrapolated to {EOL_AH} Ah (solid = sqrt fit, dashed = "
                     f"exponential; model curves are means over seeds)", x=0.01, ha="left",
                     fontsize=fs["suptitle"], color=ink)
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    runs, curves = run()
    agg = aggregate(runs)
    runs.to_csv(RESULTS_DIR / "rul_runs.csv", index=False)
    agg.to_csv(RESULTS_DIR / "rul.csv", index=False)
    sources, eol = load_sources(), true_eol()
    for cell in CELLS:
        plot_cell(cell, curves, sources, eol, RESULTS_DIR / f"rul_{cell}.png")

    a = agg.copy()
    a["error"] = np.where(a.n_eol_predicted == 0, "no EOL",
                          a.error_mean.round(1).astype(str) + " ± " + a.error_std.round(1).fillna(0).astype(str)
                          + np.where(a.n_eol_predicted < a.n_seeds,
                                     " (" + a.n_eol_predicted.astype(str) + "/" + a.n_seeds.astype(str) + ")", ""))
    for cell in CELLS:
        sub = a[a.test_cell == cell]
        t = sub.true_eol.iloc[0]
        print(f"{cell} (true EOL {'censored' if np.isnan(t) else int(t)}):")
        if np.isnan(t):
            pred = np.where(sub.n_eol_predicted == 0, "no EOL predicted",
                            "mean pred " + sub.pred_eol_mean.round(0).astype(str))
            sub = sub.assign(error=sub.n_false_eol.astype(str) + "/" + sub.n_seeds.astype(str)
                             + " false EOL, " + pred)
        print(sub.pivot(index="source", columns=["origin", "fit"], values="error")
                 .reindex(SOURCES).to_string(), "\n")


if __name__ == "__main__":
    main()
