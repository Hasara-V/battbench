"""Stage 6: 2-RC equivalent-circuit model + adaptive EKF (AEKF) observer.

ECM:  V = OCV(SOC) - I*R0 - U1 - U2,   dU_i/dt = -U_i/tau_i + I/C_i,  tau_i = R_i*C_i
      I > 0 = discharge. SOC dynamics: dSOC/dt = -I / (3600 * Q_Ah).

Parameter identification (training cells of each leave-one-cell-out fold only).
  NASA cycles have no pulse or low-rate OCV tests: each discharge is one 2 A
  constant-current step sampled every ~9-19 s, each charge a 1.5 A CC phase then CV.
  1. OCV-SOC, from the charge preceding each discharge and the discharge itself:
     SOC_charge = Ah charged / total Ah of that charge (CC phase used), SOC_discharge =
     1 - Ah discharged / that cycle's measured capacity. Where both exist at the same
     SOC, OCV = (I_d*V_charge + I_c*V_discharge) / (I_c + I_d), which cancels the
     overpotential if it is linear in current. Above the SOC where the CC charge ends,
     OCV = V_discharge + I_d*R_ss, with R_ss the median (V_c - V_d)/(I_c + I_d) of the
     overlap. Median over training cycles on a fixed SOC grid, made non-decreasing.
  2. ECM parameters: for every IDENT_EVERY-th training cycle, (R0, R1, tau1, R2, tau2)
     are fitted by least squares to the whole discharge voltage curve (rest, load-on,
     CC, load-off rest), simulating the model with the measured current, Coulomb-counted
     SOC and the fold's OCV table. C_i = tau_i / R_i. The fold's parameters are the
     medians. With ~9-19 s sampling, R0 includes polarisation faster than one sample
     interval, so it is not the pure ohmic resistance.
  A first method (R0 from the load-off jump, R1/R2 from the relaxation tail at the end
  of discharge, OCV = V + I*R0 + U1 + U2) was rejected: the end-of-discharge relaxation
  happens at the knee of the curve, gave R0 = 0.22-0.25 Ohm (impedance Re: 0.04-0.08
  Ohm) and an OCV of 4.70-4.78 V at full charge, above the ~4.19 V rest voltage, which
  is physically impossible.
  The four cells use different discharge cut-off voltages, so SOC = 0 does not mean the
  same voltage in every cell.

AEKF: state x = [SOC, U1, U2, R0], R0 a random walk. Innovation-based adaptation
  (moving window of WINDOW innovations): R = max(C_v - H P- H^T, R_MIN),
  Q = Q_FLOOR + K C_v K^T. Per cell, cycles run in order; R0 and its variance carry
  over between cycles; each cycle starts from SOC = OCV^-1(rest voltage), U1 = U2 = 0,
  and uses the previous cycle's measured capacity (nominal for the first cycle), which
  a battery management system would know. With constant-current discharges, R0 is only
  observable at the two current steps of each cycle.

Validation:
  - SOC vs Coulomb counting with the cycle's own measured capacity. This reference is
    an integration of the same current measurement, not an independent ground truth.
  - AEKF R0 (end of each discharge) vs Re and Re + Rct from NASA's impedance record
    nearest in time; Pearson and Spearman per cell, over all cycles and over cycles with
    an impedance record within MAX_IMP_GAP_H (early cycles have none nearby). Both drift
    with ageing, so the correlation with cycle number is reported too.

Simulated-load demo (clearly simulated): WLTP speed -> simple vehicle model -> battery
  power -> current of one 18650 cell (scaled so the peak discharge current is 2C).
  Ground truth comes from the same 2-RC model with a +30% R0 and measurement noise; the
  AEKF starts with a wrong SOC and the un-aged R0. It only checks that the filter
  converges on a dynamic load, under the model's own assumptions. 5 noise seeds.

Timing: wall-clock time per filter step in Python/NumPy on this PC. Nothing was run on
  a microcontroller; timing and memory on embedded hardware are untested.
Bandwidth: bytes of raw per-sample charge telemetry vs bytes of the per-charge feature
  vector, from the actual sample counts. No compression or protocol overhead is
  modelled, and on-device feature extraction is untested.

Outputs: results/ekf.csv (per cell and cycle), results/ekf_summary.csv,
         results/ekf_params.csv, results/ekf_ocv.csv, results/ekf_wltp.csv,
         results/ekf_timing.csv, results/ekf_bandwidth.csv,
         results/ekf_r0_vs_impedance.png, results/ekf_soc_example.png,
         results/ekf_wltp_demo_SIMULATED.png
Usage:   python src/ekf_observer.py
"""
import platform
import time
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import least_squares
from scipy.stats import pearsonr, spearmanr
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "nasa"
WLTP_CSV = ROOT / "data" / "wltp" / "WLTP.csv"
RESULTS_DIR = ROOT / "results"

CELLS = ["B0005", "B0006", "B0007", "B0018"]
NOMINAL_AH = 2.0
SEEDS = [0, 1, 2, 3, 4]

# identification
I_ON = 1.0                     # A; |I| above this = load on (discharge) / CC (charge, 1.4 A)
I_CC_MIN = 1.4                 # A; charge CC phase, as in features.py
IDENT_EVERY = 5                # fit the ECM on every 5th training cycle
THETA0 = [0.08, 0.03, 30.0, 0.05, 600.0]          # R0, R1, tau1, R2, tau2
THETA_LO = [0.005, 0.0, 5.0, 0.0, 200.0]
THETA_HI = [0.5, 0.5, 200.0, 0.5, 5000.0]
SOC_GRID = np.linspace(0.0, 1.0, 101)

# AEKF
P0 = np.diag([0.05 ** 2, 0.01 ** 2, 0.01 ** 2, 0.01 ** 2])
Q_FLOOR = np.diag([1e-8, 1e-7, 1e-7, 1e-9])
R_INIT = 0.005 ** 2            # V^2
R_MIN = 0.001 ** 2             # V^2
WINDOW = 15                    # innovations in the adaptation window
P_R0_MIN = 0.002 ** 2          # floor on R0 variance when carried to the next cycle

# WLTP vehicle model (simulated demo)
VEH = {"mass_kg": 1600.0, "cd": 0.29, "area_m2": 2.3, "crr": 0.010, "rho": 1.2, "g": 9.81,
       "eta_drive": 0.90, "regen_frac": 0.6}
CELL_V_NOM = 3.7
PEAK_C_RATE = 2.0              # scale: peak discharge current = 2C of a 2.0 Ah cell
SIM = {"r0_scale": 1.3, "q_ah": 1.8, "soc0": 0.95, "soc0_guess": 0.75, "sigma_v": 0.005,
       "sigma_i": 0.01, "max_reps": 8, "soc_stop": 0.15}
CONVERGED_SOC_ERR = 0.02
MAX_IMP_GAP_H = 24.0           # correlations also reported for impedance records within this

# bandwidth: NASA charge records carry 6 channels per sample
RAW_CHANNELS = ["Voltage_measured", "Current_measured", "Temperature_measured",
                "Current_charge", "Voltage_charge", "Time"]
FEATURE_VECTOR = ["dt_cc_s", "ica_peak_AhV", "ica_peak_V", "r0_lr", "dTdt_lr",
                  "charge_rest_s", "charge_T_start_C", "cycle"]
BYTES_FLOAT32, BYTES_FLOAT64 = 4, 8


# ---------------------------------------------------------------- data

def _datevec(v):
    y, mo, d, h, mi, s = (float(x) for x in v)
    return datetime(int(y), int(mo), int(d), int(h), int(mi)) + timedelta(seconds=s)


def load_cell(cell):
    """Discharge records (cycle numbering as in load_nasa.py) and impedance records."""
    raw = loadmat(DATA_DIR / f"{cell}.mat", simplify_cells=True)[cell]["cycle"]
    dis, imp = [], []
    for rec in raw:
        d = rec["data"]
        if rec["type"] == "discharge":
            dis.append({"cycle": len(dis) + 1, "start": _datevec(rec["time"]),
                        "t": np.asarray(d["Time"], float),
                        "I": -np.asarray(d["Current_measured"], float),   # + = discharge
                        "V": np.asarray(d["Voltage_measured"], float),
                        "capacity": float(d["Capacity"])})
        elif rec["type"] == "impedance":
            imp.append({"time": _datevec(rec["time"]), "Re": float(np.real(d["Re"])),
                        "Rct": float(np.real(d["Rct"]))})
    return dis, pd.DataFrame(imp)


# ---------------------------------------------------------------- identification

def _ah(t, I):
    return np.concatenate([[0.0], np.cumsum(0.5 * (I[1:] + I[:-1]) * np.diff(t))]) / 3600.0


def _on_grid(soc, v):
    """v(soc) on SOC_GRID inside the covered SOC range, NaN outside."""
    order = np.argsort(soc)
    soc, v = soc[order], v[order]
    row = np.full(SOC_GRID.size, np.nan)
    ok = (SOC_GRID >= soc.min()) & (SOC_GRID <= soc.max())
    row[ok] = np.interp(SOC_GRID[ok], soc, v)
    return row


def ocv_cycle(d, charge):
    """OCV on SOC_GRID from one charge/discharge pair (see module docstring), or None."""
    I, t, V = d["I"], d["t"], d["V"]
    load = I > I_ON
    if charge is None or load.sum() < 10:
        return None
    soc_d = 1.0 - _ah(t, I) / d["capacity"]
    v_d, i_d = _on_grid(soc_d[load], V[load]), float(np.median(I[load]))
    tc, ic, vc = (charge[k].to_numpy(float) for k in ("t_s", "I", "V"))
    ah_c = _ah(tc, np.clip(ic, 0, None))
    cc = ic > I_CC_MIN
    if cc.sum() < 10 or ah_c[-1] <= 0:
        return None
    v_c, i_c = _on_grid(ah_c[cc] / ah_c[-1], vc[cc]), float(np.median(ic[cc]))
    both = np.isfinite(v_c) & np.isfinite(v_d)
    if both.sum() < 5:
        return None
    r_ss = float(np.median((v_c[both] - v_d[both]) / (i_c + i_d)))
    ocv = v_d + i_d * r_ss
    ocv[both] = (i_d * v_c[both] + i_c * v_d[both]) / (i_c + i_d)
    return ocv


def simulate_v(t, I, soc, ocv, th):
    """Terminal voltage of the 2-RC model for current I (piecewise constant per interval)."""
    r0, r1, tau1, r2, tau2 = th
    u1 = u2 = 0.0
    v = np.empty_like(t)
    v[0] = np.interp(soc[0], SOC_GRID, ocv) - I[0] * r0
    for k in range(1, len(t)):
        dt = t[k] - t[k - 1]
        a1, a2 = np.exp(-dt / tau1), np.exp(-dt / tau2)
        u1 = a1 * u1 + r1 * (1 - a1) * I[k - 1]
        u2 = a2 * u2 + r2 * (1 - a2) * I[k - 1]
        v[k] = np.interp(soc[k], SOC_GRID, ocv) - u1 - u2 - I[k] * r0
    return v


def fit_ecm(d, ocv):
    """(R0, R1, tau1, R2, tau2) fitted to one whole discharge voltage curve."""
    t, I, V = d["t"], d["I"], d["V"]
    soc = np.clip(1.0 - _ah(t, I) / d["capacity"], 0, 1)
    res = least_squares(lambda th: simulate_v(t, I, soc, ocv, th) - V, THETA0,
                        bounds=(THETA_LO, THETA_HI))
    r0, r1, tau1, r2, tau2 = res.x
    return {"R0": r0, "R1": r1, "C1": tau1 / max(r1, 1e-9), "R2": r2, "C2": tau2 / max(r2, 1e-9),
            "tau1": tau1, "tau2": tau2, "fit_rmse_V": float(np.sqrt(np.mean(res.fun ** 2)))}


def build_fold(dis_by_cell, charges, train_cells):
    """OCV table and median ECM parameters from the training cells only."""
    curves = [o for c in train_cells for d in dis_by_cell[c]
              if (o := ocv_cycle(d, charges.get((c, d["cycle"])))) is not None]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # SOC points no cycle covers
        med = np.nanmedian(np.vstack(curves), axis=0)
    good = np.isfinite(med)
    med = np.interp(SOC_GRID, SOC_GRID[good], med[good])          # flat beyond data
    ocv = IsotonicRegression(increasing=True).fit_transform(SOC_GRID, med)
    ocv = ocv + 1e-6 * np.arange(ocv.size)                       # strictly increasing
    fits = [fit_ecm(d, ocv) for c in train_cells for d in dis_by_cell[c][::IDENT_EVERY]]
    df = pd.DataFrame(fits)
    params = {k: float(df[k].median()) for k in ["R0", "R1", "C1", "R2", "C2", "tau1", "tau2"]}
    params["fit_rmse_V_median"] = float(df["fit_rmse_V"].median())
    rest_v = np.median([d["V"][0] for c in train_cells for d in dis_by_cell[c]])
    return params, ocv, {"n_ocv_cycles": len(curves), "n_fit_cycles": len(df),
                         "ocv_at_soc1_V": float(ocv[-1]), "rest_v_before_discharge_V": float(rest_v)}


# ---------------------------------------------------------------- AEKF

class AEKF:
    def __init__(self, ocv, params, q_ah, x0, P0_=P0):
        self.ocv, self.docv = ocv, np.gradient(ocv, SOC_GRID)
        self.p, self.q_ah = params, q_ah
        self.x, self.P = np.array(x0, float), P0_.copy()
        self.Q, self.R = Q_FLOOR.copy(), R_INIT
        self.innov = []

    def ocv_of(self, soc):
        return np.interp(soc, SOC_GRID, self.ocv), np.interp(soc, SOC_GRID, self.docv)

    def step(self, I_prev, I, V, dt):
        p = self.p
        a1, a2 = np.exp(-dt / p["tau1"]), np.exp(-dt / p["tau2"])
        # predict (current held at I_prev over the interval)
        F = np.diag([1.0, a1, a2, 1.0])
        x = self.x.copy()
        x[0] -= I_prev * dt / (3600.0 * self.q_ah)
        x[1] = a1 * x[1] + p["R1"] * (1 - a1) * I_prev
        x[2] = a2 * x[2] + p["R2"] * (1 - a2) * I_prev
        P = F @ self.P @ F.T + self.Q
        # update
        ocv, docv = self.ocv_of(x[0])
        H = np.array([docv, -1.0, -1.0, -I])
        e = V - (ocv - x[1] - x[2] - I * x[3])
        s = H @ P @ H + self.R
        K = P @ H / s
        self.x = x + K * e
        self.x[0] = min(max(self.x[0], 0.0), 1.0)
        self.P = (np.eye(4) - np.outer(K, H)) @ P
        # innovation-based adaptation
        self.innov.append(e)
        if len(self.innov) > WINDOW:
            self.innov.pop(0)
        cv = float(np.mean(np.square(self.innov)))
        self.R = max(cv - H @ P @ H, R_MIN)
        self.Q = Q_FLOOR + cv * np.outer(K, K)
        return self.x, e


def soc_from_ocv(ocv, v):
    return float(np.interp(v, ocv, SOC_GRID))


def run_cell(cell, dis, ocv, params):
    """AEKF over every discharge of one cell; per-cycle rows and step count/time."""
    rows, traces = [], {}
    r0, p_r0 = params["R0"], P0[3, 3]
    q_prev, n_steps, t_total = NOMINAL_AH, 0, 0.0
    for d in dis:
        t, I, V = d["t"], d["I"], d["V"]
        P_init = P0.copy()
        P_init[3, 3] = max(p_r0, P_R0_MIN)
        f = AEKF(ocv, params, q_prev, [soc_from_ocv(ocv, V[0]), 0.0, 0.0, r0], P_init)
        soc_est = np.empty(len(t))
        soc_est[0] = f.x[0]
        innov = []
        t0 = time.perf_counter()
        for k in range(1, len(t)):
            x, e = f.step(I[k - 1], I[k], V[k], t[k] - t[k - 1])
            soc_est[k] = x[0]
            innov.append(e)
        t_total += time.perf_counter() - t0
        n_steps += len(t) - 1
        ah = np.concatenate([[0.0], np.cumsum(0.5 * (I[1:] + I[:-1]) * np.diff(t))]) / 3600.0
        soc_ref = 1.0 - ah / d["capacity"]
        err = soc_est - soc_ref
        r0, p_r0 = float(f.x[3]), float(f.P[3, 3])
        rows.append({"cell": cell, "cycle": d["cycle"], "start": d["start"],
                     "capacity_Ah": d["capacity"], "q_used_Ah": q_prev,
                     "soc_rmse": float(np.sqrt(np.mean(err ** 2))),
                     "soc_max_abs_err": float(np.max(np.abs(err))),
                     "soc_end_err": float(err[-1]),
                     "v_rmse_V": float(np.sqrt(np.mean(np.square(innov)))),
                     "r0_aekf_ohm": r0})
        traces[d["cycle"]] = (t, soc_est, soc_ref)
        q_prev = d["capacity"]
    return pd.DataFrame(rows), traces, n_steps, t_total


def match_impedance(rows, imp):
    """Re and Rct of the impedance record nearest in time to each discharge start."""
    it = imp["time"].to_numpy(dtype="datetime64[ns]")
    st = pd.to_datetime(rows["start"]).to_numpy(dtype="datetime64[ns]")
    idx = np.abs(st[:, None] - it[None, :]).argmin(axis=1)
    gap = np.abs(st - it[idx]) / np.timedelta64(1, "h")
    return rows.assign(Re_ohm=imp["Re"].to_numpy()[idx], Rct_ohm=imp["Rct"].to_numpy()[idx],
                       Re_plus_Rct_ohm=(imp["Re"] + imp["Rct"]).to_numpy()[idx], imp_gap_h=gap)


# ---------------------------------------------------------------- WLTP demo (simulated)

def wltp_current():
    w = pd.read_csv(WLTP_CSV)
    v = w["speed_kmh"].to_numpy(float) / 3.6
    t = w["time_s"].to_numpy(float)
    a = np.gradient(v, t)
    m = VEH
    f = (m["mass_kg"] * a + 0.5 * m["rho"] * m["cd"] * m["area_m2"] * v ** 2
         + m["mass_kg"] * m["g"] * m["crr"] * (v > 0))
    p_wheel = f * v
    p_batt = np.where(p_wheel > 0, p_wheel / m["eta_drive"],
                      p_wheel * m["eta_drive"] * m["regen_frac"])
    n_cells = p_batt.max() / (CELL_V_NOM * PEAK_C_RATE * NOMINAL_AH)
    return t, p_batt / (n_cells * CELL_V_NOM), n_cells


def wltp_demo(ocv, params):
    """Simulated: truth from the 2-RC model (R0 x r0_scale), AEKF with wrong SOC0 and R0."""
    t1, i1, n_cells = wltp_current()
    rows, trace = [], None
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        truth = {**params, "R0": params["R0"] * SIM["r0_scale"]}
        soc, u1, u2 = SIM["soc0"], 0.0, 0.0
        f = AEKF(ocv, params, SIM["q_ah"], [SIM["soc0_guess"], 0.0, 0.0, params["R0"]])
        rec = []
        i_prev_meas = 0.0
        steps, t_filter = 0, 0.0
        for rep in range(SIM["max_reps"]):
            for k in range(1, len(t1)):
                dt, I_true = t1[k] - t1[k - 1], i1[k - 1]
                a1, a2 = np.exp(-dt / truth["tau1"]), np.exp(-dt / truth["tau2"])
                soc -= I_true * dt / (3600 * SIM["q_ah"])
                u1 = a1 * u1 + truth["R1"] * (1 - a1) * I_true
                u2 = a2 * u2 + truth["R2"] * (1 - a2) * I_true
                I_now = i1[k]
                v_true = np.interp(soc, SOC_GRID, ocv) - u1 - u2 - I_now * truth["R0"]
                v_meas = v_true + rng.normal(0, SIM["sigma_v"])
                i_meas = I_now + rng.normal(0, SIM["sigma_i"])
                tf = time.perf_counter()
                x, _ = f.step(i_prev_meas, i_meas, v_meas, dt)
                t_filter += time.perf_counter() - tf
                steps += 1
                i_prev_meas = i_meas
                rec.append((rep * t1[-1] + t1[k], I_now, soc, x[0], truth["R0"], x[3]))
            if soc < SIM["soc_stop"]:
                break
        r = np.array(rec)
        err = r[:, 3] - r[:, 2]
        conv = np.flatnonzero(np.abs(err) > CONVERGED_SOC_ERR)
        t_conv = r[conv[-1] + 1, 0] if conv.size and conv[-1] + 1 < len(r) else (
            np.nan if conv.size else r[0, 0])
        after = r[:, 0] >= 600
        rows.append({"seed": seed, "n_cells_pack": n_cells, "duration_s": r[-1, 0],
                     "soc_true_end": r[-1, 2], "soc_rmse_all": float(np.sqrt(np.mean(err ** 2))),
                     "soc_rmse_after_600s": float(np.sqrt(np.mean(err[after] ** 2))),
                     "t_converged_2pct_s": t_conv,
                     "r0_true_ohm": truth["R0"], "r0_final_ohm": r[-1, 5],
                     "r0_final_err_pct": 100 * (r[-1, 5] - truth["R0"]) / truth["R0"],
                     "us_per_step": 1e6 * t_filter / steps})
        if seed == SEEDS[0]:
            trace = r
    return pd.DataFrame(rows), trace


# ---------------------------------------------------------------- bandwidth

def bandwidth():
    curves = pd.read_csv(RESULTS_DIR / "nasa_charge_curves.csv.gz", usecols=["cell", "cycle"])
    n = curves.groupby(["cell", "cycle"]).size().groupby("cell")
    feat = len(FEATURE_VECTOR) * BYTES_FLOAT32
    out = []
    for cell, s in n:
        raw32 = s * len(RAW_CHANNELS) * BYTES_FLOAT32
        out.append({"cell": cell, "n_charges": len(s), "samples_per_charge_median": s.median(),
                    "raw_bytes_float32_median": raw32.median(),
                    "raw_bytes_float64_median": (s * len(RAW_CHANNELS) * BYTES_FLOAT64).median(),
                    "feature_bytes": feat, "reduction_float32_median": raw32.median() / feat,
                    "reduction_float32_min": raw32.min() / feat,
                    "reduction_float32_max": raw32.max() / feat})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- plots

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4e0"


def _style(ax):
    ax.grid(color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_r0(ekf, path):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), dpi=150, sharey=True)
    for ax, cell in zip(axes.flat, CELLS):
        g = ekf[ekf.cell == cell]
        for col, label, color in [("r0_aekf_ohm", "AEKF R0", COLORS[0]),
                                  ("Re_ohm", "Re (impedance)", COLORS[1]),
                                  ("Re_plus_Rct_ohm", "Re + Rct (impedance)", COLORS[2])]:
            ax.plot(g["cycle"], g[col], color=color, lw=1.2, label=label)
        ax.set_title(cell, loc="left", fontsize=10, color=INK)
        _style(ax)
    for ax in axes[1]:
        ax.set_xlabel("Cycle", fontsize=9, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("Resistance (Ω)", fontsize=9, color=INK)
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.1))
    fig.suptitle("AEKF R0 at end of each discharge vs nearest impedance measurement",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_soc(traces, path, cycle=80):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), dpi=150, sharey=True)
    for ax, cell in zip(axes.flat, CELLS):
        cy = min(traces[cell], key=lambda c: abs(c - cycle))
        t, est, ref = traces[cell][cy]
        ax.plot(t / 60, ref, color=INK, lw=1.6, label="Coulomb counting (this cycle's capacity)")
        ax.plot(t / 60, est, color=COLORS[0], lw=1.2, label="AEKF")
        ax.set_title(f"{cell}, discharge cycle {cy}", loc="left", fontsize=10, color=INK)
        _style(ax)
    for ax in axes[1]:
        ax.set_xlabel("Time (min)", fontsize=9, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("SOC", fontsize=9, color=INK)
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.1))
    fig.suptitle("SOC during one NASA discharge per cell", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_wltp(trace, path):
    t = trace[:, 0] / 60
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), dpi=150, sharex=True)
    axes[0].plot(t, trace[:, 1], color=COLORS[0], lw=0.6)
    axes[0].set_ylabel("Cell current (A)\n+ = discharge", fontsize=9, color=INK)
    axes[1].plot(t, trace[:, 2], color=INK, lw=1.6, label="True SOC (simulation)")
    axes[1].plot(t, trace[:, 3], color=COLORS[1], lw=1.1, label="AEKF estimate")
    axes[1].set_ylabel("SOC", fontsize=9, color=INK)
    axes[1].legend(frameon=False, fontsize=8)
    axes[2].plot(t, trace[:, 4], color=INK, lw=1.6, label="True R0 (simulation)")
    axes[2].plot(t, trace[:, 5], color=COLORS[1], lw=1.1, label="AEKF estimate")
    axes[2].set_ylabel("R0 (Ω)", fontsize=9, color=INK)
    axes[2].set_xlabel("Time (min)", fontsize=9, color=INK)
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        _style(ax)
    fig.suptitle("SIMULATED: repeated WLTP-derived current on one 18650 cell (2-RC model truth, "
                 "seed 0)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    dis = {}
    imps = {}
    for c in CELLS:
        dis[c], imps[c] = load_cell(c)
    curves = pd.read_csv(RESULTS_DIR / "nasa_charge_curves.csv.gz")
    charges = {k: g for k, g in curves.groupby(["cell", "cycle"])}

    param_rows, ocv_rows, ekf_rows, summary, traces, folds = [], [], [], [], {}, {}
    n_steps = t_total = 0
    for test in CELLS:
        train = [c for c in CELLS if c != test]
        params, ocv, info = build_fold(dis, charges, train)
        folds[test] = (ocv, params)
        param_rows.append({"test_cell": test, **info, **params})
        ocv_rows.append(pd.DataFrame({"test_cell": test, "soc": SOC_GRID, "ocv_V": ocv}))
        rows, traces[test], ns, tt = run_cell(test, dis[test], ocv, params)
        n_steps += ns
        t_total += tt
        rows = match_impedance(rows, imps[test])
        ekf_rows.append(rows)
        s = {"cell": test, "n_cycles": len(rows),
             "soc_rmse_mean": rows.soc_rmse.mean(), "soc_rmse_std": rows.soc_rmse.std(),
             "soc_max_abs_err_median": rows.soc_max_abs_err.median(),
             "v_rmse_mV_median": 1000 * rows.v_rmse_V.median(),
             "imp_gap_h_median": rows.imp_gap_h.median(), "imp_gap_h_max": rows.imp_gap_h.max()}
        near = rows[rows.imp_gap_h <= MAX_IMP_GAP_H]
        s["n_cycles_imp_within_24h"] = len(near)
        for ref in ["Re_ohm", "Re_plus_Rct_ohm"]:
            s[f"pearson_r0_{ref}"] = pearsonr(rows.r0_aekf_ohm, rows[ref])[0]
            s[f"spearman_r0_{ref}"] = spearmanr(rows.r0_aekf_ohm, rows[ref])[0]
            s[f"pearson_r0_{ref}_within_24h"] = pearsonr(near.r0_aekf_ohm, near[ref])[0]
            s[f"spearman_r0_{ref}_within_24h"] = spearmanr(near.r0_aekf_ohm, near[ref])[0]
        s["spearman_r0_cycle"] = spearmanr(rows.r0_aekf_ohm, rows.cycle)[0]
        s["spearman_Re_cycle"] = spearmanr(rows.Re_ohm, rows.cycle)[0]
        summary.append(s)

    ekf = pd.concat(ekf_rows, ignore_index=True)
    summary = pd.DataFrame(summary)
    params = pd.DataFrame(param_rows)
    wltp, trace = wltp_demo(*folds[CELLS[0]])      # model identified without the first cell
    timing = pd.DataFrame([{
        "run": "NASA discharges (all cells)", "steps": n_steps,
        "us_per_step": 1e6 * t_total / n_steps},
        {"run": "WLTP simulated (mean over seeds)", "steps": np.nan,
         "us_per_step": wltp.us_per_step.mean()}]).assign(
        machine=platform.processor() or platform.machine(), python=platform.python_version(),
        numpy=np.__version__, note="Python/NumPy wall clock on this PC; untested on embedded hardware")
    bw = bandwidth()

    ekf.to_csv(RESULTS_DIR / "ekf.csv", index=False)
    summary.to_csv(RESULTS_DIR / "ekf_summary.csv", index=False)
    params.to_csv(RESULTS_DIR / "ekf_params.csv", index=False)
    pd.concat(ocv_rows).to_csv(RESULTS_DIR / "ekf_ocv.csv", index=False)
    wltp.to_csv(RESULTS_DIR / "ekf_wltp.csv", index=False)
    timing.to_csv(RESULTS_DIR / "ekf_timing.csv", index=False)
    bw.to_csv(RESULTS_DIR / "ekf_bandwidth.csv", index=False)
    plot_r0(ekf, RESULTS_DIR / "ekf_r0_vs_impedance.png")
    plot_soc(traces, RESULTS_DIR / "ekf_soc_example.png")
    plot_wltp(trace, RESULTS_DIR / "ekf_wltp_demo_SIMULATED.png")

    pd.set_option("display.width", 200)
    print(params.round(5).to_string(index=False), "\n")
    print(summary.round(3).to_string(index=False), "\n")
    print("WLTP (SIMULATED):\n", wltp.round(4).to_string(index=False), "\n")
    print(timing.round(2).to_string(index=False), "\n")
    print(bw.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
