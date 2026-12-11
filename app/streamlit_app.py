"""battbench Streamlit app: explore the held-out results and try the predictor.

Every number shown is read from results/*.csv (Explore) or computed by app/predictor.py
with the models written by src/train_final.py (Try it).
Usage:  streamlit run app/streamlit_app.py
"""
import io
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parent
ROOT = APP.parent
R = ROOT / "results"
SAMPLES = APP / "samples"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(ROOT / "src"))
import predictor as P  # noqa: E402
import load_nasa  # noqa: E402
import load_oxford  # noqa: E402

REPO_URL = "https://github.com/Hasara-V/battbench"
AUTHOR = "P. V. H. Wilfred"
EOL_FRACTION = load_nasa.EOL_AH / load_nasa.NOMINAL_AH
DATASETS = {
    "NASA": {"cells": load_nasa.CELLS, "nominal": load_nasa.NOMINAL_AH, "x": "Cycle",
             "target": "next cycle"},
    "Oxford": {"cells": load_oxford.CELLS, "nominal": load_oxford.NOMINAL_AH,
               "x": "Cycle", "target": "next characterisation point (100 cycles ahead)"},
}
MODELS = {"RF": "Fixed RF", "+L_mono": "v2 +L_mono"}
SAMPLE_FILES = {
    "B0018 full history (132 charges, with rest time)": SAMPLES / "nasa_B0018_full_history.csv",
    "B0005 single charge (cycle 80, no rest time)": SAMPLES / "nasa_B0005_single_charge.csv",
}
SAMPLE_CELLS = {name: path.name.split("_")[1] for name, path in SAMPLE_FILES.items()}
MAIN_LABEL, QUICK_LABEL = "30-cycle RF", "quick estimate, less accurate"
SHORT_LABEL = {MAIN_LABEL: "30-cycle RF", QUICK_LABEL: "Quick estimate"}
MEASURED_SAMPLE = "Measured (sample cell, in training data)"
MEASURED_PAD = 10         # cycles of measured capacity shown either side of the predictions

# Categorical slots 1-2 of the validated default palette (light / dark steps); measured
# data in primary ink.
PALETTE = {"light": {"s1": "#2a78d6", "s2": "#eb6834", "ink": "#0b0b0b", "muted": "#52514e"},
           "dark": {"s1": "#3987e5", "s2": "#d95926", "ink": "#f0efec", "muted": "#c3c2b7"}}
GREY = {"light": "#8a8985", "dark": "#8f8e88"}

st.set_page_config(page_title="battbench", layout="wide")


def colors():
    try:
        mode = st.context.theme.type or "light"
    except AttributeError:
        mode = "light"
    return {**PALETTE.get(mode, PALETTE["light"]), "grey": GREY.get(mode, GREY["light"])}


# ---------------------------------------------------------------- data

@st.cache_data
def load_explore():
    """Held-out predictions (mean over seeds) with the conformal band, per dataset/model/cell."""
    q = pd.read_csv(R / "conformal_quantiles.csv")
    rf_n = pd.read_csv(R / "baselines_predictions.csv")
    rf_n = rf_n[(rf_n.feature_set == "physics_valid") & (rf_n.model == "RF")]
    lm_n = pd.read_csv(R / "pidt_v2_predictions.csv")
    lm_n = lm_n[lm_n.model == "+L_mono"]
    ox = pd.read_csv(R / "oxford_models_predictions.csv")
    preds = pd.concat([rf_n.assign(dataset="NASA"), lm_n.assign(dataset="NASA"),
                       ox[ox.model.isin(MODELS)].assign(dataset="Oxford")], ignore_index=True)
    preds = preds[["dataset", "model", "test_cell", "seed", "cycle", "true_Ah", "pred_Ah"]]
    preds = preds.merge(q[["dataset", "model", "test_cell", "seed", "q_Ah"]],
                        on=["dataset", "model", "test_cell", "seed"], how="left")
    preds["lower_Ah"] = preds.pred_Ah - preds.q_Ah
    preds["upper_Ah"] = preds.pred_Ah + preds.q_Ah
    preds = (preds.groupby(["dataset", "model", "test_cell", "cycle"], as_index=False)
                  [["pred_Ah", "lower_Ah", "upper_Ah"]].mean())

    meas = pd.concat([
        pd.read_csv(R / "nasa_cycles.csv")[["cell", "cycle", "capacity_Ah"]].assign(dataset="NASA"),
        pd.read_csv(R / "oxford_points.csv")[["cell", "cycle", "capacity_Ah"]].assign(dataset="Oxford"),
    ], ignore_index=True).dropna(subset=["capacity_Ah"])

    base = pd.read_csv(R / "baselines.csv")
    rmse = pd.concat([
        base[(base.feature_set == "physics_valid") & (base.model == "RF")].assign(dataset="NASA"),
        pd.read_csv(R / "pidt_v2.csv").query("model == '+L_mono'").assign(dataset="NASA"),
        pd.read_csv(R / "oxford_models.csv").query("model in @MODELS").assign(dataset="Oxford"),
    ], ignore_index=True)[["dataset", "model", "test_cell", "rmse_Ah_mean", "rmse_Ah_std"]]
    cov = pd.read_csv(R / "conformal_coverage.csv")[
        ["dataset", "model", "test_cell", "coverage_mean", "coverage_std", "q_Ah_mean"]]
    stats = rmse.merge(cov, on=["dataset", "model", "test_cell"], how="left")
    return preds, meas, stats


@st.cache_resource
def models():
    return P.load_models()


@st.cache_data(show_spinner="Computing features and predictions...")
def run_predictor(data: bytes):
    return P.predict(io.BytesIO(data), models())


@st.cache_data
def template_csv():
    rows = pd.read_csv(SAMPLE_FILES["B0005 single charge (cycle 80, no rest time)"], nrows=5)
    rows["rest_before_s"] = 2400.0
    return rows.to_csv(index=False).encode()


# ---------------------------------------------------------------- charts

def eol_rule(eol, c):
    rule = alt.Chart(pd.DataFrame({"y": [eol]})).mark_rule(
        color=c["muted"], strokeDash=[4, 4], strokeWidth=1).encode(y="y:Q")
    label = alt.Chart(pd.DataFrame({"y": [eol], "t": [f"EOL, 70% ({eol:.3g} Ah)"]})).mark_text(
        align="left", dx=4, dy=-6, color=c["muted"], fontSize=11).encode(
        y="y:Q", x=alt.value(0), text="t:N")
    return rule + label


def series_chart(lines, bands, measured, eol, domain, range_, x_title):
    """Lines + 90% bands per series, optional measured line, EOL rule, shared hover.
    With a single predicted cycle, a point with a 90% error bar replaces line and band."""
    c = colors()
    scale = alt.Scale(domain=domain, range=range_)
    # Legend on the line colour only; the bands use the same scale on fill, without legend.
    color = alt.Color("series:N", scale=scale,
                      legend=alt.Legend(orient="top", title=None, symbolType="stroke",
                                        symbolStrokeWidth=3))
    fill = alt.Fill("series:N", scale=scale, legend=None)
    y_vals = pd.concat([lines["value"], bands["lower"], bands["upper"],
                        measured["value"] if measured is not None else pd.Series(dtype=float),
                        pd.Series([eol])])
    y_scale = alt.Scale(domain=[y_vals.min() * 0.98, y_vals.max() * 1.01])
    x_vals = pd.concat([lines["cycle"]] + ([measured["cycle"]] if measured is not None else []))
    lo, hi = x_vals.min(), x_vals.max()
    x_scale = alt.Scale(domain=[lo - 1, hi + 1] if hi - lo < 2 else [lo, hi], nice=False)
    x = alt.X("cycle:Q", title=x_title, scale=x_scale, axis=alt.Axis(format="d", tickMinStep=1))
    y = alt.Y("value:Q", scale=y_scale, title="Capacity (Ah)")
    single = lines["cycle"].nunique() == 1
    if single:
        layers = [alt.Chart(bands).mark_errorbar(ticks=True, thickness=2).encode(
                      x=x, y=alt.Y("lower:Q", scale=y_scale, title="Capacity (Ah)"), y2="upper:Q",
                      color=alt.Color("series:N", scale=scale, legend=None)),
                  alt.Chart(lines).mark_point(filled=True, size=90, opacity=1).encode(x=x, y=y, color=color)]
    else:
        layers = [alt.Chart(bands).mark_area(fillOpacity=0.18).encode(
                      x=x, y=alt.Y("lower:Q", scale=y_scale, title="Capacity (Ah)"), y2="upper:Q", fill=fill),
                  alt.Chart(lines).mark_line(strokeWidth=2).encode(x=x, y=y, color=color)]
    if measured is not None:
        layers.append(alt.Chart(measured).mark_line(strokeWidth=2).encode(x=x, y=y, color=color))
    tips = pd.concat([lines, measured] if measured is not None else [lines])
    tips = tips.pivot_table(index="cycle", columns="series", values="value").reset_index()
    tips = tips.merge(bands.pivot_table(index="cycle", columns="series", values=["lower", "upper"])
                      .pipe(lambda d: d.set_axis([f"{s} 90% {b}" for b, s in d.columns], axis=1))
                      .reset_index(), on="cycle", how="left")
    fields = [col for col in tips.columns if col != "cycle"]
    hover = alt.selection_point(fields=["cycle"], nearest=True, on="pointerover", empty=False)
    rule = alt.Chart(tips).mark_rule(color=c["muted"], strokeWidth=1).encode(
        x=alt.X("cycle:Q", scale=x_scale),
        opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
        tooltip=[alt.Tooltip("cycle:Q", title="cycle")]
        + [alt.Tooltip(f"{f}:Q", title=f, format=".4f") for f in fields],
    ).add_params(hover)
    return alt.layer(*layers, rule, eol_rule(eol, c)).properties(height=380)


# ---------------------------------------------------------------- tabs

def explore_tab():
    preds, meas, stats = load_explore()
    c = colors()
    left, right = st.columns(2)
    ds = left.radio("Dataset", list(DATASETS), horizontal=True)
    info = DATASETS[ds]
    cell = right.selectbox("Test cell", info["cells"])
    st.caption("These are honest held-out predictions: each comes from a model trained "
               "without this cell (leave-one-cell-out), so the model never saw it.")

    p = preds[(preds.dataset == ds) & (preds.test_cell == cell)]
    names = [MODELS[m] for m in MODELS]
    lines = pd.concat([p[p.model == m].assign(series=MODELS[m], value=lambda d: d.pred_Ah)
                       for m in MODELS])[["cycle", "series", "value"]]
    bands = pd.concat([p[p.model == m].assign(series=MODELS[m]) for m in MODELS]) \
        .rename(columns={"lower_Ah": "lower", "upper_Ah": "upper"})[["cycle", "series", "lower", "upper"]]
    m = meas[(meas.dataset == ds) & (meas.cell == cell)]
    measured = m.assign(series="Measured", value=m.capacity_Ah)[["cycle", "series", "value"]]
    eol = EOL_FRACTION * info["nominal"]
    st.altair_chart(series_chart(lines, bands, measured, eol, names + ["Measured"],
                                 [c["s1"], c["s2"], c["ink"]], info["x"]),
                    width="stretch")
    st.caption(f"Target: capacity at the {info['target']}. Lines: mean over 5 seeds; "
               "bands: 90% split-conformal interval (mean over seeds), calibrated without the test cell.")

    s = stats[(stats.dataset == ds) & (stats.test_cell == cell)].set_index("model")
    nom = info["nominal"]
    rows = [{"model": MODELS[k],
             "RMSE (Ah)": f"{s.at[k, 'rmse_Ah_mean']:.4f} ± {s.at[k, 'rmse_Ah_std']:.4f}",
             "RMSE (% of nominal)": f"{100 * s.at[k, 'rmse_Ah_mean'] / nom:.2f}%",
             "90% interval coverage": f"{s.at[k, 'coverage_mean']:.2f} ± {s.at[k, 'coverage_std']:.2f}",
             "interval half-width q (Ah)": f"{s.at[k, 'q_Ah_mean']:.4f}"} for k in MODELS]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Mean ± std over 5 seeds. Coverage is the share of this cell's targets inside "
               "the interval; 90% is a target, not a guarantee (cells differ, residuals are autocorrelated).")


def warnings_block(res):
    msgs = list(res.warnings)
    per = {}
    for _, r in res.table.iterrows():
        for w in filter(None, r["warnings"].split("; ")):
            per.setdefault(w, []).append(int(r["cycle"]))
    for w, cycles in per.items():
        where = f"cycle {cycles[0]}" if len(cycles) == 1 else f"{len(cycles)} cycles ({cycles[0]}–{cycles[-1]})"
        msgs.append(f"{w} — {where}")
    if not msgs:
        st.success("No input warnings.")
        return
    st.warning(f"**{len(msgs)} warning{'s' if len(msgs) > 1 else ''}** — read these before "
               "using the numbers below.")
    shown, rest = msgs[:12], msgs[12:]
    st.markdown("\n".join(f"- {w}" for w in shown))
    if rest:
        with st.expander(f"{len(rest)} more warnings"):
            st.markdown("\n".join(f"- {w}" for w in rest))


def try_tab():
    c = colors()
    src = st.radio("Input", ["Upload a CSV"] + list(SAMPLE_FILES), horizontal=False)
    if src == "Upload a CSV":
        up = st.file_uploader("Charge curves (CSV)", type="csv")
        data = up.getvalue() if up else None
    else:
        st.info("This sample comes from a NASA training cell: the app's models were trained "
                "on it, so it demonstrates the app, not its accuracy.")
        data = SAMPLE_FILES[src].read_bytes()

    with st.expander("Expected CSV format", expanded=data is None):
        st.markdown(f"""
One row per sample of each charge (CC charge at 1.5 A to 4.2 V, as in the NASA data):

| column | unit | required | meaning |
|---|---|---|---|
| `cycle` | integer | yes | charge number; the prediction is for the capacity at `cycle + 1` |
| `time_s` | s | yes | time within the charge |
| `voltage_V` | V | yes | terminal voltage |
| `current_A` | A | yes | current, **positive while charging** |
| `temperature_C` | °C | yes | cell surface temperature |
| `rest_before_s` | s | no | rest before this charge; below {P.F.SHORT_REST_S:.0f} s counts as a short rest |

With at least 30 valid charges the {MAIN_LABEL} is used; before that, a single-charge
model ("{QUICK_LABEL}").
""")
        st.download_button("Download template CSV", template_csv(), "battbench_template.csv", "text/csv")

    if data is None:
        return
    try:
        res = run_predictor(data)
    except ValueError as e:
        st.error(f"Could not read this file: {e}")
        return

    warnings_block(res)
    t = res.table
    ok = t.dropna(subset=["capacity_Ah"])
    if ok.empty:
        st.error("No cycle could be predicted; see the warnings above.")
        return

    last = ok.iloc[-1]
    a, b, d = st.columns(3)
    a.metric(f"Predicted capacity, cycle {int(last.predicts_cycle)}", f"{last.capacity_Ah:.3f} Ah",
             help=f"90% interval {last.lower_Ah:.3f}–{last.upper_Ah:.3f} Ah")
    b.metric("SOH", f"{last.soh_pct:.1f}%", help=f"90% interval {last.soh_lower_pct:.1f}–{last.soh_upper_pct:.1f}%")
    d.metric("Model", SHORT_LABEL[last.model],
             help="Single-charge model: less accurate than the 30-cycle RF." if last.model == QUICK_LABEL
             else f"Uses the last {models()['main']['lookback']} charges.")

    plot = ok.assign(series=ok.model, value=ok.capacity_Ah, cycle=ok.predicts_cycle)
    lines = plot[["cycle", "series", "value"]]
    bands = plot.rename(columns={"lower_Ah": "lower", "upper_Ah": "upper"})[["cycle", "series", "lower", "upper"]]
    nom = models()["main"]["nominal_Ah"]
    domain, range_, measured = [MAIN_LABEL, QUICK_LABEL], [c["s1"], c["s2"]], None
    if src in SAMPLE_CELLS:
        meas = load_explore()[1]
        lo, hi = lines["cycle"].min() - MEASURED_PAD, lines["cycle"].max() + MEASURED_PAD
        m = meas[(meas.dataset == "NASA") & (meas.cell == SAMPLE_CELLS[src]) & meas.cycle.between(lo, hi)]
        measured = m.assign(series=MEASURED_SAMPLE, value=m.capacity_Ah)[["cycle", "series", "value"]]
        domain, range_ = domain + [MEASURED_SAMPLE], range_ + [c["grey"]]
    st.altair_chart(series_chart(lines, bands, measured, EOL_FRACTION * nom, domain, range_,
                                 "Predicted cycle"), width="stretch")
    st.caption("Predicted next-cycle capacity with its 90% interval (split-conformal; a target, not a guarantee)."
               + (" The grey line is the sample cell's measured capacity; the models were trained on "
                  "this cell, so the agreement is not a test." if measured is not None else ""))

    show = t[["cycle", "predicts_cycle", "capacity_Ah", "soh_pct", "lower_Ah", "upper_Ah", "model"]].assign(
        model=t["model"].fillna("—")).rename(
        columns={"capacity_Ah": "capacity (Ah)", "soh_pct": "SOH (%)",
                 "lower_Ah": "90% lower (Ah)", "upper_Ah": "90% upper (Ah)", "model": "model used"})
    st.dataframe(show.style.format({"capacity (Ah)": "{:.4f}", "SOH (%)": "{:.1f}",
                                    "90% lower (Ah)": "{:.4f}", "90% upper (Ah)": "{:.4f}"}, na_rep="—"),
                 hide_index=True, width="stretch")
    if t["capacity_Ah"].isna().any():
        st.caption("— = no prediction for that cycle: no earlier charge has supplied every input "
                   "yet (see the warnings above).")
    st.download_button("Download predictions (with per-cycle warnings)",
                       t.to_csv(index=False).encode(), "battbench_predictions.csv", "text/csv")


@st.cache_data
def about_numbers():
    """Numbers quoted in the About tab, read from results/*.csv."""
    base = pd.read_csv(R / "baselines.csv").query("feature_set == 'physics_valid'")
    nasa = base.groupby("model")["rmse_Ah_mean"].mean()
    v2 = pd.read_csv(R / "pidt_v2.csv").pivot(index="test_cell", columns="model", values="rmse_Ah_mean")
    ox = pd.read_csv(R / "oxford_models.csv").pivot(index="test_cell", columns="model", values="rmse_Ah_mean")
    best_nn = nasa.drop("RF").idxmin()
    return {
        "nasa_rf": nasa["RF"], "nasa_nn": best_nn, "nasa_nn_rmse": nasa[best_nn],
        "ox_rf_best": int((ox.idxmin(axis=1) == "RF").sum()), "ox_n": len(ox),
        "ox_rf_lowest_mean": ox.mean().idxmin() == "RF",
        "mono_mAh": 1000 * max((v2["+L_mono"] - v2["Causal LSTM+Attn"]).abs().max(),
                               (ox["+L_mono"] - ox["Causal LSTM+Attn"]).abs().max()),
        "sei_worse": int((v2["+L_mono+L_sei"] > v2["+L_mono"]).sum()), "nasa_n": len(v2),
    }


def about_tab():
    n = about_numbers()
    ox_mean = "and the lowest mean RMSE" if n["ox_rf_lowest_mean"] else "but not the lowest mean RMSE"
    st.markdown(f"""
**Method.** battbench is a leave-one-cell-out benchmark of next-cycle capacity
prediction from charge-curve health indicators: CC time in a voltage window, ICA peak
height and voltage, charge-start resistance and early heating rate. It uses NASA PCoE
(four 18650 cells, 24 °C) and Oxford Dataset 1 (eight 0.74 Ah pouch cells, 40 °C), each
on its own. Tuned data-driven baselines (random forest, 1D-CNN, LSTM, GRU) are compared
with a causal LSTM with attention trained with monotonicity and SEI-style penalties,
whose weights are chosen by nested leave-one-cell-out. The test cell is never used for
fitting, scaling, early stopping or tuning. Prediction intervals are split-conformal,
calibrated on held-out cells only.

**Key findings.**
- A fixed random forest, with no per-cell choices, is the strongest single model. On
  Oxford it has the lowest RMSE on {n['ox_rf_best']} of {n['ox_n']} cells {ox_mean}. On NASA its mean
  RMSE ({n['nasa_rf']:.4f} Ah) is within {1000 * abs(n['nasa_rf'] - n['nasa_nn_rmse']):.1f} mAh of the best tuned network
  ({n['nasa_nn']}, {n['nasa_nn_rmse']:.4f} Ah).
- The physics-informed network beats the best baseline only on NASA B0006, whose late
  life lies below every training cell's capacity: a random forest cannot predict below
  the capacities it was trained on, so it fails there.
- The physics penalties added no measurable benefit: the monotonicity term changes the
  RMSE by at most {n['mono_mAh']:.1f} mAh on any cell, and the SEI term made {n['sei_worse']} of {n['nasa_n']} NASA
  test cells worse.

**Limitations.** Lab cells only, and few of them (4 NASA, 8 Oxford). The app's model is
trained on NASA cells at 24 °C with constant-current charging at 1.5 A to 4.2 V only;
other temperatures, chemistries, charge protocols and field data are outside what it
has seen, and the app warns when inputs look different. The 90% intervals are a target,
not a guarantee.

Code and full results: [{REPO_URL}]({REPO_URL}) · Author: {AUTHOR}
""")


st.title("battbench")
st.caption("Battery capacity prediction from charge curves: a leave-one-cell-out benchmark.")
explore, try_it, about = st.tabs(["Explore", "Try it", "About"])
with explore:
    explore_tab()
with try_it:
    try_tab()
with about:
    about_tab()
