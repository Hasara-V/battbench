"""Tests for app/predictor.py. Run: python -m pytest tests
Needs models/ (src/train_final.py), app/samples/ (app/make_samples.py) and the results/
feature tables."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import predictor as P  # noqa: E402

SAMPLES = ROOT / "app" / "samples"
FULL = SAMPLES / "nasa_B0018_full_history.csv"
SINGLE = SAMPLES / "nasa_B0005_single_charge.csv"
QUICK = "quick estimate, less accurate"


@pytest.fixture(scope="module")
def models():
    return P.load_models()


@pytest.fixture(scope="module")
def full(models):
    return P.predict(FULL, models)


@pytest.fixture(scope="module")
def single_df():
    return pd.read_csv(SINGLE)


def test_features_match_training(full):
    """Features from the uploaded curves equal src/features.py's training features."""
    ref = pd.read_csv(ROOT / "results" / "nasa_features.csv")
    ref = ref[ref["cell"] == "B0018"].set_index("cycle")
    got = full.features.set_index("cycle").loc[ref.index]
    for c in ["dt_cc_s", "ica_peak_AhV", "ica_peak_V", "r0_ohm", "dTdt_max_Kmin"]:
        np.testing.assert_allclose(got[c], ref[c], rtol=1e-12, equal_nan=True, err_msg=c)


@pytest.mark.parametrize("name", ["main", "quick"])
def test_predictions_match_training_windows(full, models, name):
    """Where the app uses a model on B0018, it predicts exactly what that model gives on
    its own B0018 training window for the same target cycle (same preprocessing,
    scaling and windowing as training)."""
    b = models[name]
    m = b["train_cell"] == "B0018"
    ref = pd.Series(b["model"].predict(b["X_train"][m].reshape(m.sum(), -1)),
                    index=b["train_cycle"][m])
    t = full.table[full.table["model"] == b["label"]].set_index("predicts_cycle")
    common = t.index.intersection(ref.index)
    assert len(common) >= 25
    np.testing.assert_allclose(t.loc[common, "capacity_Ah"], ref.loc[common], rtol=1e-12)


def test_mode_switch(full, models):
    t = full.table.dropna(subset=["model"])
    lookback = models["main"]["lookback"]
    assert (t.loc[t["n_valid_charges"] < lookback, "model"] == QUICK).all()
    assert (t.loc[t["n_valid_charges"] >= lookback, "model"] == "30-cycle RF").all()
    assert (t["model"] == "30-cycle RF").sum() > 90
    assert full.warnings == []          # rest_before_s is given


def test_interval_and_soh(full, models):
    t = full.table.dropna(subset=["model"])
    for label, b in [("30-cycle RF", models["main"]), (QUICK, models["quick"])]:
        s = t[t["model"] == label]
        np.testing.assert_allclose(s["upper_Ah"] - s["lower_Ah"], 2 * b["conformal_q_Ah"])
        np.testing.assert_allclose(s["soh_pct"], 100 * s["capacity_Ah"] / 2.0)
    assert models["main"]["conformal_q_Ah"] == pytest.approx(0.0879, abs=5e-5)


def test_single_charge_quick_mode(single_df, models):
    r = P.predict(single_df, models)
    assert len(r.table) == 1
    row = r.table.iloc[0]
    assert row["model"] == QUICK and row["predicts_cycle"] == row["cycle"] + 1
    assert 1.0 < row["capacity_Ah"] < 2.1
    assert r.warnings == [P.REST_UNKNOWN]
    assert row["warnings"] == ""


def test_short_rest_carries_long_rest_values(full):
    f = full.features
    short = f.index[f["short_rest"] & (f.index > 0)]
    assert len(short) > 50
    for k in short[:10]:
        prev_long = f.loc[:k - 1][~f.loc[:k - 1, "short_rest"] & f.loc[:k - 1, "r0_ohm"].notna()]
        assert f.at[k, "in_r0_lr"] == prev_long["r0_ohm"].iloc[-1]


def _warn(df, models):
    return P.predict(df, models).table.iloc[0]["warnings"]


def test_warning_cc_current(single_df, models):
    assert "no constant-current phase" in _warn(single_df.assign(current_A=single_df.current_A * 0.8), models)
    assert "not near the 1.5 A" in _warn(single_df.assign(current_A=single_df.current_A * 1.05), models)
    assert "negative" in _warn(single_df.assign(current_A=-single_df.current_A), models)


def test_warning_voltage(single_df, models):
    w = _warn(single_df.assign(voltage_V=single_df.voltage_V.clip(upper=4.0)), models)
    assert "never reaches 4.05 V" in w


def test_warning_feature_range(single_df, models):
    w = _warn(single_df.assign(time_s=single_df.time_s * 3), models)
    assert "dt_cc_s" in w and "outside the training range" in w


def test_capacity_warning():
    assert P.capacity_warning(1.20, 0.0879, 1.1538) is not None
    assert P.capacity_warning(1.50, 0.0879, 1.1538) is None


def test_missing_cycles_are_carried_forward(models):
    df = pd.read_csv(FULL)
    t = P.predict(df[df["cycle"] != 40], models).table.set_index("cycle")
    assert "no charge data" in t.at[40, "warnings"]
    assert len(t) == df["cycle"].nunique()


def test_missing_column_raises(single_df):
    with pytest.raises(ValueError, match="voltage_V"):
        P.predict(single_df.drop(columns="voltage_V"))
