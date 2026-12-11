# battbench

**Live app:** [battbench.streamlit.app](https://battbench.streamlit.app). Explore the held-out
predictions per cell, or upload charge curves to get a next-cycle capacity estimate with a
90% interval.

A leave-one-cell-out benchmark that tests whether physics-informed learning
improves next-cycle battery capacity prediction. The task uses health indicators
from the charge curve: CC-phase time in a voltage window, ICA peak height and
voltage, temperature-rise rate and, on NASA only, charge-start resistance.
Two public datasets are used: NASA PCoE (four 18650 cells, 24 °C) and Oxford
Battery Degradation Dataset 1 (eight Kokam 0.74 Ah pouch cells, 40 °C, drive-cycle
ageing). Each dataset is evaluated on its own, and no model is transferred between them.

The pipeline compares:
- tuned data-driven baselines (RF, 1D-CNN, LSTM, GRU);
- a causal LSTM with self-attention, trained with a monotonicity penalty (`L_mono`) and an SEI-style fade-rate penalty (`L_sei`);
- a hybrid sqrt-cycle trend plus residual model.

Penalty weights are chosen by nested leave-one-cell-out, so the test cell is never
used for fitting, scaling, early stopping or tuning. Every number below is read from
`results/*.csv` by `src/findings.py`. The full write-up, with all tables and caveats,
is [`results/findings.md`](results/findings.md).

**Short answer:** on NASA, a fixed random forest is hard to beat. The physics-informed
model wins only on B0006, whose late life lies below every training cell's capacity
range. Adding the SEI term made results worse on every test cell. On Oxford, RF has the
lowest RMSE on 5 of 8 cells and the lowest mean. Differences between models there are a
few mAh, often within the seed spread.

## Main results

RMSE in Ah, mean ± std over 5 seeds, leave-one-cell-out.

### NASA PCoE (B0005/6/7/18): next-cycle capacity

| model | B0005 | B0006 | B0007 | B0018 |
|---|---|---|---|---|
| v2 Causal LSTM | 0.062 ± 0.012 | 0.101 ± 0.022 | 0.060 ± 0.011 | 0.052 ± 0.003 |
| v2 Causal LSTM+Attn | 0.049 ± 0.013 | 0.067 ± 0.006 | 0.067 ± 0.009 | 0.058 ± 0.003 |
| v2 +L_mono | 0.049 ± 0.013 | 0.066 ± 0.006 | 0.067 ± 0.009 | 0.058 ± 0.003 |
| v2 +L_mono+L_sei | 0.059 ± 0.009 | 0.083 ± 0.015 | 0.079 ± 0.015 | 0.060 ± 0.004 |
| v2 Hybrid | 0.053 ± 0.019 | 0.088 ± 0.027 | 0.151 ± 0.020 | 0.061 ± 0.006 |
| Best baseline (model) | 0.033 ± 0.008 (GRU) | 0.080 ± 0.001 (RF) | 0.039 ± 0.007 (CNN) | 0.052 ± 0.003 (LSTM) |
| RF, physics_valid (fixed) | 0.043 ± 0.001 | 0.080 ± 0.001 | 0.040 ± 0.000 | 0.057 ± 0.000 |

"Best baseline" is chosen per test cell with hindsight, which favours the baseline.
The fixed RF is the fair single comparison.

### Oxford Dataset 1 (Cell1–8): next characterisation point (100 cycles ahead)

| model | Cell1 | Cell2 | Cell3 | Cell4 | Cell5 | Cell6 | Cell7 | Cell8 | mean |
|---|---|---|---|---|---|---|---|---|---|
| RF | 0.0018 ± 0.0001 | 0.0096 ± 0.0001 | 0.0014 ± 0.0000 | 0.0048 ± 0.0000 | 0.0026 ± 0.0001 | 0.0029 ± 0.0001 | 0.0059 ± 0.0000 | 0.0026 ± 0.0000 | 0.0040 |
| GRU | 0.0031 ± 0.0003 | 0.0081 ± 0.0001 | 0.0022 ± 0.0003 | 0.0070 ± 0.0004 | 0.0023 ± 0.0002 | 0.0053 ± 0.0002 | 0.0076 ± 0.0005 | 0.0056 ± 0.0004 | 0.0052 |
| Causal LSTM+Attn | 0.0016 ± 0.0001 | 0.0081 ± 0.0003 | 0.0016 ± 0.0004 | 0.0056 ± 0.0024 | 0.0021 ± 0.0003 | 0.0033 ± 0.0004 | 0.0084 ± 0.0017 | 0.0046 ± 0.0006 | 0.0044 |
| +L_mono | 0.0015 ± 0.0001 | 0.0081 ± 0.0003 | 0.0016 ± 0.0004 | 0.0062 ± 0.0018 | 0.0021 ± 0.0003 | 0.0033 ± 0.0004 | 0.0085 ± 0.0017 | 0.0046 ± 0.0006 | 0.0045 |

As a share of the 0.74 Ah nominal capacity, the mean over cells is 0.53% (RF), 0.59%
(Causal LSTM+Attn), 0.61% (+L_mono) and 0.70% (GRU). +L_mono has a lower mean RMSE than
RF on Cell1, Cell2 and Cell5. On Cell2, its `lam_mono = 0` version ties it (0.0081), so
that gain comes from the network rather than the physics term.

### NASA remaining useful life (EOL = 1.40 Ah), pooled over B0005/6/18 × 4 origin/fit combinations

| source | combinations with an EOL forecast | MAE (cycles) | share forecast too early | false EOL on B0007 (seeds) |
|---|---|---|---|---|
| Measured (oracle input) | 8/12 | 36.5 | 50% | 2/4 |
| RF (physics_valid) | 10/12 | 36.9 | 62% | 6/20 |
| v2 +L_mono | 8/12 | 48.4 | 75% | 5/20 |
| v2 Causal LSTM+Attn | 8/12 | 60.6 | 72% | 5/20 |

Even with the measured capacity as input, the extrapolation step is off by tens of cycles.

### Prediction intervals (split-conformal, nominal 90%)

These intervals follow [`PLAN_v3.md`](PLAN_v3.md), which was fixed before the run. Each
interval is ŷ ± q, where q is calibrated only on inner leave-one-cell-out residuals; the
test cell is never used. Cells differ and residuals are autocorrelated, so 90% is a
target, not a guarantee. Empirical coverage per test cell, mean ± std over 5 seeds:

| NASA | B0005 | B0006 | B0007 | B0018 | interval width (% of 2.0 Ah) |
|---|---|---|---|---|---|
| RF | 1.00 ± 0.00 | 0.67 ± 0.01 | 1.00 ± 0.00 | 0.93 ± 0.00 | 7.8–11.6% |
| v2 +L_mono | 0.97 ± 0.04 | 0.93 ± 0.04 | 1.00 ± 0.01 | 0.92 ± 0.02 | 10.5–13.9% |

| Oxford | Cell1 | Cell2 | Cell3 | Cell4 | Cell5 | Cell6 | Cell7 | Cell8 | interval width (% of 0.74 Ah) |
|---|---|---|---|---|---|---|---|---|---|
| RF | 1.00 ± 0.00 | 0.83 ± 0.02 | 1.00 ± 0.00 | 0.88 ± 0.02 | 1.00 ± 0.00 | 0.96 ± 0.00 | 0.44 ± 0.03 | 1.00 ± 0.00 | 1.3–2.0% |
| +L_mono | 1.00 ± 0.00 | 0.89 ± 0.02 | 1.00 ± 0.00 | 0.89 ± 0.13 | 1.00 ± 0.00 | 0.96 ± 0.00 | 0.67 ± 0.25 | 0.88 ± 0.12 | 1.5–2.4% |

- **Coverage drops where the test cell leaves the training range.** On B0006's 27 such
  targets, coverage is 0.56 (RF) and 0.79 ± 0.19 (+L_mono). On Oxford Cell2's 6, it is
  0.57 ± 0.09 (RF) and 0.50 ± 0.12 (+L_mono).
- **NASA EOL ranges.** The bands ŷ ± q are extrapolated with the RUL fits. Over the three
  uncensored cells × 4 origin/fit combinations, the true EOL falls inside the range in
  24/60 seed-cases for RF and 21/60 for +L_mono.
- **The ranges understate the error.** A constant shift moves only the fit's offset, so
  the range reflects the estimate uncertainty, not the extrapolation error.
- **B0007 false EOLs.** For B0007 (censored), the exponential fit still gives ranges
  that end within the observed life: RF 3/5 seeds at both origins, +L_mono 5/5 at
  origin 70.

The full per-cell tables are in section 11 of
[`results/findings.md`](results/findings.md). A one-seed dry run before the full run is
recorded in [`results/conformal_notes.md`](results/conformal_notes.md).

## Data (not included in this repository)

Download the raw data yourself and place it as below. `data/` is gitignored.

```
data/
  nasa/B0005.mat  B0006.mat  B0007.mat  B0018.mat
  oxford/Oxford_Battery_Degradation_Dataset_1.mat
  wltp/WLTP.csv            # only for the simulated EKF demo in stage 6
```

- **NASA PCoE Battery Data Set**: from the
  [NASA PCoE Data Set Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/),
  entry "Batteries" (direct link:
  <https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip>). Extract
  `B0005.mat`, `B0006.mat`, `B0007.mat` and `B0018.mat` from the archive into `data/nasa/`.
  Cite as: B. Saha and K. Goebel (2007). "Battery Data Set", NASA Prognostics Data
  Repository, NASA Ames Research Center, Moffett Field, CA.
- **Oxford Battery Degradation Dataset 1**: D. Howey and C. Birkl, University of Oxford
  (2017), [doi:10.5287/bodleian:KO2kdmYGg](https://doi.org/10.5287/bodleian:KO2kdmYGg),
  licensed under ODbL 1.0. Download `Oxford_Battery_Degradation_Dataset_1.mat` into
  `data/oxford/`.
- **WLTP speed trace**: not redistributed. Provide the WLTC Class 3b speed profile
  (1 Hz, 0–1800 s) as a CSV with columns `time_s,speed_kmh`. It is used only to generate
  a simulated load for the EKF convergence demo.

The files in `results/` derived from the Oxford dataset (`results/oxford_*`) are derived
data. They remain under the dataset's ODbL 1.0 licence, not the MIT licence of the code.

## Setup

Tested with Python 3.13.7 on Windows (CPU only).

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing each stage

Run from the repository root, in order. Every script writes to `results/`. Fixed seeds
(0–4) are used throughout. The neural stages cache each finished fit in
`results/*_cache/`; these caches are committed, so `--summarise-only` rebuilds the tables
without retraining, and an interrupted run resumes where it stopped.

| stage | command | what it does |
|---|---|---|
| 1 | `python src/load_nasa.py` | parse NASA .mat files: capacity per cycle, EOL, charge curves |
| 2 | `python src/features.py` | charge-curve health indicators; windows chosen by curve shape and coverage, never capacity |
| 3 | `python src/baselines.py` | RF, CNN, LSTM, GRU baselines, leave-one-cell-out |
| 4 | `python src/pidt_model.py` | first physics-informed model (BiLSTM, v1; kept for comparison) |
| 4b | `python src/pidt_v2.py` | causal LSTM+attention, nested leave-one-cell-out lambda selection |
| 5 | `python src/rul.py` | remaining useful life by extrapolating each model's capacity estimates |
| 6 | `python src/ekf_observer.py` | 2-RC model + adaptive EKF: SOC, R0 vs impedance, simulated WLTP demo, timing |
| 7 | `python src/load_oxford.py`<br>`python src/oxford_features.py`<br>`python src/oxford_models.py` | Oxford loader, features, and RF/GRU/causal LSTM+Attn/+L_mono (nested LOCO) |
| 8 | `python src/conformal.py` | split-conformal intervals for RF and +L_mono (inner leave-one-cell-out calibration), NASA EOL ranges; plan in `PLAN_v3.md` |
| — | `python src/findings.py` | regenerate `results/findings.md` from all results CSVs |

Stage 7 trains about 1,240 small networks, including the nested lambda search; set
`N_JOBS` at the top of each training script to match your core count. Results do not
depend on `N_JOBS`.

## Limitations

- **Few cells.** NASA has four cells of one chemistry, all at 24 °C, so each fold
  trains on three cells. The temperature dependence of the SEI term cannot be tested.
- **NASA EOL.** B0007 never reaches EOL (minimum 1.400 Ah), so it adds nothing to the
  end-of-life evaluation.
- **Extrapolation.** The one NASA case where physics helps (B0006) is also the only
  fold whose test cell fades below the training range. On Oxford, only Cell2's last few
  targets (6 of 51) fall below the lowest training target, so "physics helps when
  extrapolating" is tested on very few points.
- **Oxford gaps.** Characterisation points 1500, 1700, 3400, 4700 and 4900 are missing
  in every cell. Windows are not formed across gaps, so some recorded points are never
  targets, including Cell5's 0.456 Ah point at cycle 5000.
- **Spike threshold on Oxford.** The regeneration-spike threshold (95th percentile of
  measured changes) is about 0 Ah on Oxford, so a "spike" there means almost any
  predicted rise.
- **v1 tuning.** v1 lambdas were chosen on an overlapping validation split; v2
  replaced this with nested leave-one-cell-out. v1 is kept only for comparison.
- **Prediction intervals.** Coverage is empirical, because exchangeability does not
  hold. The width is constant along life (one q per test cell and seed), and the inner
  calibration models see one cell fewer than the outer model.
- **EKF.** The WLTP demo is simulated: truth and filter share the model structure, so
  it shows convergence, not accuracy on a real cell. Nothing was run on embedded
  hardware.

## Licence and citation

Code: MIT ([LICENSE](LICENSE)). Data: see the dataset licences above. To cite this
work, see [CITATION.cff](CITATION.cff).
