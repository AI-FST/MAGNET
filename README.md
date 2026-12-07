# MAGNET

MAGNET stands for **M**ulti-scale **A**daptive **G**ating **N**etwork with direc**T**ional optimization. It is an end-to-end framework for one-step-ahead financial time-series forecasting on noisy, non-stationary, multi-scale data. This repository accompanies the paper *Multi-Scale Financial Time-Series Forecasting with Structured Fusion and Direction-Aware Optimization*.

## Overview

Financial series contain persistent trends, periodic fluctuations, and abrupt high-frequency movements whose relative importance changes across market regimes. MAGNET addresses three linked problems: scale entanglement in a single encoder, signal dilution under static multi-scale fusion, and the misalignment between symmetric numerical losses and direction-sensitive volatility-state objectives.

The model separates the input into trend and seasonal components before multi-scale encoding, connects the two scales with trend-guided modulation and context-adaptive reweighting, and trains the full pipeline with a hybrid objective that combines mean squared error (MSE) with a magnitude-weighted sign-alignment term.

## Method

### Trend-Seasonal Decomposition

The input sequence is decomposed with a moving-average kernel into a smooth trend component and a residual seasonal component before the two branches are encoded in parallel.

### Legendre Projection Trend Encoder (LPTE)

LPTE maintains a fixed-dimensional memory through a predefined Legendre projection recurrence, applies a frequency-enhanced layer that suppresses high-frequency noise, and maps the enhanced memory to the shared hidden space. The projection matrices are fixed and contain no trainable parameters.

### Multi-Period 2D Seasonal Encoder (MPSE)

MPSE discovers the dominant periods of the seasonal component with an FFT, folds the one-dimensional sequence into two-dimensional tensors, applies parallel two-dimensional Inception-style convolutions over intraperiod and interperiod axes, and adaptively aggregates the period-specific outputs by their spectral amplitudes.

### Trend-Guided Seasonal Modulation (TGSM)

TGSM generates an elementwise gate from trend features and multiplies it with seasonal features. Because the gate is computed from trend information alone, the macro state controls how strongly each local fluctuation counts without replacing the seasonal feature with trend content.

### Context-Adaptive Scale Reweighting (CASR)

CASR flattens the full trend and modulated-seasonal feature maps, predicts two softmax-normalized scale weights from the complete observation window, and returns their weighted sum as the fused representation.

### Direction-Aware Optimization

Training uses the hybrid objective `L = (1 - lambda) * MSE + lambda * MSAL`. The Magnitude-Weighted Sign-Alignment Loss (MSAL) scores sign agreement between the prediction and the standardized target, weighted by target magnitude. Its forward pass keeps the hard sign function, while backpropagation uses a straight-through estimator based on a smooth `tanh(tau * y_hat)` surrogate. Here "direction" means whether standardized log realized volatility is above or below its training mean, not the buy or sell direction of an asset return.

## Datasets

The primary financial evaluation uses four datasets that differ in asset class, sampling frequency, and volatility dynamics:

| Dataset | Sampling | Description |
|---|---|---|
| CSI 300 | Daily | China A-share market index covering 300 large, liquid stocks; includes the 2008 global financial crisis, 2015 A-share turbulence, and the 2020 COVID-19 shock |
| S&P 500 | Daily | US large-cap equity index based on daily closing prices from December 1927 to November 2020 |
| Nasdaq-100 | Daily | US index dominated by large technology companies, providing complementary volatility dynamics |
| Bitcoin | Minute | Continuously traded cryptocurrency with extreme volatility and limited conventional fundamental anchors |

For the financial task, the two input features are the seven-observation rolling log-variance proxy (`log_rv_rolling`) and the log return (`log_ret`). The target is the next-period `log_rv_rolling`. Samples are split chronologically into training, validation, and test sets. Features are standardized with training-set statistics only, so no future information enters preprocessing.

The Exchange, Traffic, and Weather benchmarks are included as auxiliary non-financial tests of cross-domain robustness. They retain their native forecasting targets and are evaluated with MSE, RMSE, MAE, and DA. For these datasets, DA is measured relative to the training-set target mean and is not assigned a financial volatility-state interpretation.

## Metrics

- MSE, RMSE, and MAE measure numerical accuracy; lower is better.
- Directional accuracy (DA) measures sign agreement in standardized target space; higher is better. It distinguishes high- and low-volatility states relative to the training mean and is not a return-direction accuracy.

## Main Results

MAGNET is compared with 15 recent baselines spanning representation and multi-scale forecasting, adaptation, objective design, foundation models, and diffusion models. Under the reported repeated-run protocol, MAGNET obtains the lowest MSE, RMSE, and MAE and the highest DA in all 28 dataset-metric comparisons across four financial and three auxiliary datasets.

Financial results are reported as mean +/- sample standard deviation over seeds 42, 43, and 45:

| Dataset | MSE | RMSE | MAE | DA (%) |
|---|---:|---:|---:|---:|
| Nasdaq-100 | 0.1188 +/- 0.0059 | 0.3446 +/- 0.0086 | 0.2426 +/- 0.0034 | 91.67 +/- 0.41 |
| CSI 300 | 0.2422 +/- 0.0225 | 0.4917 +/- 0.0228 | 0.3189 +/- 0.0151 | 94.32 +/- 0.75 |
| S&P 500 | 0.1134 +/- 0.0010 | 0.3368 +/- 0.0015 | 0.2350 +/- 0.0045 | 93.64 +/- 0.47 |
| Bitcoin | 0.1389 +/- 0.0042 | 0.3726 +/- 0.0057 | 0.2350 +/- 0.0147 | 93.17 +/- 0.52 |

Across the four financial datasets, the average relative reductions relative to the second-best baseline for each dataset and metric are 11.42% in MSE, 6.01% in RMSE, and 4.97% in MAE.

Auxiliary benchmark results under the same evaluation protocol are:

| Dataset | MSE | RMSE | MAE | DA (%) |
|---|---:|---:|---:|---:|
| Exchange | 0.2069 +/- 0.0007 | 0.4549 +/- 0.0007 | 0.2956 +/- 0.0112 | 91.49 +/- 0.66 |
| Traffic | 0.1923 +/- 0.0169 | 0.4382 +/- 0.0191 | 0.1769 +/- 0.0152 | 94.38 +/- 0.44 |
| Weather | 0.1567 +/- 0.0021 | 0.3958 +/- 0.0027 | 0.2703 +/- 0.0042 | 95.01 +/- 0.11 |

These comparisons are based on repeated-run means and do not establish statistical significance or invariance to alternative market periods, data splits, or hyperparameter settings.

## Ablation and Mechanism Analysis

- Removing LPTE-MPSE replaces the dual-branch encoder with a single-scale model, increasing MSE, RMSE, and MAE and reducing DA on all seven datasets.
- Removing TGSM-CASR replaces structured cross-scale fusion with direct concatenation. It also degrades all three error metrics and DA on every dataset.
- Removing MSAL trains with MSE alone. The MSE increase is largest on Bitcoin, Nasdaq-100, the S&P 500, and Exchange, whereas the complete model retains the highest DA on all seven datasets.
- The fusion-path comparison against Self-Attention, Cross-Attention, Joint Gating, and Scale-MoE yields average reductions of 15.11%, 8.03%, and 7.18% in MSE, RMSE, and MAE relative to the strongest alternative.
- The MSAL(w) objective improves all 28 dataset-metric results over a MADL(w) replacement, with average reductions of 22.06%, 11.80%, and 11.49% in MSE, RMSE, and MAE and DA gains of 0.41-3.16 percentage points.
- Wavelet energy-fidelity analysis shows that MAGNET preserves trend and detail-band energy near the target level, whereas the compared LSTM attenuates high- and medium-frequency detail bands.
- Randomly permuting TGSM gates breaks trend-seasonal temporal alignment and degrades numerical metrics on all four financial datasets.
- Loss-decile analysis separates the piecewise-constant forward MSAL score from its smooth straight-through surrogate gradient.

## Complexity and Sensitivity

Under the common CPU evaluation environment, MAGNET uses 136.8 MB of incremental peak CPU memory and 22.0 seconds per epoch. It is more memory-efficient than most baselines, but it is slower per epoch than 11 of the 16 evaluated models. FiLM and TimesNet use 115.4 MB and 103.7 MB and require 2.73 and 19.60 seconds per epoch, respectively. MAGNET has 629,028 trainable parameters, FiLM has 4,994, and TimesNet has 578,881.

The manuscript reports one-factor-at-a-time sensitivity analyses over the decomposition-kernel size `k_d`, the CASR hidden dimension `h`, and the MSAL weight `lambda`. Results remain broadly stable over moderate ranges of each hyperparameter. Removing MSE entirely (`lambda = 1`) degrades RMSE and directional accuracy, consistent with MSAL acting as a surrogate-augmented sign-alignment term rather than as a standalone point-loss replacement.

## Implementation Notes

The main reported experiments use input length 10, forecast horizon 1, hidden dimension 64, Legendre order 64, decomposition kernel 5, CASR hidden dimension 32, MSAL weight 0.5, dropout 0.1, and batch size 16. Models are trained for up to 100 epochs with AdamW and cosine-annealing learning-rate scheduling from 1e-4, with a validation-loss patience of 15 epochs. The reported seeds are 42, 43, and 45, and table entries report the mean and sample standard deviation across runs.

The current script loops over input lengths 5, 10, and 20 for the Nasdaq-100 example. Setting `SEQ_LENS = [10]` reproduces only the main input-length configuration.

## Quick Start

The script requires Python 3 with `numpy`, `pandas`, `torch`, and `scikit-learn`.

1. Set `FILE_PATH` near the top of `MAGNET.py` to the local Nasdaq-100 Excel file.
2. The workbook is read from `Sheet1` and must contain the `Trddt` and `Clsidx` columns.
3. Run:

```bash
python MAGNET.py
```

Per-run predictions, the full run summary, and the seed-level aggregate are written to the `results/` directory.

The implementation uses MSAL consistently for the proposed loss in its class names, configuration variables, evaluation fields, and output filenames. MADL appears only when referring to the external comparator.

## Repository Layout

```text
MAGNET/
|-- MAGNET.py                    model entry point and evaluation script
|-- README.md
|-- results/                     generated at runtime
`-- additional dataset-specific baseline scripts
```

`MAGNET.py` follows the manuscript protocol: chronological train/validation/test construction, training-set-only standardization, the dual-branch encoder, trend-guided fusion, and the hybrid MSE-MSAL objective. Data paths and hyperparameters are declared at the top of the script.
