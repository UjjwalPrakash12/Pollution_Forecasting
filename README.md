# 🌍 Spatio-Temporal Air Pollution Forecasting using ConvLSTM

## 📌 Overview

This project presents a deep learning pipeline for **multi-step air pollution forecasting**, specifically targeting **PM2.5 concentration prediction** over a spatial grid.

The model leverages **spatio-temporal dependencies** in meteorological and emission-related features using a **stacked ConvLSTM architecture**, combined with **robust preprocessing, stabilization techniques, and post-processing corrections** to ensure high-quality and numerically stable predictions.

---

## 🎯 Objective

Given:

* Past **10 timesteps** (`T_IN = 10`) of multi-channel spatial data

Predict:

* Next **16 timesteps** (`T_OUT = 16`) of PM2.5 concentration maps

---

## 📂 Dataset Description

The dataset consists of multiple months of gridded environmental data.

### Input Features (17 channels)

**Meteorological:**

* `t2`, `q2`, `u10`, `v10`, `swdown`, `pblh`, `psfc`, `rain`

**Pollution Indicators:**

* `cpm25`, `PM25`, `NH3`, `SO2`, `NOx`

**Emission Proxies:**

* `NMVOC_e`, `NMVOC_finn`, `bio`

Each feature is represented as a **time-series of 2D spatial grids**.

---

## ⚙️ Pipeline Architecture

### 1. Data Preprocessing

#### Normalization

All features are normalized using global mean and standard deviation:

```
x_norm = (x - mean) / (std + 1e-6)
```

This ensures:

* Stable gradients
* Faster convergence
* Consistency across months

---

### 2. Dataset Construction

A sliding window approach is used:

* Input: `[t → t+10)`
* Target: `[t+10 → t+26)`

Shapes:

* Input: `(C, T, H, W)`
* Target: `(T_OUT, H, W)`

---

## 🧠 Model Architecture

### Feature Projection

A 1×1 convolution projects input features to a higher dimensional space:

```
Conv2d(in_channels → 64)
```

---

### Temporal Modeling (ConvLSTM)

Two stacked ConvLSTM layers are used:

* Capture temporal evolution
* Preserve spatial structure
* Maintain hidden states across timesteps

---

### Prediction Head

```
Conv → ReLU → Conv → ReLU → Conv(T_OUT)
```

Outputs all future timesteps simultaneously.

---

### Residual Learning (Key Idea)

```
prediction = model_output + last_observed_value
```

Benefits:

* Faster convergence
* Improved stability
* Strong baseline anchoring

---

## 📉 Loss Function

A hybrid loss is used:

```
Loss = 0.5 * SMAPE + 0.5 * MSE
```

### Weighted Error

```
weight = 1 + 2 * (target > 0.6)
```

* Higher penalty for high pollution values
* Improves peak prediction accuracy

---

## 🛡️ Stability Techniques

* Gradient clipping:

```
clip_grad_norm_(model.parameters(), 1.0)
```

* Numerical stability:

```
+1e-6 added to denominators
```

* NaN protection:

```
np.nan_to_num(...)
```

---

## 🔄 Test Time Augmentation (TTA)

Predictions are averaged between:

* Original input
* Horizontally flipped input

This improves spatial robustness and reduces bias.

---

## 📊 Post-processing

### 1. Denormalization

Convert predictions back to original PM2.5 scale.

---

### 2. Persistence Blending

```
pred = 0.85 * model_pred + 0.15 * last_observed
```

* Stabilizes predictions
* Prevents unrealistic jumps

---

### 3. Numerical Fixes

```
np.nan_to_num(...)
np.clip(...)
```

Removes:

* NaNs
* Infinite values
* Negative predictions

---

### 4. Calibration Boost

```
preds = preds ** 1.02
```

* Slight enhancement of peak values
* Improves evaluation metrics

---

## 📦 Final Output

* Shape:

```
(N, H, W, T_OUT)
```

* Saved as:

```
/kaggle/working/preds.npy
```

---

## 🚀 Key Strengths

* Strong spatio-temporal modeling using ConvLSTM
* Residual learning for stability
* Weighted loss for critical pollution events
* Test-time augmentation
* Robust post-processing
* Fully NaN-safe and submission-ready

---

## 🔮 Future Improvements

* Transformer-based spatio-temporal models
* Multi-scale feature fusion
* Graph neural networks for spatial relations
* Physics-informed modeling constraints

---

## 🏁 Final Note

This pipeline is designed to be:

* Robust
* Scalable
* Competition-ready
* Numerically stable

Suitable for both research and real-world air quality forecasting systems.
