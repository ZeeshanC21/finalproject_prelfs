# FleetGuard Predictive Maintenance System - Complete Technical Reference

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Every Graph and Visualization](#2-every-graph-and-visualization)
   - [Training Pipeline Plots](#a-training-pipeline-plots)
   - [Dashboard Visualizations](#b-dashboard-visualizations)
3. [All Metrics Explained](#3-all-metrics-explained)
4. [Deep Learning Concepts](#4-deep-learning-concepts)
   - [Model Architectures](#41-the-four-model-architectures)
   - [Key DL Techniques](#42-key-dl-techniques-used)
   - [Custom Loss Functions](#43-custom-loss-functions)
5. [Features and Data Pipeline](#5-features-and-data-pipeline)
6. [All Algorithms](#6-all-algorithms)
7. [Performance Summary](#7-performance-summary)
8. [System Architecture](#8-system-architecture)
9. [Configuration and Settings](#9-configuration-and-settings)

---

## 1. Project Overview

This project implements a comprehensive deep learning-based **predictive maintenance system** for aircraft turbofan engines using the **NASA C-MAPSS** (Commercial Modular Aero-Propulsion System Simulation) dataset.

The system includes:
- **4 priority neural network architectures** optimized for Remaining Useful Life (RUL) prediction
- **NASA asymmetric scoring** as the benchmark evaluation metric
- **Conservative ensemble prediction** designed for safety-critical aviation applications
- **Real-time Streamlit dashboard** with fleet monitoring, maintenance scheduling, and alerts
- **Real data flight simulator** using actual C-MAPSS test trajectories

**Tech Stack**: TensorFlow/Keras, Streamlit, Plotly, pandas, NumPy, scikit-learn

---

## 2. Every Graph and Visualization

The project contains **71+ unique visualizations** across two layers: **training pipeline plots** (matplotlib, 32 PNG files) and **dashboard visualizations** (Plotly + Streamlit, 39+ interactive charts).

---

### A. Training Pipeline Plots

These are generated during model training/evaluation by `src/evaluation/visualization.py` and saved as PNGs in the `outputs/` folder. There are **32 PNG files** (4 datasets x 4 models x 2 plot types).

---

#### Graph 1: Predicted vs Actual RUL Scatter Plot

| Property | Detail |
|----------|--------|
| **Type** | Scatter plot (matplotlib) |
| **X-axis** | True RUL (cycles) - ground truth from C-MAPSS labels |
| **Y-axis** | Predicted RUL (cycles) - model output |
| **Data** | `y_true` and `y_pred` arrays from validation set |
| **Key element** | Red dashed diagonal = perfect prediction line (y=x) |
| **Annotation** | R-squared score in top-left corner |

**Significance**: Points close to the diagonal mean the model is accurate. Spread above the line = overprediction (predicting too much remaining life), below = underprediction (missing failures). This is the single most important plot for judging model quality.

---

#### Graph 2: Error Distribution Histogram

| Property | Detail |
|----------|--------|
| **Type** | Histogram with density overlay |
| **X-axis** | Prediction Error (Predicted - True), in cycles |
| **Y-axis** | Density (normalized frequency) |
| **Data** | `errors = y_pred - y_true` |
| **Key elements** | Red vertical line at 0 (zero error), green line at mean error |
| **Statistics shown** | Mean error, Std deviation, Skewness |

**Significance**: A symmetric bell curve centered at 0 means unbiased predictions. Positive skew = tends to overpredict (safer in aviation). Negative skew = tends to underpredict (dangerous - could miss failures). The standard deviation shows prediction consistency.

---

#### Graph 3: Time Series Comparison (Sample)

| Property | Detail |
|----------|--------|
| **Type** | Dual line plot |
| **X-axis** | Sample index (random 300-sample subset) |
| **Y-axis** | RUL (cycles) |
| **Data** | Blue line = True RUL, Red line = Predicted RUL |

**Significance**: Shows how well the model tracks actual degradation over time. Gaps between lines reveal where the model struggles - typically at the extremes (very high or very low RUL values).

---

#### Graph 4: Training History (Loss Curves)

| Property | Detail |
|----------|--------|
| **Type** | Dual line plot with epoch markers |
| **X-axis** | Epoch number |
| **Y-axis** | Loss value (MSE) |
| **Data** | `history.history['loss']` (training), `history.history['val_loss']` (validation) |
| **Key element** | Green vertical line at best epoch (lowest validation loss) |

**Significance**: This is the most fundamental deep learning diagnostic plot. The gap between training and validation curves reveals **overfitting**. If training loss keeps dropping but validation loss rises, the model is memorizing training data instead of learning generalizable patterns. The best epoch marker shows when early stopping should trigger.

---

#### Graph 5: Error vs RUL Level Box Plot

| Property | Detail |
|----------|--------|
| **Type** | Box plot with viridis-colored boxes |
| **X-axis** | RUL range bins (0-13, 13-26, ..., 117-130) |
| **Y-axis** | Prediction error per bin |
| **Data** | Errors grouped into 10 RUL bins using `np.digitize` |
| **Colors** | Viridis colormap gradient across bins |

**Significance**: Reveals where the model is most/least accurate across the degradation lifecycle. Models typically struggle at extremes - high RUL (flat region before degradation starts) and very low RUL (rapid failure zone). The box width shows error variance at each stage. Critical for aviation: the leftmost boxes (low RUL, near failure) must have small error ranges.

---

#### Graph 6: Performance Metrics Summary (Text Panel)

| Property | Detail |
|----------|--------|
| **Type** | Formatted text box (no chart) |
| **Content** | RMSE, MAE, R-squared, MAPE, NASA Score, Early/Late prediction percentages, accuracy within +/-10/+/-20/+/-30 cycles |

**Significance**: Consolidates all numerical evaluation results into one readable panel for quick assessment.

---

#### Graph 7: Training Plots (4-panel, per model)

Generated by `src/models/final_models_training.py`, saved as `training_plots.png` per model.

| Subplot | Content | Significance |
|---------|---------|--------------|
| **Top-left** | Model Loss (training vs validation) | Same as Graph 4 - overfitting detection |
| **Top-right** | MAE over epochs (training vs validation) | Tracks absolute error improvement |
| **Bottom-left** | Learning Rate Schedule (log scale Y-axis) | Shows ReduceLROnPlateau callback - each step-down = plateau detected |
| **Bottom-right** | MAPE over epochs or NASA Score | Percentage error tracking |

---

#### Graph 8: Fleet Health Dashboard (4-panel)

| Subplot | Type | Data |
|---------|------|------|
| **Top-left** | RUL Distribution Histogram | All engine RUL values, mean line |
| **Top-right** | Health Status Pie Chart | Critical/Warning/Healthy/New counts |
| **Bottom-left** | Aircraft Rankings Horizontal Bar | Top critical + top healthy, color-coded |
| **Bottom-right** | Confidence vs RUL Scatter | RdYlGn colormap, shows reliability |

---

#### Graph 9: Model Comparison (4-panel)

| Subplot | Type | Data |
|---------|------|------|
| **Top-left** | RMSE Bar Chart | RMSE per model (sky blue) |
| **Top-right** | R-squared Bar Chart | R-squared per model (light green) |
| **Bottom-left** | NASA Score Bar Chart | NASA Score per model (salmon) |
| **Bottom-right** | Prediction Bias Grouped Bars | Early vs Late prediction % per model |

---

#### Graph 10: Maintenance Schedule Analysis (2-panel)

| Subplot | Type | Data |
|---------|------|------|
| **Left** | Priority Distribution Pie | High/Medium/Low priority counts |
| **Right** | Maintenance Timeline Gantt | Horizontal bars showing start/end dates by aircraft |

---

#### Generated PNG Files (32 total)

For each of the 4 datasets (FD001-FD004) and 4 models (lstm_autoencoder, gru_lstm, multi_branch, resnet_lstm):
- `outputs/{dataset}/{model}/models/{model}_model_artifacts/training_plots.png`
- `outputs/{dataset}/{model}/plots/rul_prediction_-_{model}_comprehensive.png`

---

### B. Dashboard Visualizations

These are **interactive** Plotly + Streamlit charts rendered in a dark aviation cockpit theme.

**Color Scheme Constants**:
```
Background:  #0f1923 (dark navy)
Panel:       #131f2e (dark blue-grey)
Border:      #1a3a5c (steel blue)
Cyan:        #00d4ff (primary accent)
Text:        #7eb8da (muted blue)
Text Light:  #e0f0ff (bright blue-white)
Green:       #00ff88 (healthy/positive)
Amber:       #ffa500 (warning)
Red:         #ff4444 (critical/danger)
Font:        Courier New (monospace)
```

---

#### Executive Summary Page (10 visualizations)

| # | Chart | Type | Data Source | Purpose |
|---|-------|------|-------------|---------|
| 1 | HUD Metric Cards | Custom HTML | Fleet state | KPI overview: health %, availability %, cost, RMSE |
| 2 | Fleet Health Donut | `go.Pie` (hole=0.55) | Engine health counts | Distribution: Healthy/Warning/Critical with center total |
| 3 | RUL Distribution | `go.Histogram` (15 bins) | All engine RUL values | Distribution shape with warning (80) and critical (30) threshold lines |
| 4 | Cost Breakdown | `go.Bar` (horizontal) | Cost calculations | Emergency ($10k), Scheduled ($5k), Inspection ($500) per engine category |
| 5 | Model RMSE Comparison | `go.Bar` | DATASET_INFO model_performance | Best model highlighted in cyan; lower is better |
| 6 | Model R-squared Comparison | `go.Bar` | R-squared from training | Color-coded: green (>=0.8), amber (>=0.7), red (<0.7) |
| 7 | Performance Table | `pd.DataFrame` | Model metrics | Rank, RMSE, MAE, R-squared, Weight for each model |
| 8 | Ensemble Scatter | `go.Scatter` | Live predictions vs actual | Validates real model predictions against ground truth |
| 9 | Prediction Error Bars | `go.Bar` | Per-engine absolute error | Green (<10), amber (10-20), red (>20 cycles) |
| 10 | Validation Table | `pd.DataFrame` | Ensemble results | Engine-by-engine: Actual, Predicted, Error, Confidence, Agreement, Best Model |

---

#### Fleet Overview Page (7 visualizations)

| # | Chart | Type | Data | Purpose |
|---|-------|------|------|---------|
| 11 | KPI Row | `st.metric` | Fleet aggregates | Dataset, engine count, avg RUL, availability |
| 12 | Engine Health Matrix | HTML grid | All engines | Colored tiles (green/amber/red), red border if anomaly |
| 13 | Stacked RUL Histogram | `go.Histogram` | RUL by status | Distribution stacked by health category |
| 14 | Health Status Donut | `go.Pie` (hole=0.5) | Status counts | Percentage breakdown |
| 15 | Cycle vs RUL Scatter | `go.Scatter` | Engine state | Traces per health status; shows age vs remaining life |
| 16 | Degradation Rate Bars | `go.Bar` | Per-engine deg rate | Sorted descending with fleet average line |
| 17 | Engine Detail Table | `st.dataframe` | Full engine data | RUL, Cycle, Status, Deg Rate, Flights, Anomaly |

---

#### Flight Operations Page (7 visualizations)

| # | Chart | Type | Data | Purpose |
|---|-------|------|------|---------|
| 18 | Ops Summary HUD | Custom HTML | Fleet state | Total, Available, Grounded, Readiness %, Avg RUL |
| 19 | Dispatch Board | HTML table | Engine dispatch rules | CLEARED (green), RESTRICTED (orange), GROUNDED (red) |
| 20 | Dispatch Status Donut | `go.Pie` (hole=0.55) | Dispatch counts | Flyability distribution |
| 21 | RUL by Engine Bars | `go.Bar` | Engine RUL | Color-coded with threshold lines |
| 22 | Cycle vs RUL by Dispatch | `go.Scatter` | Engine state | Three traces: cleared/restricted/grounded |
| 23 | Risk Score Bars | `go.Bar` | `deg_rate / RUL` | Identifies highest-risk engines |
| 24 | Recommendation Cards | Custom HTML | Rule-based logic | Priority-colored action items |

---

#### Maintenance Scheduling Page (16 visualizations)

| # | Chart | Type | Data | Purpose |
|---|-------|------|------|---------|
| 25 | Scheduling KPIs | `st.metric` | Fleet state | Critical/Warning/Healthy counts, Avg RUL |
| 26 | Enhanced Gantt Chart | `go.Bar` (horizontal + base) | Schedule items | Timeline with color-coded maintenance types and "NOW" line |
| 27 | Schedule Summary | `st.metric` | Schedule totals | Total items, critical tasks, total hours, total cost |
| 28 | Schedule Density | `st.markdown` | Calculated | Tasks/day, span, peak hours |
| 29 | Priority Distribution | `st.markdown` | Calculated | High priority %, avg score, proactive ratio |
| 30 | Detailed Schedule Table | `pd.DataFrame` | Schedule items | Red/orange row highlighting by priority |
| 31 | Bay Availability Bars | `go.Bar` | Resource state | Green (available) / Red (occupied) per bay |
| 32 | Team Availability Bars | `go.Bar` | Resource state | Green (available) / Red (assigned) per team |
| 33 | Maintenance Type Pie | `go.Pie` | Type counts | Emergency/Corrective/Predictive/Preventive distribution |
| 34 | Priority Score Histogram | `go.Histogram` (10 bins) | Priority scores | Distribution of urgency |
| 35 | Cost by Type Bars | `go.Bar` | Cost breakdown | Financial impact per maintenance category |
| 36 | Resource Utilization KPIs | `st.metric` | Calculated | Bay %, Team %, Schedule Efficiency % |
| 37 | Monthly Calendar | Custom HTML grid | Schedule dates | Days with maintenance highlighted |
| 38 | Upcoming 7-Day Expanders | `st.expander` | Near-term items | Detailed upcoming actions |
| 39 | Resource Conflicts | `st.expander` | Conflict detection | Identifies scheduling collisions |
| 40 | Configuration Sliders | `st.slider` | User input | Horizon (7-90 days), priority threshold |

---

#### Alerts and Notifications Page (8 visualizations)

| # | Chart | Type | Data | Purpose |
|---|-------|------|------|---------|
| 41 | Alert Summary Cards | Custom HTML | Alert counts | Total, Critical, High, Warning, Info |
| 42 | Alert Health Bar | Custom HTML | Calculated | % critical/high alerts, fleet urgency |
| 43 | Alert Filter Controls | `st.multiselect` | Severity options | Filter and sort alerts |
| 44 | Alert Detail Cards | `st.expander` | Individual alerts | Message, action, RUL progress bar, Acknowledge button |
| 45 | Alert Trends Area Chart | `go.Scatter` (stacked fill) | `alert_history` | Time series of alert volume by severity |
| 46 | Alert Config Inputs | `st.number_input` | Thresholds | Critical RUL, warning RUL, degradation rate |
| 47 | Notification Checkboxes | `st.checkbox` | Channel config | Email, SMS, Dashboard, Slack per priority |
| 48 | Recipients Table | `st.data_editor` | Editable | Role, Email, alert subscriptions |

---

#### System Performance Page (12 visualizations)

| # | Chart | Type | Data | Purpose |
|---|-------|------|------|---------|
| 49 | Model Performance KPIs | `st.metric` | Best model stats | Best Model name, RMSE, R-squared, Avg R-squared |
| 50 | RMSE and MAE Grouped Bars | `go.Bar` (grouped) | Model metrics | Side-by-side RMSE (solid) and MAE (transparent) |
| 51 | R-squared Horizontal Bars | `go.Bar` (horizontal) | R-squared scores | Model-colored bars, range [0,1] |
| 52 | Cross-Dataset Table | `pd.DataFrame` | All datasets | Best model, RMSE, R-squared, conditions, faults per dataset |
| 53 | RMSE Radar Chart | `go.Scatterpolar` (fill) | RMSE across datasets | 4 models x 4 datasets on polar axes |
| 54 | Architecture Details Table | `pd.DataFrame` | Model config | Rank, key, RMSE, MAE, R-squared, weight |
| 55 | Ensemble Weight Donut | `go.Pie` (hole=0.55) | Weights | Each model's contribution to ensemble |
| 56 | Data Quality Gauge | `go.Indicator` (gauge) | Quality score | 0-100%, bands: red (0-40), orange (40-70), green (70-100) |
| 57 | Live Quality KPIs | `st.metric` | Fleet data | Engine count, Mean RUL, Spread, Quality Score |
| 58 | Live Accuracy KPIs | `st.metric` | Prediction history | Count, Live RMSE, Live MAE, Live R-squared |
| 59 | Per-Model Breakdown Table | `pd.DataFrame` | Model-level stats | Predictions, RMSE, MAE, Mean Bias per model |
| 60 | Training RMSE Bars | `go.Bar` | Training metrics | Fallback static reference |

---

#### Engine Details Page (8 visualizations)

| # | Chart | Type | Data | Purpose |
|---|-------|------|------|---------|
| 61 | Engine Status Card | Custom HTML | Selected engine | Engine ID (ENG-XXX), colored border by status |
| 62 | RUL Gauge | `go.Indicator` (gauge) | `engine.current_rul` | 0-130 scale; bands: red (0-30), orange (30-80), green (80-130) |
| 63 | RUL Projection Line | `go.Scatter` (fill) | Projected RUL | 50-cycle lookahead using degradation rate |
| 64 | Sensor Reading Cards | Custom HTML (4 tabs) | `engine.sensor_readings` | Temperature, Pressure, Speed, Performance sensors |
| 65 | Model Predictions Bars | `go.Bar` | All 4 model outputs | Individual predictions with ensemble line and actual RUL reference |
| 66 | Predictions Table | `pd.DataFrame` | Model details | RUL, Error, Confidence %, Inference Time per model |
| 67 | Maintenance Recommendation | Custom HTML | Rule-based | Color-coded action: Ground/Schedule/Continue |
| 68 | Operating Settings Cards | Custom HTML | Engine state | Altitude, Mach, TRA |

---

#### Plotly Chart Type Summary

| Chart Type | Count | Where Used |
|------------|-------|------------|
| `go.Pie` (Donut/Pie) | 8 | Fleet health, dispatch, maintenance type, ensemble weights |
| `go.Histogram` | 4 | RUL distribution, priority scores |
| `go.Bar` | 18+ | RMSE/MAE comparison, costs, degradation rates, risk scores, availability |
| `go.Scatter` | 4 | Cycle vs RUL, predictions vs actual, alert trends (as area) |
| `go.Indicator` (Gauge) | 2 | RUL gauge, data quality gauge |
| `go.Scatterpolar` (Radar) | 1 | Cross-dataset RMSE comparison |
| Custom HTML/CSS | 15+ | HUD metrics, dispatch board, engine grid, alert cards, recommendations |

---

## 3. All Metrics Explained

### 3.1 Regression Metrics

| Metric | Formula | Range | Target | Significance |
|--------|---------|-------|--------|-------------|
| **RMSE** | `sqrt(mean((y_true - y_pred)^2))` | [0, inf) | < 20 cycles | Primary error metric. Penalizes large errors more than MAE due to squaring. Units = cycles. |
| **MAE** | `mean(abs(y_true - y_pred))` | [0, inf) | < 15 cycles | Average absolute error. More robust to outliers than RMSE. |
| **R-squared** | `1 - sum((y_true-y_pred)^2) / sum((y_true-mean)^2)` | (-inf, 1] | > 0.80 | Proportion of variance explained. 0.87 = model explains 87% of RUL variation. |
| **MAPE** | `100 * mean(abs(y_true-y_pred) / abs(y_true+epsilon))` | [0, inf) | < 25% | Scale-independent percentage error. |
| **MASE** | `MAE / mean(abs(delta_y_true))` | [0, inf) | < 1.0 | Compared to naive forecast. < 1.0 = better than just predicting previous value. |
| **Pearson rho** | `Cov(y_true,y_pred) / (sigma_true * sigma_pred)` | [-1, 1] | > 0.90 | Linear correlation strength between predictions and truth. |

---

### 3.2 NASA Asymmetric Scoring Function

This is the **official NASA C-MAPSS benchmark metric** and the most important evaluation measure in this project.

**Formula:**
```
d = y_pred - y_true

For each sample i:
  If d < 0 (LATE prediction - missed failure):
      score_i = exp(-d / 10) - 1

  If d >= 0 (EARLY prediction - unnecessary maintenance):
      score_i = exp(d / 13) - 1

NASA_Score = (1/N) * sum(score_i)
```

**Why Asymmetric:**

In aviation, a **late prediction** (the engine fails before you predicted it would) is **catastrophic** - potential loss of life, aircraft, and massive liability. An **early prediction** (scheduling maintenance too soon) only costs money for unnecessary downtime.

The formula penalizes late predictions with a steeper exponential (s1=10 vs s2=13):

| Error Magnitude | Late Score (exp(-d/10)-1) | Early Score (exp(d/13)-1) | Late Penalty vs Early |
|-----------------|---------------------------|---------------------------|-----------------------|
| 5 cycles | 0.65 | 0.47 | 1.38x more |
| 10 cycles | 1.72 | 1.15 | 1.49x more |
| 15 cycles | 3.48 | 2.17 | 1.60x more |
| 20 cycles | 6.39 | 3.67 | 1.74x more |
| 30 cycles | 19.09 | 9.01 | 2.12x more |

**Target**: NASA Score < 300 (lower is better; 0 = perfect)

---

### 3.3 Prognostic Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **Accuracy +/-10** | % predictions within 10 cycles of truth | > 50% |
| **Accuracy +/-20** | % predictions within 20 cycles | > 75% |
| **Accuracy +/-30** | % predictions within 30 cycles | > 90% |
| **Early Pred %** | % overpredictions (predict more life than actual) | 45-55% ideal |
| **Late Pred %** | % underpredictions (miss degradation) | Minimize this |
| **Reliable Pred %** | Predictions with < 10% relative error | > 40% |
| **Mean Error** | Average signed error (+ = early bias, - = late bias) | Close to 0 |
| **Std Error** | Standard deviation of errors | Low as possible |
| **Max Error** | Worst single prediction error | < 80 cycles |
| **Median AE** | Median absolute error (robust to outliers) | < 12 cycles |

---

### 3.4 Confidence and Quality Metrics

| Metric | Formula | Purpose |
|--------|---------|---------|
| **Model Confidence** | `(1 - RMSE/130) * (1 - 0.3 * padding_ratio)` | Per-model prediction reliability [0, 1] |
| **Ensemble Confidence** | `weighted_conf * (0.5 + 0.5 * agreement)` | Combined reliability score [0, 1] |
| **Model Agreement** | `1 / (1 + std(predictions) / mean(predictions))` | How much models agree (coefficient of variation based) |
| **Data Quality** | `1 - avg_padding / sequence_length` | How much real data vs zero-padding [0, 1] |

---

### 3.5 Maintenance Decision Metrics

```
Maintenance threshold: 30 cycles

True Positive (TP):  Correctly predicted maintenance needed
False Positive (FP): Unnecessarily scheduled maintenance
True Negative (TN):  Correctly predicted no maintenance needed
False Negative (FN): MISSED maintenance need (CRITICAL - most dangerous)

Precision = TP / (TP + FP)        -> How many flagged engines truly need maintenance
Recall    = TP / (TP + FN)        -> How many engines needing maintenance were caught
F1-Score  = 2 * Precision * Recall / (Precision + Recall)

Evaluated at thresholds: 20, 30, 50 cycles
```

---

## 4. Deep Learning Concepts

### 4.1 The Four Model Architectures

---

#### Architecture 1: LSTM Autoencoder (Best on FD001)

```
INPUT (50 timesteps, 24 features)
    |
    v
[ENCODER]
    LSTM(128 units, return_sequences=True) --> BatchNorm
    LSTM(64 units, return_sequences=True)  --> BatchNorm
    |
    v
[BOTTLENECK]
    LSTM(32 units, return_sequences=False) --> BatchNorm
    |                                          |
    | (32-dim compressed representation)       |
    v                                          v
[RUL PREDICTION HEAD]                    [Anomaly Detection]
    Dense(64, ReLU) --> BatchNorm            (reconstruction error)
    Dropout(0.3)
    Dense(32, ReLU) --> BatchNorm
    Dropout(0.2)
    Dense(16, ReLU)
    Dense(1, Linear) --> RUL OUTPUT
```

**Key Concepts:**

- **Autoencoder**: An architecture that compresses input into a low-dimensional "bottleneck" representation, then reconstructs. Forces the network to learn the most essential features of engine degradation.
- **Bottleneck (32-dim)**: Compresses 50x24=1200 input values into just 32 numbers. These 32 numbers capture the "essence" of engine health.
- **Dual Purpose**: The bottleneck features feed a RUL prediction head, but reconstruction error can also serve as an anomaly score - if the autoencoder can't reconstruct the input well, the engine is in an unusual/anomalous state.

**Training Config**: Adam optimizer (lr=5e-4), 150 epochs, batch size 64, early stopping patience 30, gradient clipping 0.5

**Why Best on FD001**: FD001 has single operating condition and single fault mode. The bottleneck efficiently captures this simpler degradation pattern without needing complex multi-scale processing.

---

#### Architecture 2: GRU-LSTM Hybrid (Best on FD003, FD004 - Novel Contribution)

```
INPUT (50 timesteps, 24 features)
    |
    v
[STAGE 1: GRU Feature Extraction - Efficient]
    GRU(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)
    BatchNormalization
    GRU(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)
    BatchNormalization
    |
    v
[STAGE 2: Bidirectional LSTM - Deep Temporal Memory]
    BiLSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)
    BatchNormalization
    BiLSTM(64 -> 128 output, return_sequences=False, dropout=0.2, recurrent_dropout=0.2)
    BatchNormalization
    |
    v
[STAGE 3: Dense Prediction Head]
    Dense(128, ReLU) --> BatchNorm --> Dropout(0.4)
    Dense(64, ReLU)  --> BatchNorm --> Dropout(0.3)
    Dense(32, ReLU)  --> Dropout(0.2)
    Dense(1, Linear) --> RUL OUTPUT
```

**Key Concepts:**

- **GRU (Gated Recurrent Unit)**: Has 2 gates (reset, update) vs LSTM's 3 gates (input, forget, output). ~30% fewer parameters and faster training. The reset gate decides how much past information to forget; the update gate controls how much new information to incorporate.
- **LSTM (Long Short-Term Memory)**: Has explicit cell state that acts as a "conveyor belt" for information. The forget gate can selectively erase cell state, input gate adds new info, output gate filters what to expose. Better at capturing very long-term dependencies.
- **Hybrid Strategy**: GRU first for efficient feature extraction (fast learning of common patterns), then LSTM for fine-grained temporal modeling (precise degradation tracking).
- **Bidirectional Processing**: `BiLSTM(128)` produces 256-dim output (128 forward + 128 backward). Processes the sequence left-to-right AND right-to-left simultaneously, capturing degradation patterns from both temporal directions.

**Training Config**: Adam optimizer (lr=1e-3), 120 epochs, batch size 64, early stopping patience 25, gradient clipping 1.0

**Why Best on FD003/FD004**: Multi-fault datasets require both efficiency (GRU handles diverse patterns quickly) and deep memory (BiLSTM captures complex temporal dependencies across fault types). The hybrid architecture excels where no single recurrent type dominates.

---

#### Architecture 3: Multi-Branch CNN-LSTM (Multi-Scale Sensor Fusion)

```
INPUT (50 timesteps, 24 features)
    |
    +---> [BRANCH 1: Short-term Patterns (kernel=3)]
    |         Conv1D(48, k=3, ReLU, padding='same') --> BatchNorm
    |         Conv1D(48, k=3, ReLU, padding='same') --> BatchNorm
    |         MaxPooling1D(pool=2)
    |         LSTM(64, dropout=0.2)                         --> 64-dim
    |
    +---> [BRANCH 2: Medium-term Patterns (kernel=5)]
    |         Conv1D(48, k=5, ReLU, padding='same') --> BatchNorm
    |         Conv1D(48, k=5, ReLU, padding='same') --> BatchNorm
    |         MaxPooling1D(pool=2)
    |         LSTM(64, dropout=0.2)                         --> 64-dim
    |
    +---> [BRANCH 3: Long-term Patterns (kernel=7)]
              Conv1D(48, k=7, ReLU, padding='same') --> BatchNorm
              Conv1D(48, k=7, ReLU, padding='same') --> BatchNorm
              MaxPooling1D(pool=2)
              LSTM(64, dropout=0.2)                         --> 64-dim
    |
    v
[FUSION]
    Concatenate --> 192-dimensional feature vector
    Dense(192, ReLU) --> BatchNorm --> Dropout(0.4)
    Dense(96, ReLU)  --> BatchNorm --> Dropout(0.3)
    Dense(48, ReLU)  --> Dropout(0.2)
    Dense(1, Linear) --> RUL OUTPUT
```

**Key Concepts:**

- **Conv1D on Time Series**: Unlike image 2D convolutions, 1D convolution slides a kernel along the temporal axis only. A Conv1D(48, k=3) learns 48 different 3-cycle degradation signatures (e.g., sudden temperature spikes, pressure drops).
- **Multi-Scale Extraction**: Kernel size 3 captures 3-cycle patterns (sudden spikes), kernel 5 captures medium trends (gradual shifts over 5 cycles), kernel 7 captures slow degradation (7-cycle trends). Inspired by Inception networks in image classification.
- **MaxPooling1D**: Downsamples the temporal dimension by keeping only the maximum value in each pool window. Reduces computation while retaining the most important features.
- **Late Fusion**: Each branch independently learns temporal features at its scale, then the concatenated 192-dim vector combines all scales for the final prediction.

**Training Config**: Adam optimizer (lr=1e-3), 120 epochs, batch size 64, early stopping patience 25, gradient clipping 0.5

---

#### Architecture 4: ResNet-LSTM (Best on FD002 - Maximum Accuracy)

```
INPUT (50 timesteps, 24 features)
    |
    v
[INITIAL FEATURE EXTRACTION]
    Conv1D(64, k=3, ReLU, padding='same') --> BatchNorm
    |
    v
[RESIDUAL BLOCK 1]
    +---> Conv1D(64, k=3, ReLU, padding='same') --> BatchNorm
    |     Conv1D(64, k=3, padding='same') --> BatchNorm
    |                    |
    +-----(identity)-----+ (SKIP CONNECTION: Add input directly to output)
    |
    v
    ReLU --> Dropout(0.2)
    |
    v
[RESIDUAL BLOCK 2]  (same structure as Block 1)
    |
    v
[RESIDUAL BLOCK 3]  (same structure as Block 1)
    |
    v
[LSTM TEMPORAL PROCESSING]
    LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)
    LSTM(64, return_sequences=False, dropout=0.2, recurrent_dropout=0.2)
    |
    v
[DENSE HEAD]
    Dense(128, ReLU) --> BatchNorm --> Dropout(0.3)
    Dense(64, ReLU)  --> Dropout(0.2)
    Dense(1, Linear) --> RUL OUTPUT
```

**Key Concepts:**

- **Residual Connections (Skip Connections)**: The defining innovation. `Output = F(x) + x`. The block only needs to learn the *residual* (the difference from identity). Even if all Conv layers had zero weights, the signal still passes through the identity shortcut. This solves vanishing gradients in deep networks.
- **Why Residual Learning Works**: In standard deep networks, gradients shrink exponentially as they backpropagate through many layers, making early layers nearly untrainable. Skip connections provide a gradient "highway" - gradients flow directly back through the addition operation.
- **CNN then LSTM**: The 3 residual blocks extract hierarchical spatial/temporal features from the sensor data, then LSTM processes these features sequentially to capture long-term degradation trends.

**Training Config**: Adam optimizer (lr=1e-3), 120 epochs, batch size 128, early stopping patience 25, gradient clipping 1.0

**Why Best on FD002**: FD002 has 6 operating conditions creating complex, multi-modal sensor distributions. The depth from 3 residual blocks provides enough representational capacity to disentangle operating condition effects from actual degradation.

---

### 4.2 Key DL Techniques Used

#### Batch Normalization
- **Applied**: After every recurrent and convolutional layer
- **Formula**: `X_norm = (X - batch_mean) / sqrt(batch_var + epsilon)`, then `X_out = gamma * X_norm + beta` (learnable scale and shift)
- **Benefits**: Enables higher learning rates, faster convergence, acts as mild regularizer, reduces internal covariate shift (each layer sees stable input distributions)

#### Dropout Regularization
- **Rates**: 0.2 in recurrent layers, 0.3-0.4 in dense layers
- **Mechanism**: Randomly zeroes neurons during training with probability p. During inference, all neurons active (outputs scaled by 1-p)
- **Purpose**: Prevents co-adaptation of neurons, forces the network to learn redundant representations, acts as implicit model averaging
- **Recurrent Dropout (0.2)**: Applied to connections between timesteps within LSTM/GRU cells, not between layers. Prevents temporal overfitting where the model relies too heavily on specific timestep connections

#### Gradient Clipping (clipnorm=1.0)
- **Problem Solved**: Exploding gradients in RNNs. When processing long sequences, gradients can multiply exponentially during backpropagation through time (BPTT)
- **Mechanism**: If the L2 norm of all gradients exceeds clipnorm, scale them down: `grad_clipped = grad * (clipnorm / ||grad||)`
- **Values Used**: 1.0 for most models, 0.5 for multi-branch and autoencoder (more conservative)

#### Early Stopping
- **Monitor**: Validation loss (`val_loss`)
- **Patience**: 20-30 epochs depending on architecture
- **Restore Best Weights**: Yes - when stopped, loads the weights from the epoch with lowest validation loss
- **Min Delta**: 1e-4 (improvement must exceed this to count)
- **Purpose**: Prevents overfitting by stopping training when the model starts memorizing training data

#### ReduceLROnPlateau
- **Trigger**: Validation loss doesn't improve for `patience` epochs
- **Action**: `lr_new = lr_old * factor` (factor = 0.5-0.7)
- **Minimum LR**: 1e-7 to 1e-8
- **Cooldown**: 5 epochs after reduction before checking again
- **Purpose**: When the model reaches a plateau, reducing the learning rate allows fine-tuning without overshooting

#### Adam Optimizer
- **Learning Rate**: 1e-3 (most models), 5e-4 (autoencoder)
- **Beta-1 (0.9)**: Exponential decay rate for first moment estimates (momentum)
- **Beta-2 (0.999)**: Exponential decay rate for second moment estimates (adaptive learning rate per parameter)
- **Why Adam**: Combines the benefits of momentum (SGD with momentum) and adaptive learning rates (RMSProp). Excellent default for RNN training.

#### RUL Capping at 130 Cycles
- **Formula**: `capped_RUL = min(raw_RUL, 130)`
- **Rationale**: Engines in early life have identical (healthy) sensor patterns regardless of whether they have 200 or 500 cycles remaining. Capping prevents the model from trying to distinguish between indistinguishable healthy states. Focuses learning on the actual degradation phase where sensor patterns diverge.

---

### 4.3 Custom Loss Functions

#### Standard MSE (Used in Training)
```
L_MSE = (1/N) * sum((y_true - y_pred)^2)
```
Symmetric penalty: same cost for overprediction and underprediction. Default for training.

#### Asymmetric Loss (RUL-Specific)
```
residual = y_true - y_pred

L_asym = {
    late_penalty * residual^2     if residual < 0  (underprediction)
    early_penalty * residual^2    otherwise         (overprediction)
}

Default: late_penalty=10.0, early_penalty=1.0
```
**Purpose**: Penalizes late predictions (missed failures) 10x more than early predictions. Directly encodes the safety-critical nature of aviation maintenance.

#### Huber Asymmetric Loss
```
huber(residual) = {
    0.5 * residual^2                    if |residual| <= delta
    delta * |residual| - 0.5 * delta^2  if |residual| > delta
}

L_huber_asym = {
    late_penalty * huber    if residual < 0  (late)
    huber                   otherwise        (early)
}

Default: delta=1.0, late_penalty=5.0
```
**Purpose**: Combines outlier robustness of Huber loss (linear for large errors instead of quadratic) with asymmetric penalties.

#### NASA Scoring Loss
```
d = y_pred - y_true

L_nasa = (1/N) * sum({
    exp(-d / 10) - 1    if d < 0  (late prediction)
    exp(d / 13) - 1     if d >= 0 (early prediction)
})
```
**Purpose**: Directly optimizes for the official NASA benchmark metric. Exponential penalty means errors grow extremely fast - a 30-cycle late error has a score of 19.09 vs just 9.01 for 30-cycle early.

#### Quantile Loss
```
L_quantile(q) = (1/N) * sum(max(q * residual, (q-1) * residual))
```
**Purpose**: For confidence intervals. q=0.1 produces conservative (low) estimates, q=0.9 produces optimistic (high) estimates. Used for uncertainty quantification.

#### Focal MSE Loss
```
mse = (y_true - y_pred)^2
normalized_error = mse / max_error
focal_weight = alpha * (normalized_error)^gamma
L_focal = (1/N) * sum(focal_weight * mse)

Default: alpha=2.0, gamma=2.0
```
**Purpose**: Focuses training on harder examples. Easy predictions (small errors) get down-weighted; difficult predictions (large errors) get amplified. Inspired by Focal Loss from object detection.

---

## 5. Features and Data Pipeline

### 5.1 The 24 Input Features (NASA C-MAPSS)

#### Operating Settings (3 features)

| Feature | Symbol | Physical Meaning | Range | Unit |
|---------|--------|-----------------|-------|------|
| op_setting1 | - | Altitude (flight regime) | 0 - 42 | dimensionless |
| op_setting2 | - | Mach Number | 0 - 0.84 | dimensionless |
| op_setting3 | - | Throttle Resolver Angle (TRA) | 20 - 100 | degrees Rankine |

#### Sensor Readings (21 features)

**Temperature Sensors (degrees Rankine):**

| Sensor | Symbol | Physical Meaning |
|--------|--------|-----------------|
| sensor_1 | T2 | Total temperature at fan inlet |
| sensor_2 | T24 | Total temperature at LPC (Low Pressure Compressor) outlet |
| sensor_3 | T30 | Total temperature at HPC (High Pressure Compressor) outlet |
| sensor_4 | T50 | Total temperature at LPT (Low Pressure Turbine) outlet |

**Pressure Sensors (psia):**

| Sensor | Symbol | Physical Meaning |
|--------|--------|-----------------|
| sensor_5 | P2 | Pressure at fan inlet |
| sensor_6 | P15 | Total pressure in bypass-duct |
| sensor_7 | P30 | Total pressure at HPC outlet |
| sensor_11 | Ps30 | Static pressure at HPC outlet |

**Speed Sensors (rpm):**

| Sensor | Symbol | Physical Meaning |
|--------|--------|-----------------|
| sensor_8 | Nf | Physical fan speed |
| sensor_9 | Nc | Physical core speed |
| sensor_13 | NRf | Corrected fan speed |
| sensor_14 | NRc | Corrected core speed |

**Performance Metrics (dimensionless):**

| Sensor | Symbol | Physical Meaning |
|--------|--------|-----------------|
| sensor_10 | epr | Engine pressure ratio (P50/P2) |
| sensor_12 | phi | Ratio of fuel flow to Ps30 |
| sensor_15 | BPR | Bypass ratio |
| sensor_16 | farB | Burner fuel-air ratio |

**Bleed and Control Sensors:**

| Sensor | Symbol | Physical Meaning | Unit |
|--------|--------|-----------------|------|
| sensor_17 | htBleed | Bleed enthalpy | dimensionless |
| sensor_18 | Nf_dmd | Demanded fan speed | rpm |
| sensor_19 | PCNfR_dmd | Demanded corrected fan speed | rpm |
| sensor_20 | W31 | HPT coolant bleed | lbm/s |
| sensor_21 | W32 | LPT coolant bleed | lbm/s |

---

### 5.2 Data Pipeline Steps

```
Step 1: PARSE
    Raw C-MAPSS .txt files (FD001-FD004)
    Split by engine_id and cycle number
    |
    v
Step 2: RUL LABELING
    raw_RUL = max_cycle_for_engine - current_cycle
    capped_RUL = min(raw_RUL, 130)
    |
    | Why cap at 130? Engines in early life have identical healthy
    | sensor patterns. There's no meaningful difference between
    | RUL=200 and RUL=300 in sensor data. Capping focuses the model
    | on the degradation phase where patterns actually diverge.
    |
    v
Step 3: FEATURE SELECTION
    Variance threshold > 0.01 removes constant/near-constant sensors
    All 24 features retained for priority models
    |
    v
Step 4: SCALING (StandardScaler / Z-score normalization)
    X_scaled = (X - mean_train) / std_train
    |
    | CRITICAL: Fit scaler on training data ONLY
    | Apply to test/validation with training statistics
    | This prevents data leakage from test set
    |
    v
Step 5: SEQUENCE CREATION (Sliding Windows)
    Window size: 50 cycles (timesteps)
    Step size: 25 cycles (50% overlap)
    Per-engine windows: [0:50], [25:75], [50:100], ...
    |
    | Short engines (< 50 cycles): Zero-padded from the left
    | Target RUL: Value at the LAST timestep of each window
    |
    v
Step 6: ENGINE-LEVEL TRAIN/VALIDATION SPLIT
    Entire engines go to train OR validation (never split)
    |
    | WHY: If cycles from the same engine appear in both train
    | and validation, the model can "cheat" by recognizing the
    | engine rather than learning degradation patterns. This is
    | called temporal data leakage.
    |
    v
OUTPUT: X_train shape (N, 50, 24), y_train shape (N,)
        N = number of sequence windows across all engines
        50 = timestep window size
        24 = features per timestep
```

---

### 5.3 Dataset Characteristics

| Dataset | Train Engines | Test Engines | Op Conditions | Fault Modes | Difficulty | Best Model |
|---------|--------------|-------------|---------------|-------------|------------|------------|
| **FD001** | 100 | 100 | 1 (sea level) | 1 (HPC degradation) | Easiest | LSTM Autoencoder |
| **FD002** | 260 | 259 | 6 (multi-flight regime) | 1 (HPC degradation) | Hard (conditions) | ResNet-LSTM |
| **FD003** | 100 | 100 | 1 (sea level) | 2 (HPC + Fan degradation) | Hard (faults) | GRU-LSTM |
| **FD004** | 248 | 249 | 6 | 2 (HPC + Fan degradation) | Hardest (both) | GRU-LSTM |

**Operating Conditions Explained:**
- FD001/FD003: Single condition (sea level, standard atmosphere). Sensor readings vary only due to degradation.
- FD002/FD004: Six conditions (different altitudes and Mach numbers). Sensor readings vary due to both operating conditions AND degradation, making it much harder to isolate degradation signal.

**Fault Modes Explained:**
- HPC Degradation: High Pressure Compressor loses efficiency over time. Manifests as rising temperatures (T30, T50), changing pressure ratios (P30/P2), and speed adjustments.
- Fan Degradation: Fan blade erosion reduces thrust. Manifests in fan speed deviations (Nf, NRf), bypass ratio changes (BPR), and inlet temperature shifts.

---

## 6. All Algorithms

### Algorithm 1: Fleet Health Assessment

**Source**: `dashboard/algorithms/engine_algorithms.py`

**Purpose**: Aggregate health metrics across the entire fleet of engines.

```
Inputs: Fleet dictionary {engine_id: EngineState}

Processing:
  1. Count engines by health status (Healthy/Warning/Critical)
  2. Calculate RUL statistics (mean, min, max, std)
  3. Compute fleet health score: (1.0 - critical_count / total) * 100
  4. Calculate availability: healthy_count / total_count
  5. Count anomalies across fleet
  6. Compute average degradation rate

Risk Identification:
  - High-risk engines: degradation_rate / RUL > 0.02
  - Maintenance-due engines: status in (Warning, Critical) OR anomaly detected

Outputs:
  - Health status breakdown with counts and percentages
  - Fleet health score (0-100%)
  - Availability percentage
  - Risk engine list with recommendations
  - Cost estimates per category
```

---

### Algorithm 2: Prediction Tracking

**Purpose**: Real-time monitoring of model prediction accuracy over time.

```
Recorded per prediction:
  - Timestamp
  - Engine ID
  - Predicted RUL (ensemble output)
  - Actual RUL (from simulator ground truth)
  - Error (predicted - actual)
  - Absolute error
  - Dataset name
  - Best contributing model
  - Confidence score

Running metrics computed:
  - Live RMSE: sqrt(mean(errors^2))
  - Live MAE: mean(|errors|)
  - Live MAPE: mean(|errors| / actual) * 100
  - Early/Late prediction distribution
  - Per-model accuracy breakdown
  - Prediction confidence calibration
```

---

### Algorithm 3: Maintenance Scheduling (Primary Algorithm)

**Source**: `dashboard/algorithms/algorithm_3_maintenance.py`

**Purpose**: Intelligent scheduling of maintenance tasks with resource optimization.

```
MAINTENANCE TYPE DETERMINATION:
  if RUL < 10 or health == CRITICAL:
      type = EMERGENCY       (48h duration, ~$10,000 cost)
  elif anomaly_detected:
      type = CORRECTIVE      (24h duration, ~$7,000 cost)
  elif 10 <= RUL <= 50:
      type = PREDICTIVE      (16h duration, ~$5,000 cost)
  elif RUL > 50:
      type = PREVENTIVE      (8h duration, ~$2,000 cost)

PRIORITY SCORING:
  priority = f(RUL, degradation_rate, anomaly_status, time_since_maintenance)
  Higher score = more urgent

RESOURCE ALLOCATION:
  4 Maintenance Bays (A, B, C, D)
  4 Technician Teams (specializations: turbine, fuel, electronics, general)
  Equipment: hoist, borescope, analyzer
  Spare parts: blades, injectors, bearings, sensors

CONFLICT RESOLUTION:
  Detects overlapping resource demands
  Suggests alternative time slots or resource swaps

MAINTENANCE IMPACT MODEL:
  Recovery amounts (RUL increase after maintenance):
    CRITICAL engines: +50 cycles
    WARNING engines:  +40 cycles
    HEALTHY engines:  +30 cycles
    ROUTINE check:    +20 cycles
  Max RUL after maintenance: 110 cycles (not brand new)
```

---

### Algorithm 4: Sensor Monitoring and Anomaly Detection

**Purpose**: Real-time trend analysis and anomaly detection from sensor data.

```
Methods:
  - Z-score anomaly detection on recent sensor readings
  - Moving averages for trend detection
  - Multi-sensor correlation analysis
  - Known fault signature matching
  - Early warning precursor detection

Alert triggers:
  - Sensor deviation > threshold from baseline
  - Rapid degradation rate > 2.0 cycles/flight
  - Multi-sensor correlation break (indicates fault)
```

---

### Algorithm 5: Route Risk Assessment (Flight Operations)

**Purpose**: Dispatch decisions based on engine health state.

```
DISPATCH CLASSIFICATION:
  CLEARED:     RUL > 80, status = Healthy, no anomaly
  RESTRICTED:  30 < RUL <= 80 OR status = Warning
  GROUNDED:    RUL <= 30 OR status = Critical OR anomaly detected

RISK SCORE:
  risk = degradation_rate / max(RUL, 1.0)
  Higher risk = more dangerous to fly

Fleet average risk line shown for comparison
Recommendations generated per engine based on dispatch status
```

---

### Algorithm 6: Conservative Ensemble Prediction (Core ML Algorithm)

**Source**: `dashboard/core/model_manager.py`

**Purpose**: Combine 4 individual model predictions into a single safety-optimized RUL estimate.

```
STEP 1: Run inference on all 4 loaded models
    predictions = [RUL_1, RUL_2, RUL_3, RUL_4]

STEP 2: Sort from lowest (most conservative) to highest
    sorted = [lowest_RUL, ..., highest_RUL]

STEP 3: Select bottom half (most conservative predictions)
    n_low = max(1, len(predictions) // 2)
    conservative_subset = sorted[:n_low]

STEP 4: Weight by training performance
    Each model has a weight from training evaluation:
    weight_i = DATASET_INFO[dataset]['model_performance'][model_i]['weight']

    ensemble_rul = sum(RUL_i * weight_i) / sum(weight_i)
                   for i in conservative_subset only

STEP 5: Clip to [0, 130]

EXAMPLE (FD001):
    Individual predictions: [15.2, 18.5, 21.8, 22.3]
    Sorted (lowest first):  [15.2, 18.5, 21.8, 22.3]
    Bottom 2 (conservative): [15.2, 18.5]
    Weights: LSTM_AE=0.40, GRU=0.15
    Ensemble = (15.2 * 0.40 + 18.5 * 0.15) / (0.40 + 0.15) = 16.1 cycles

WHY CONSERVATIVE:
    In aviation, over-predicting remaining life (missing a failure) is
    far more dangerous than under-predicting (scheduling early maintenance).
    By averaging only the lowest predictions, the ensemble errs on the
    side of caution - exactly what you want in safety-critical applications.
```

---

### Algorithm 7: Performance Analytics

**Purpose**: System-level monitoring and diagnostics.

```
Tracked metrics:
  - Model inference times per prediction
  - Prediction accuracy trends over simulation time
  - Ensemble agreement evolution
  - Data quality monitoring
  - Per-model contribution analysis
  - Confidence score calibration
```

---

## 7. Performance Summary

### Best Models by Dataset

| Dataset | Best Architecture | RMSE (cycles) | R-squared | NASA Score | Acc +/-10 | Acc +/-20 | Acc +/-30 |
|---------|------------------|---------------|-----------|-----------|-----------|-----------|-----------|
| **FD001** | LSTM Autoencoder | **15.41** | **0.870** | 449 | 52.3% | 82.6% | 93.2% |
| **FD002** | ResNet-LSTM | **23.72** | **0.700** | ~1200 | ~38% | ~65% | ~82% |
| **FD003** | GRU-LSTM Hybrid | **15.03** | **0.880** | ~390 | ~55% | ~84% | ~93% |
| **FD004** | GRU-LSTM Hybrid | **22.26** | **0.732** | ~950 | ~42% | ~70% | ~85% |

### All Models on FD001 (Detailed)

| Model | RMSE | MAE | R-squared | NASA Score | Pearson | MASE | Median AE |
|-------|------|-----|-----------|-----------|---------|------|-----------|
| LSTM Autoencoder | 15.41 | 10.48 | 0.870 | 449 | 0.933 | 0.378 | 9.54 |
| GRU-LSTM Hybrid | 19.09 | 14.14 | 0.805 | 3900 | 0.907 | 0.461 | 10.65 |
| Multi-Branch CNN-LSTM | 21.22 | 14.68 | 0.754 | ~2500 | ~0.88 | ~0.48 | ~12.0 |
| ResNet-LSTM | 22.21 | 15.39 | 0.730 | ~3000 | ~0.86 | ~0.50 | ~13.0 |

### Model Characteristics Comparison

| Model | Approx Parameters | Inference Time | Best For | Unique Strength |
|-------|-------------------|---------------|----------|-----------------|
| LSTM Autoencoder | ~150K | 3-8ms | Simple scenarios, anomaly detection | Dual-purpose: RUL + anomaly |
| GRU-LSTM Hybrid | ~200K | 5-10ms | Multi-fault scenarios | Best accuracy-efficiency tradeoff |
| Multi-Branch CNN-LSTM | ~280K | 10-20ms | Multi-sensor fusion | Multi-scale pattern capture |
| ResNet-LSTM | ~350K | 8-15ms | Complex multi-condition scenarios | Deep feature extraction |

### Ensemble Weights by Dataset

| Dataset | LSTM_AE | GRU_LSTM | Multi_Branch | ResNet_LSTM |
|---------|---------|----------|-------------|-------------|
| FD001 | **0.40** | 0.15 | 0.25 | 0.20 |
| FD002 | 0.20 | 0.20 | 0.25 | **0.35** |
| FD003 | 0.25 | **0.35** | 0.20 | 0.20 |
| FD004 | 0.20 | **0.35** | 0.20 | 0.25 |

Bold = highest weight (best performing model for that dataset).

---

## 8. System Architecture

### 8.1 Training Pipeline

```
Raw NASA C-MAPSS Data (FD001-FD004)
        |
        v
[CMAPSSDataLoader] --> Parses .txt files, assigns column names
        |
        v
[CMAPSSPreprocessor]
    |-- RUL Labeling (cap at 130)
    |-- Feature Selection (24 features, variance threshold)
    |-- StandardScaler (per-feature Z-score normalization)
    |-- Sequence Creation (50-step windows, 50% overlap)
    |-- Engine-level train/val split (no data leakage)
        |
        v
[Training Data]
    X_train: shape (N, 50, 24)  -- N windows, 50 timesteps, 24 features
    y_train: shape (N,)         -- N RUL target values
        |
        v
[Model Training] --> 4 Priority architectures (parallel)
    |-- LSTM Autoencoder (150 epochs, lr=5e-4)
    |-- GRU-LSTM Hybrid (120 epochs, lr=1e-3)
    |-- Multi-Branch CNN-LSTM (120 epochs, lr=1e-3)
    |-- ResNet-LSTM (120 epochs, lr=1e-3)
        |
        v
[Saved Artifacts per Model]
    |-- Model weights (.h5)
    |-- Feature scaler (.pkl)
    |-- Feature columns (.pkl)
    |-- Training summary (.json)
    |-- Training plots (.png)
    |-- Comprehensive evaluation plots (.png)
```

### 8.2 Inference Pipeline (Dashboard)

```
New Engine Sensor Data (from simulator or real-time feed)
        |
        v
[ModelManager.preprocess_data]
    |-- Load saved feature scaler for this dataset/model
    |-- Apply StandardScaler transform
    |-- Enforce correct feature column order from training
    |-- Pad (zero-pad from left) or trim to 50 timesteps
    |-- Reshape to (1, 50, 24) -- single sample batch
        |
        v
[ModelManager.predict_single_model] -- Run for each of 4 models
    |-- TensorFlow model.predict() -- actual neural network inference
    |-- Clip RUL to [0, 130]
    |-- Calculate confidence from training RMSE and padding ratio
    |-- Record inference time
    |-- Return ModelPrediction dataclass
        |
        v
[ModelManager.predict_ensemble]
    |-- Collect all 4 ModelPredictions
    |-- Sort by predicted RUL (lowest first)
    |-- Select bottom 50% (conservative)
    |-- Weight by training performance
    |-- Calculate model agreement (CV-based)
    |-- Calculate ensemble confidence
    |-- Return EnsemblePrediction dataclass
        |
        v
[Dashboard] --> Display RUL, confidence, alerts, recommendations
```

### 8.3 File Structure

```
outputs/
|-- FD001/
|   |-- lstm_autoencoder/
|   |   |-- models/
|   |   |   |-- lstm_autoencoder_best_model.h5
|   |   |   |-- lstm_autoencoder_model_artifacts/
|   |   |       |-- training_plots.png
|   |   |       |-- training_summary.json
|   |   |-- artifacts/
|   |   |   |-- feature_scaler.pkl
|   |   |   |-- feature_columns.pkl
|   |   |   |-- sensor_stats.pkl
|   |   |-- plots/
|   |       |-- rul_prediction_-_lstm_autoencoder_comprehensive.png
|   |-- gru_lstm/           (same structure)
|   |-- multi_branch/       (same structure)
|   |-- resnet_lstm/        (same structure)
|-- FD002/                  (same structure)
|-- FD003/                  (same structure)
|-- FD004/                  (same structure)
```

---

## 9. Configuration and Settings

### 9.1 Health Status Thresholds

```
HEALTHY:   RUL > 80 cycles    (green indicators)
WARNING:   30 < RUL <= 80     (amber indicators)
CRITICAL:  RUL <= 30 cycles   (red indicators)

MAX_RUL = 130 cycles (capping threshold, maximum possible RUL)
```

### 9.2 Alert Configuration

| Alert Type | Priority | Trigger Condition |
|-----------|----------|-------------------|
| CRITICAL_RUL | 1 (highest) | RUL < 20 cycles |
| RAPID_DEGRADATION | 1 | degradation rate > 2.0 cycles/flight |
| ANOMALY_DETECTED | 1 | anomaly_score > 0.8 |
| WARNING_RUL | 2 | RUL < 50 cycles |
| MAINTENANCE_DUE | 2 | RUL <= 30 cycles |
| SENSOR_FAULT | 3 | sensor deviation > 0.7 sigma |
| MODEL_DISAGREEMENT | 4 (lowest) | ensemble std > 0.5 cycles |

### 9.3 Simulation Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| NORMAL degradation | 1.0x baseline | Standard wear per cycle |
| HIGH_STRESS | 2.0x | Accelerated degradation |
| EMERGENCY | 3.5x | Severe stress conditions |
| IDLE | 0.3x | Minimal wear (parking) |
| MAINTENANCE recovery | -5.0 | RUL improvement during maintenance |

### 9.4 Training Hyperparameters Summary

| Parameter | GRU_LSTM | ResNet_LSTM | Multi_Branch | LSTM_AE |
|-----------|----------|-------------|-------------|---------|
| Optimizer | Adam | Adam | Adam | Adam |
| Learning Rate | 1e-3 | 1e-3 | 1e-3 | 5e-4 |
| Gradient Clip | 1.0 | 1.0 | 0.5 | 0.5 |
| Batch Size | 64 | 128 | 64 | 64 |
| Max Epochs | 120 | 120 | 120 | 150 |
| Early Stop Patience | 25 | 25 | 25 | 30 |
| LR Reduction Factor | 0.7 | 0.7 | 0.7 | 0.7 |
| Dropout (Dense) | 0.2-0.4 | 0.2-0.3 | 0.2-0.4 | 0.2-0.3 |
| Recurrent Dropout | 0.2 | 0.2 | 0.2 | 0.2 |

---

## Key Research Contributions

1. **GRU-LSTM Hybrid Architecture (Novel)**: First-time combination of GRU's computational efficiency with LSTM's memory capacity, achieving best performance on the two hardest C-MAPSS datasets (FD003, FD004).

2. **Conservative Ensemble for Safety-Critical Applications**: Instead of simple averaging, selects the bottom 50% (most conservative) predictions weighted by training performance. Ensures the system errs on the side of caution - critical for aviation.

3. **Comprehensive Evaluation Framework**: Goes beyond standard regression metrics (RMSE, R-squared) to include NASA asymmetric scoring, prognostic horizon analysis, maintenance decision metrics, prediction bias quantification, and data quality assessment.

4. **Real-Time Monitoring Dashboard**: Production-ready Streamlit interface with 71+ visualizations covering fleet health, maintenance scheduling, flight operations, and model performance validation.
