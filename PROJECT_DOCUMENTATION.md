# FleetGuard - Predictive Fleet Management System

## Project Documentation for Senior Management

**Prepared for:** Airline Executive Leadership
**System:** FleetGuard -- AI-Powered Predictive Maintenance for Turbofan Jet Engines
**Data Foundation:** NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation)
**Technology:** Deep Learning Ensemble (4 Neural Network Architectures)

---

## Table of Contents

1. [Executive Overview](#1-executive-overview)
2. [System Architecture](#2-system-architecture)
3. [Deep Learning Models](#3-deep-learning-models)
4. [Prediction Pipeline](#4-prediction-pipeline)
5. [Dashboard Capabilities](#5-dashboard-capabilities)
6. [Dataset Description](#6-dataset-description)
7. [Deployment Guide](#7-deployment-guide)
8. [Business Value Proposition](#8-business-value-proposition)
9. [Technical Specifications](#9-technical-specifications)

---

## 1. Executive Overview

### What Is FleetGuard?

FleetGuard is an AI-powered Predictive Fleet Management System that forecasts the **Remaining Useful Life (RUL)** of turbofan jet engines in real time. Rather than relying on fixed-interval maintenance schedules or waiting for component failure, FleetGuard analyzes continuous streams of 21 onboard sensor readings using four purpose-built deep learning models to predict -- with quantified confidence -- exactly how many operational cycles each engine has left before maintenance is required.

### Why It Matters

| Challenge | Traditional Approach | FleetGuard Approach |
|-----------|---------------------|---------------------|
| Maintenance timing | Fixed calendar/cycle intervals | AI-predicted optimal intervention point |
| Unplanned failures | Reactive -- ground aircraft after failure | Proactive -- predict failures before they occur |
| Maintenance costs | Over-maintenance or catastrophic under-maintenance | Right-sized maintenance at the right time |
| Fleet visibility | Manual inspections, lagging indicators | Real-time health dashboard with ensemble AI predictions |
| Decision support | Experience-based judgment | Data-driven recommendations with confidence scores |

### Key Results at a Glance

| Metric | Value |
|--------|-------|
| Best single-model RMSE | 13.731 cycles (FD001, LSTM Autoencoder) |
| Best R-squared score | 0.897 (FD001, LSTM Autoencoder) |
| Datasets validated | 4 (covering 1-6 operating conditions, 1-2 fault modes) |
| Deep learning models | 4 specialized architectures in weighted ensemble |
| Dashboard pages | 7 operational pages + main control panel |
| Data source | NASA C-MAPSS -- industry-standard benchmark |

### One-Paragraph Summary for Board Presentation

FleetGuard replaces reactive and calendar-based engine maintenance with an AI-driven predictive system validated on NASA's industry-standard turbofan degradation dataset. Four deep learning models -- each designed for a different aspect of engine health analysis -- operate as a weighted ensemble to produce a single RUL prediction with a confidence score for every engine in the fleet. A real-time cockpit-style dashboard gives operations, maintenance, and executive teams a unified view of fleet health, automated maintenance scheduling, cost analysis, and risk assessment. The system has been validated across four progressively complex degradation scenarios, achieving prediction accuracy (R-squared) between 0.700 and 0.897 depending on scenario complexity, with the best model predicting engine end-of-life within approximately 14 cycles on the simplest scenario.

---

## 2. System Architecture

### High-Level Architecture

```
+------------------------------------------------------------------+
|                        DATA LAYER                                 |
|  NASA C-MAPSS Dataset (FD001-FD004)                              |
|  21 Sensors + 3 Operating Settings per engine per cycle           |
|  Train/Test trajectories with ground-truth RUL labels             |
+------------------------------------------------------------------+
            |                                          |
            v                                          v
+----------------------------+    +----------------------------+
|    TRAINING PIPELINE       |    |    INFERENCE PIPELINE      |
|  main_pipeline.py          |    |    Dashboard Runtime       |
|                            |    |                            |
|  1. Data Loading           |    |  1. Sensor Data Ingestion  |
|  2. Preprocessing          |    |  2. Feature Scaling        |
|  3. Sequence Generation    |    |  3. Sequence Construction  |
|  4. Model Training (x4)   |    |  4. Multi-Model Inference  |
|  5. Evaluation & Metrics   |    |  5. Ensemble Aggregation   |
|  6. Artifact Export        |    |  6. Confidence Scoring     |
+----------------------------+    +----------------------------+
            |                                          |
            v                                          v
+----------------------------+    +----------------------------+
|    MODEL ARTIFACTS         |    |    DASHBOARD LAYER         |
|                            |    |    Streamlit Multi-Page    |
|  - .h5 model weights      |    |                            |
|  - .pkl feature scalers   |    |  - Main Dashboard          |
|  - .pkl feature columns   |    |  - Executive Summary       |
|  - .pkl sensor statistics  |    |  - Fleet Overview          |
|  - Training reports        |    |  - Engine Details          |
|  - Comparison CSVs         |    |  - Flight Operations       |
|                            |    |  - Maintenance Scheduling  |
+----------------------------+    |  - Alerts & Notifications  |
                                  |  - Model Performance       |
                                  +----------------------------+
```

### Directory Structure

```
finalproject_prelfs/
|
|-- main_pipeline.py              # Training orchestrator (all datasets x all models)
|
|-- data/                         # NASA C-MAPSS raw data files
|   |-- train_FD001.txt ... train_FD004.txt
|   |-- test_FD001.txt  ... test_FD004.txt
|   |-- RUL_FD001.txt   ... RUL_FD004.txt
|
|-- src/                          # Core machine learning modules
|   |-- data/                     # Data loading and preprocessing
|   |-- models/                   # Model architectures and training logic
|   |-- evaluation/               # Metrics computation and visualization
|   |-- optimization/             # Fleet optimization algorithms
|   |-- utils/                    # Shared utilities
|
|-- outputs/                      # All trained model artifacts
|   |-- FD001/ ... FD004/         # Per-dataset outputs
|       |-- lstm_autoencoder/     # Per-model outputs
|       |-- gru_lstm/
|       |-- multi_branch/
|       |-- resnet_lstm/
|           |-- models/           # Saved .h5 model files
|           |-- artifacts/        # Scalers and feature metadata (.pkl)
|           |-- plots/            # Training and evaluation plots
|           |-- reports/          # Text evaluation reports
|
|-- dashboard/                    # Streamlit dashboard application
|   |-- main.py                   # Entry point and main dashboard page
|   |-- pages/                    # Multi-page dashboard views
|   |-- algorithms/               # 7 operational algorithms
|   |-- core/                     # Model manager, data manager, API
|   |-- components/               # Reusable UI components
|   |-- config/                   # Centralized settings and constants
|   |-- data/                     # Fleet state, simulator, scenario loader
|   |-- requirements.txt          # Python dependencies
```

### Key Design Principles

1. **No hardcoded data.** All metrics, KPIs, and predictions are derived from actual model inference and live fleet state.
2. **Modular pipeline.** Training, evaluation, and deployment are cleanly separated.
3. **Artifact-based deployment.** Trained models (.h5) and preprocessing artifacts (.pkl) are portable and self-contained.
4. **Centralized configuration.** A single `settings.py` governs all model weights, dataset metadata, thresholds, and UI parameters.

---

## 3. Deep Learning Models

FleetGuard employs four deep learning architectures, each designed to capture different aspects of engine degradation patterns. All four models operate simultaneously as a weighted ensemble.

### 3.1 LSTM Autoencoder

| Attribute | Detail |
|-----------|--------|
| **Architecture** | Encoder-decoder with LSTM layers and bottleneck representation |
| **Strength** | Captures temporal anomaly patterns; dual-purpose anomaly detection and RUL prediction |
| **Encoder** | LSTM(128) -> BatchNorm -> LSTM(64) -> BatchNorm -> LSTM(32) bottleneck |
| **Prediction Head** | Dense(64) -> Dense(32) -> Dense(16) -> Dense(1) with BatchNorm and Dropout |
| **Best Dataset** | FD001 (single condition, single fault mode) |
| **Best RMSE** | 13.731 cycles |
| **Best R-squared** | 0.897 |
| **Key Benefit** | The compressed bottleneck representation isolates the most informative degradation features, making this model ideal for simpler degradation scenarios with clear signal patterns. |

### 3.2 GRU-LSTM Hybrid

| Attribute | Detail |
|-----------|--------|
| **Architecture** | Two-stage hybrid: GRU layers for fast feature extraction followed by Bidirectional LSTM for long-term dependency modeling |
| **Strength** | Combines GRU computational efficiency with LSTM long-term memory; novel contribution |
| **Stage 1 (GRU)** | GRU(128) -> BatchNorm -> GRU(64) -> BatchNorm |
| **Stage 2 (BiLSTM)** | Bidirectional LSTM(128) -> BatchNorm -> Bidirectional LSTM(64) -> BatchNorm |
| **Prediction Head** | Dense(128) -> Dense(64) -> Dense(32) -> Dense(1) with BatchNorm and Dropout |
| **Best Datasets** | FD003 (RMSE: 15.030, R-squared: 0.880) and FD004 (RMSE: 22.261, R-squared: 0.732) |
| **Key Benefit** | The GRU front-end quickly distills sensor patterns while the bidirectional LSTM back-end captures forward and backward temporal degradation dependencies, making this model the top performer for multi-fault-mode scenarios. |

### 3.3 Multi-Branch CNN-LSTM

| Attribute | Detail |
|-----------|--------|
| **Architecture** | Three parallel CNN branches with different kernel sizes (3, 5, 7) feeding into a concatenation fusion layer |
| **Strength** | Multi-scale spatial feature extraction from sensor data combined with temporal LSTM processing |
| **Branch 1** | Conv1D(48, k=3) x2 -> MaxPool -> LSTM(64) -- short-term patterns |
| **Branch 2** | Conv1D(48, k=5) x2 -> MaxPool -> LSTM(64) -- medium-term patterns |
| **Branch 3** | Conv1D(48, k=7) x2 -> MaxPool -> LSTM(64) -- long-term patterns |
| **Fusion** | Concatenation -> Dense(192) -> Dense(96) -> Dense(48) -> Dense(1) |
| **Performance** | Strong performer across all four datasets; consistent second or third rank |
| **Key Benefit** | The parallel branches capture degradation patterns at multiple time scales simultaneously, providing robust predictions when sensor signals contain overlapping frequency components. |

### 3.4 ResNet-LSTM

| Attribute | Detail |
|-----------|--------|
| **Architecture** | Three residual convolutional blocks with skip connections followed by stacked LSTM layers |
| **Strength** | Residual connections prevent gradient vanishing, enabling deeper feature extraction |
| **Residual Blocks** | 3 blocks, each: Conv1D(64, k=3) -> BatchNorm -> Conv1D(64, k=3) -> BatchNorm -> Add(skip) -> ReLU |
| **Temporal** | LSTM(128) -> LSTM(64) |
| **Prediction Head** | Dense(128) -> Dense(64) -> Dense(1) with BatchNorm and Dropout |
| **Best Dataset** | FD002 (6 operating conditions, 1 fault mode) |
| **Best RMSE** | 23.722 cycles |
| **Best R-squared** | 0.700 |
| **Key Benefit** | The residual connections allow the model to train much deeper networks without gradient degradation, making it especially effective for the most complex multi-condition scenarios where feature hierarchies are deep. |

### Comprehensive Performance Summary

| Dataset | Conditions | Fault Modes | Best Model | RMSE | MAE | R-squared |
|---------|-----------|-------------|------------|------|-----|-----------|
| FD001 | 1 | 1 (HPC) | LSTM Autoencoder | 13.731 | 10.483 | 0.897 |
| FD002 | 6 | 1 (HPC) | ResNet-LSTM | 23.722 | 18.529 | 0.700 |
| FD003 | 1 | 2 (HPC + Fan) | GRU-LSTM Hybrid | 15.030 | 10.377 | 0.880 |
| FD004 | 6 | 2 (HPC + Fan) | GRU-LSTM Hybrid | 22.261 | 17.821 | 0.732 |

### All Models -- Full Performance Matrix

**FD001 (1 Condition, 1 Fault Mode)**

| Model | RMSE | MAE | R-squared | Ensemble Weight |
|-------|------|-----|-----------|----------------|
| LSTM Autoencoder | 13.731 | 10.483 | 0.897 | 0.35 |
| GRU-LSTM Hybrid | 16.994 | 14.142 | 0.846 | 0.25 |
| Multi-Branch CNN-LSTM | 19.477 | 14.684 | 0.793 | 0.20 |
| ResNet-LSTM | 21.398 | 15.393 | 0.750 | 0.20 |

**FD002 (6 Conditions, 1 Fault Mode)**

| Model | RMSE | MAE | R-squared | Ensemble Weight |
|-------|------|-----|-----------|----------------|
| ResNet-LSTM | 23.722 | 18.529 | 0.700 | 0.35 |
| Multi-Branch CNN-LSTM | 24.093 | 18.057 | 0.691 | 0.25 |
| LSTM Autoencoder | 24.312 | 20.104 | 0.685 | 0.20 |
| GRU-LSTM Hybrid | 25.482 | 20.251 | 0.659 | 0.20 |

**FD003 (1 Condition, 2 Fault Modes)**

| Model | RMSE | MAE | R-squared | Ensemble Weight |
|-------|------|-----|-----------|----------------|
| GRU-LSTM Hybrid | 15.030 | 10.377 | 0.880 | 0.35 |
| LSTM Autoencoder | 15.433 | 9.954 | 0.869 | 0.25 |
| Multi-Branch CNN-LSTM | 17.414 | 12.757 | 0.833 | 0.20 |
| ResNet-LSTM | 18.719 | 13.447 | 0.807 | 0.20 |

**FD004 (6 Conditions, 2 Fault Modes)**

| Model | RMSE | MAE | R-squared | Ensemble Weight |
|-------|------|-----|-----------|----------------|
| GRU-LSTM Hybrid | 22.261 | 17.821 | 0.732 | 0.35 |
| ResNet-LSTM | 23.483 | 16.016 | 0.707 | 0.25 |
| LSTM Autoencoder | 23.548 | 18.563 | 0.705 | 0.20 |
| Multi-Branch CNN-LSTM | 25.251 | 18.708 | 0.661 | 0.20 |

---

## 4. Prediction Pipeline

### How a Prediction Is Generated

The following describes the complete flow from raw sensor data to an actionable RUL estimate:

```
STEP 1: SENSOR DATA INGESTION
  - 21 sensor readings + 3 operating settings captured per engine per cycle
  - Sensors include temperatures, pressures, speeds, ratios, and bleed flows

STEP 2: PREPROCESSING
  - Feature selection (removal of constant/near-constant sensors)
  - Standard scaling using saved training-set statistics (feature_scaler.pkl)
  - Sliding-window sequence construction (default: 50 cycles, configurable)

STEP 3: MULTI-MODEL INFERENCE
  - Preprocessed sequence fed to all 4 loaded neural networks simultaneously
  - Each model produces an independent RUL prediction (in cycles)
  - Inference time tracked per model for performance monitoring

STEP 4: ENSEMBLE AGGREGATION
  - Weighted average of all 4 predictions using per-dataset performance weights
  - Best-performing model receives weight 0.35; second-best 0.25; remaining 0.20 each
  - Weights are derived from validated training performance, not arbitrary

STEP 5: CONFIDENCE SCORING
  - Confidence calculated from:
    (a) Individual model RMSE relative to dataset difficulty
    (b) Model agreement -- how closely the 4 predictions align
    (c) Data quality score -- completeness and range of input sensor data

STEP 6: OUTPUT
  - Ensemble RUL prediction (cycles)
  - Confidence percentage
  - Model agreement percentage
  - Best contributing model identified
  - Individual model predictions available for transparency
```

### Ensemble Weighting Strategy

The ensemble uses a **performance-ranked weighting** scheme. For each of the four C-MAPSS sub-datasets, models are ranked by validation RMSE, and weights are assigned as follows:

| Rank | Weight | Rationale |
|------|--------|-----------|
| 1st (best RMSE) | 0.35 | Highest contribution from the most accurate model |
| 2nd | 0.25 | Significant but reduced contribution |
| 3rd | 0.20 | Balancing contribution |
| 4th | 0.20 | Diversity contribution to reduce overfitting |

This ensures the ensemble adapts to each dataset's characteristics. For example, on FD001 the LSTM Autoencoder dominates the ensemble, while on FD003 and FD004 the GRU-LSTM Hybrid takes the lead.

---

## 5. Dashboard Capabilities

The FleetGuard dashboard is a multi-page Streamlit application with an aviation cockpit-inspired dark UI theme. All pages derive their data from centralized session state and actual model inference -- no values are hardcoded.

### Visual Theme

| Element | Specification |
|---------|--------------|
| Background | Dark (#0a0e17 base, #0f1923 panels) |
| Accent color | Cyan (#00d4ff) |
| Font | Courier New monospace throughout |
| Status: Healthy | Green (#00ff88) |
| Status: Warning | Orange (#ffa500) |
| Status: Critical | Red (#ff4444) |
| Charts | Interactive Plotly with dark theme matching |
| Metric cards | HUD-style with gradient borders and glow effects |

### Page Descriptions

#### 5.1 Main Dashboard (main.py)

The landing page and operational control center. Provides:

- **Fleet initialization controls** -- select dataset (FD001-FD004), set number of engines (1-20), and initialize fleet
- **Model loading** -- load all 4 deep learning models for the selected dataset
- **Fleet status overview** -- bar chart of all engine RUL values with health color coding, pie chart of health distribution, and tabular fleet summary
- **Flight simulation** -- select individual engines, choose flight mode (Normal, High-Stress, Emergency, Ground Idle), and run single or batch flight cycles using real C-MAPSS test data trajectories
- **RUL gauge** -- real-time analog gauge showing selected engine's remaining life with threshold zones
- **Ensemble prediction panel** -- run all 4 models on the selected engine, view individual model predictions, ensemble result, confidence score, model agreement, and prediction error versus simulated RUL

#### 5.2 Executive Summary

Purpose: High-level decision-support view for airline executives.

- Fleet-wide KPIs (efficiency, health index, cost risk score)
- Cost analysis comparing predictive versus reactive maintenance expenses
- Model performance summary per dataset
- Strategic recommendations generated from current fleet health distribution
- Trend analysis and operational efficiency metrics

#### 5.3 Fleet Overview

Purpose: Holistic fleet health monitoring.

- Health matrix showing all engines across all health states
- RUL distribution histogram and statistics
- Degradation analysis comparing engine-level degradation rates
- Fleet health trend over time
- Engine ranking by criticality

#### 5.4 Engine Details

Purpose: Individual engine deep-dive for maintenance engineers.

- Comprehensive sensor readings for the selected engine (21 sensors grouped by type: temperature, pressure, speed, performance, bleed)
- RUL gauge with threshold indicators
- RUL projection chart showing predicted degradation trajectory
- Sensor trend charts with anomaly highlighting
- Maintenance history for the engine
- Individual model predictions comparison

#### 5.5 Flight Operations

Purpose: Operational readiness and dispatch planning.

- Dispatch board showing which engines are flight-ready, restricted, or grounded
- Readiness charts by health category
- Risk assessment for upcoming flight schedules
- Flight mode impact analysis (how different operating conditions affect degradation)
- Operational recommendations for route and engine assignment

#### 5.6 Maintenance Scheduling

Purpose: AI-driven maintenance planning using Algorithm 3.

- Automated maintenance priority scoring based on RUL, confidence, and degradation rate
- Dynamic Gantt chart for maintenance bay scheduling
- Resource allocation (maintenance bays, technician teams, spare parts inventory)
- Maintenance type classification: Preventive, Corrective, Predictive, Emergency
- Cost estimation per maintenance action
- Flexibility windows for schedule optimization

#### 5.7 Alerts and Notifications

Purpose: Real-time alerting based on engine health state changes.

- Alert generation from engine health thresholds (Critical RUL, Warning RUL, Rapid Degradation, Anomaly Detected, Model Disagreement, Sensor Fault)
- Severity-based priority queue (Emergency, High, Medium, Low)
- Alert history and acknowledgment tracking
- Configurable thresholds for each alert type

#### 5.8 Model Performance Analytics (System Performance)

Purpose: Technical transparency and model monitoring.

- Cross-dataset model comparison charts
- Per-model RMSE, MAE, and R-squared visualization
- Architecture detail summaries for each of the 4 models
- Ensemble weight distribution per dataset
- Model agreement analysis
- Prediction latency monitoring

---

## 6. Dataset Description

### NASA C-MAPSS Overview

The Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset, published by NASA's Prognostics Center of Excellence, is the industry-standard benchmark for turbofan engine degradation modeling. It contains run-to-failure simulations of turbofan engines under varying operating conditions and fault modes.

### Sub-Dataset Summary

| Sub-Dataset | Operating Conditions | Fault Modes | Train Engines | Test Engines | Complexity |
|-------------|---------------------|-------------|---------------|-------------|------------|
| FD001 | 1 (Sea Level) | 1 (HPC Degradation) | 100 | 100 | Baseline |
| FD002 | 6 (Multiple) | 1 (HPC Degradation) | 260 | 259 | Multi-condition |
| FD003 | 1 (Sea Level) | 2 (HPC + Fan Degradation) | 100 | 100 | Multi-fault |
| FD004 | 6 (Multiple) | 2 (HPC + Fan Degradation) | 248 | 249 | Full complexity |

### Sensor Specifications

Each engine reports 21 sensor measurements and 3 operating settings per operational cycle:

| Sensor | Symbol | Description | Unit |
|--------|--------|-------------|------|
| sensor_1 | T2 | Total temperature at fan inlet | degrees R |
| sensor_2 | T24 | Total temperature at LPC outlet | degrees R |
| sensor_3 | T30 | Total temperature at HPC outlet | degrees R |
| sensor_4 | T50 | Total temperature at LPT outlet | degrees R |
| sensor_5 | P2 | Pressure at fan inlet | psia |
| sensor_6 | P15 | Total pressure in bypass-duct | psia |
| sensor_7 | P30 | Total pressure at HPC outlet | psia |
| sensor_8 | Nf | Physical fan speed | rpm |
| sensor_9 | Nc | Physical core speed | rpm |
| sensor_10 | epr | Engine pressure ratio (P50/P2) | -- |
| sensor_11 | Ps30 | Static pressure at HPC outlet | psia |
| sensor_12 | phi | Ratio of fuel flow to Ps30 | pps/psi |
| sensor_13 | NRf | Corrected fan speed | rpm |
| sensor_14 | NRc | Corrected core speed | rpm |
| sensor_15 | BPR | Bypass ratio | -- |
| sensor_16 | farB | Burner fuel-air ratio | -- |
| sensor_17 | htBleed | Bleed enthalpy | -- |
| sensor_18 | Nf_dmd | Demanded fan speed | rpm |
| sensor_19 | PCNfR_dmd | Demanded corrected fan speed | rpm |
| sensor_20 | W31 | HPT coolant bleed | lbm/s |
| sensor_21 | W32 | LPT coolant bleed | lbm/s |

| Operating Setting | Description | Unit |
|-------------------|-------------|------|
| op_setting1 | Altitude | -- |
| op_setting2 | Mach Number | -- |
| op_setting3 | Throttle Resolver Angle (TRA) | R |

### Sensor Groups Used in Analysis

| Group | Sensors | Purpose |
|-------|---------|---------|
| Temperature | T2, T24, T30, T50 | Thermal health across engine stages |
| Pressure | P2, P15, P30, Ps30 | Pressure integrity at key stations |
| Speed | Nf, Nc, NRf, NRc | Rotational health of fan and core |
| Performance | epr, phi, BPR, farB | Overall engine performance ratios |
| Bleed | htBleed, W31, W32 | Cooling and bleed system health |

### Data Characteristics

- **Training data:** Complete run-to-failure trajectories (engines run from healthy to end-of-life)
- **Test data:** Partial trajectories cut at a random cycle before failure; the task is to predict RUL from that point
- **RUL ground truth:** Provided separately for test engines
- **RUL capping:** Maximum RUL clipped at 130 cycles (piecewise linear degradation model, standard practice)
- **Preprocessing:** Standard scaling, sliding window sequence generation (default 50 cycles with 50% overlap)
- **Train/validation split:** 80/20 by engine (engines do not overlap between train and validation sets)

---

## 7. Deployment Guide

### Prerequisites

| Requirement | Version |
|-------------|---------|
| Python | 3.8 or higher |
| TensorFlow | 2.13.0 or higher |
| Streamlit | 1.28.0 or higher |
| NumPy | 1.24.0 or higher |
| Pandas | 2.0.0 or higher |
| scikit-learn | 1.3.0 or higher |
| Plotly | 5.17.0 or higher |
| joblib | 1.3.0 or higher |

### Step 1: Install Dependencies

```bash
pip install -r dashboard/requirements.txt
```

### Step 2: Train Models (If Not Already Trained)

Models must be trained before the dashboard can generate predictions. The training pipeline processes all 4 datasets with all 4 model architectures:

```bash
python main_pipeline.py
```

This will:
- Load each C-MAPSS dataset (FD001 through FD004)
- Preprocess data with sequence generation (50-cycle windows)
- Train all 4 architectures on each dataset (16 model instances total)
- Save model weights (.h5), feature scalers (.pkl), and evaluation reports
- Output directory: `outputs/<dataset>/<architecture>/`

Training configuration (modifiable in `main_pipeline.py`):
- Sequence length: 50 cycles
- Maximum epochs: 120
- Validation split: 20% by engine
- Early stopping with patience
- Random seed: 42 for reproducibility

### Step 3: Launch the Dashboard

```bash
cd dashboard
streamlit run main.py
```

The dashboard will open in the default web browser at `http://localhost:8501`.

### Step 4: Initialize a Fleet

1. Select a dataset from the sidebar (FD001 recommended for initial demonstration)
2. Set the number of engines (default: 5)
3. Click **INITIALIZE FLEET**
4. Click **LOAD DL MODELS** to load all 4 trained models for the selected dataset

### Step 5: Run Simulations and Predictions

1. Select an engine from the simulation panel
2. Choose a flight mode and run cycles
3. Click **RUN ENSEMBLE PREDICTION** to get AI-driven RUL estimates from all 4 models
4. Navigate to other pages via the sidebar for fleet-wide analysis, maintenance scheduling, and executive reporting

### Output Directory Structure

After training, the outputs directory will contain:

```
outputs/
|-- FD001/
|   |-- lstm_autoencoder/
|   |   |-- models/lstm_autoencoder_best_model.h5
|   |   |-- artifacts/feature_scaler.pkl
|   |   |-- artifacts/feature_columns.pkl
|   |   |-- artifacts/sensor_stats.pkl
|   |   |-- plots/
|   |   |-- reports/
|   |-- gru_lstm/
|   |-- multi_branch/
|   |-- resnet_lstm/
|-- FD002/
|-- FD003/
|-- FD004/
|-- comparison_summary_FD001.csv ... comparison_summary_FD004.csv
|-- detailed_comparison_FD001.txt ... detailed_comparison_FD004.txt
```

---

## 8. Business Value Proposition

### The Cost of Reactive Maintenance

In commercial aviation, an unplanned engine removal (UER) costs an airline between $500,000 and $2,500,000 per event when factoring in:
- Emergency maintenance labor and parts
- Aircraft-on-ground (AOG) downtime
- Flight cancellations and passenger rebooking
- Regulatory inspection requirements
- Reputational impact

Calendar-based maintenance, while safer, leads to over-servicing: engines are pulled from service with significant useful life remaining, wasting maintenance budget and reducing aircraft availability.

### How FleetGuard Changes the Equation

| Maintenance Strategy | Cost Driver | FleetGuard Impact |
|---------------------|-------------|-------------------|
| **Reactive** (fix after failure) | Emergency repairs: very high cost per event | Eliminated -- failures predicted before they occur |
| **Preventive** (fixed intervals) | Over-maintenance: engines serviced too early | Reduced -- maintenance timed to actual degradation state |
| **Predictive** (FleetGuard) | Optimized timing: intervene at the right moment | AI-driven scheduling minimizes both risk and waste |

### Quantified Benefits

Based on system configuration parameters and industry benchmarks:

| Benefit Category | Estimated Impact |
|-----------------|-----------------|
| Reduction in unplanned engine removals | Significant -- critical engines identified 30+ cycles in advance |
| Maintenance scheduling optimization | AI-driven priority scoring and resource allocation |
| Emergency maintenance cost avoidance | $10,000 per avoided emergency intervention (system baseline) |
| Scheduled maintenance savings vs. emergency | 50% cost reduction (scheduled: $5,000 vs. emergency: $10,000) |
| Flight cancellation avoidance | $50,000 per avoided cancellation (system baseline) |
| Downtime cost reduction | $500/hour of avoided aircraft-on-ground time |
| Fleet utilization improvement | Higher availability through optimized maintenance windows |

### Fleet Health Visibility

FleetGuard provides continuous fleet-wide health visibility that is simply not possible with manual inspection regimes:

- **Real-time RUL tracking** for every engine in the fleet
- **Automated alert generation** when engines cross critical thresholds
- **Trend analysis** showing degradation trajectories over time
- **Model confidence scores** so operators know how trustworthy each prediction is
- **Executive dashboards** translating technical metrics into business KPIs

### Return on Investment Drivers

1. **Fewer unplanned AOG events.** Each prevented UER saves hundreds of thousands of dollars.
2. **Extended time-on-wing.** Engines remain in service until their predicted optimal maintenance point, not an arbitrary calendar date.
3. **Optimized parts inventory.** Maintenance can be scheduled in advance, allowing just-in-time parts procurement.
4. **Regulatory compliance.** A data-driven predictive maintenance program strengthens safety cases with regulators.
5. **Operational confidence.** Dispatch decisions backed by quantified engine health data rather than conservative assumptions.

---

## 9. Technical Specifications

### Technology Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Deep Learning Framework | TensorFlow / Keras | Model training and inference |
| Dashboard Framework | Streamlit | Multi-page interactive web application |
| Visualization | Plotly | Interactive charts with dark theme |
| Data Processing | NumPy, Pandas | Numerical computation and data manipulation |
| Feature Engineering | scikit-learn | Standard scaling, preprocessing |
| Model Serialization | HDF5 (.h5), joblib (.pkl) | Model weights and preprocessing artifact storage |
| Language | Python 3.8+ | All components |

### Model Architecture Specifications

| Architecture | Total Layers | Key Layer Types | Designed For |
|-------------|-------------|-----------------|-------------|
| LSTM Autoencoder | Encoder(3 LSTM) + Prediction Head(4 Dense) | LSTM, Dense, BatchNorm, Dropout | Anomaly detection + RUL |
| GRU-LSTM Hybrid | 2 GRU + 2 BiLSTM + 3 Dense | GRU, Bidirectional LSTM, Dense, BatchNorm, Dropout | Balanced accuracy/efficiency |
| Multi-Branch CNN-LSTM | 3 parallel branches (CNN+LSTM each) + Fusion(3 Dense) | Conv1D, MaxPool, LSTM, Dense, BatchNorm, Dropout | Multi-scale sensor fusion |
| ResNet-LSTM | 1 Conv + 3 Residual Blocks + 2 LSTM + 2 Dense | Conv1D, Add (residual), LSTM, Dense, BatchNorm, Dropout | Deep feature extraction |

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Sequence length | 50 cycles |
| Overlap | 50% |
| Maximum epochs | 120 |
| Validation split | 20% (by engine, no leakage) |
| RUL cap | 130 cycles |
| Random seed | 42 |
| Loss function | MSE (Mean Squared Error) |
| Early stopping | Yes (patience varies by architecture) |
| Batch normalization | Applied after all major layers |
| Dropout | 0.2 - 0.4 (progressive through network depth) |
| Recurrent dropout | 0.2 |

### Dashboard Configuration

| Parameter | Value |
|-----------|-------|
| Default dataset | FD001 |
| Default engines | 5 |
| Health threshold: Healthy | RUL > 80 cycles |
| Health threshold: Warning | 30 < RUL <= 80 cycles |
| Health threshold: Critical | RUL <= 30 cycles |
| Maximum RUL after maintenance | 110 cycles |
| Refresh interval | 1000 ms |
| Maximum alert history | 100 entries |
| Maximum event log | 500 entries |

### Flight Simulation Modes

| Mode | Degradation Rate | Description |
|------|-----------------|-------------|
| Normal Operations | 1.0x baseline | Standard degradation |
| High-Stress Flight | 2.0x baseline | Accelerated wear |
| Emergency Conditions | 3.5x baseline | Severe degradation |
| Ground Idle | 0.3x baseline | Minimal wear |
| Maintenance | -5.0 (recovery) | RUL restoration |

### Maintenance Cost Parameters

| Category | Cost |
|----------|------|
| Emergency maintenance | $10,000 per event |
| Scheduled maintenance | $5,000 per event |
| Routine maintenance | $2,000 per event |
| Inspection | $500 per event |
| Downtime cost | $500 per hour |
| Flight cancellation cost | $50,000 per cancellation |

### Alert Configuration

| Alert Type | Severity | Threshold |
|------------|----------|-----------|
| Critical RUL | HIGH | RUL <= 20 cycles |
| Warning RUL | MEDIUM | RUL <= 50 cycles |
| Anomaly Detected | HIGH | Anomaly score > 0.8 |
| Rapid Degradation | HIGH | Degradation rate > 2.0x |
| Maintenance Due | MEDIUM | RUL <= 30 cycles |
| Sensor Fault | MEDIUM | Confidence < 0.7 |
| Model Disagreement | LOW | Agreement < 0.5 |

### Operational Algorithms

The dashboard implements seven operational algorithms:

| Algorithm | Name | Purpose |
|-----------|------|---------|
| Algorithm 1 | Multi-Model RUL Prediction | Ensemble prediction with confidence scoring |
| Algorithm 2 | Fleet Health Assessment | Fleet-wide health scoring and ranking |
| Algorithm 3 | Maintenance Optimization | AI-driven scheduling with resource allocation |
| Algorithm 4 | Real-Time Monitoring | Continuous sensor monitoring and alert generation |
| Algorithm 5 | Flight Operations | Dispatch readiness and route risk assessment |
| Algorithm 6 | System Orchestration | Coordination across all algorithms |
| Algorithm 7 | Performance Analytics | Model monitoring and comparison |

---

*Document prepared for FleetGuard Predictive Fleet Management System.*
*All performance metrics are validated on the NASA C-MAPSS benchmark dataset.*
*For technical inquiries, refer to the source code and training reports in the outputs directory.*
