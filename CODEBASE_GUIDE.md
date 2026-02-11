# Codebase Technical Walkthrough Guide

## Predictive Fleet Management System -- NASA C-MAPSS Deep Learning

**Project Title:** Remaining Useful Life (RUL) Prediction for Turbofan Engines Using
Deep Learning Ensemble Methods on NASA C-MAPSS Data

**Purpose of This Document:** This guide explains every part of the codebase -- every file,
every major class/function, data flows, and how all the pieces connect -- so that the
developer can walk their seniors through the project during a technical review.

---

## Table of Contents

1. [High-Level Architecture](#1-high-level-architecture)
2. [Project Directory Structure](#2-project-directory-structure)
3. [Key Concepts and Terminology](#3-key-concepts-and-terminology)
4. [Training Pipeline (src/)](#4-training-pipeline-src)
    - 4.1 [Main Pipeline Orchestrator (main_pipeline.py)](#41-main-pipeline-orchestrator-main_pipelinepy)
    - 4.2 [Data Loading (src/data/loader.py)](#42-data-loading-srcdataloaderpy)
    - 4.3 [Data Preprocessing (src/data/preprocessor.py)](#43-data-preprocessing-srcdatapreprocessorpy)
    - 4.4 [Model Architectures (src/models/final_models_architectures.py)](#44-model-architectures-srcmodelsfinal_models_architecturespy)
    - 4.5 [Custom Loss Functions (src/models/losses.py)](#45-custom-loss-functions-srcmodelslossepy)
    - 4.6 [Model Training (src/models/final_models_training.py)](#46-model-training-srcmodelsfinal_models_trainingpy)
    - 4.7 [Evaluation Metrics (src/evaluation/metrics.py)](#47-evaluation-metrics-srcevaluationmetricspy)
    - 4.8 [Visualization (src/evaluation/visualization.py)](#48-visualization-srcevaluationvisualizationpy)
    - 4.9 [Fleet Optimization (src/optimization/fleet_manager.py)](#49-fleet-optimization-srcoptimizationfleet_managerpy)
    - 4.10 [Configuration (src/utils/config.py)](#410-configuration-srcutilsconfigpy)
5. [Dashboard Application (dashboard/)](#5-dashboard-application-dashboard)
    - 5.1 [Dashboard Configuration (dashboard/config/settings.py)](#51-dashboard-configuration-dashboardconfigsettingspy)
    - 5.2 [Model Manager (dashboard/core/model_manager.py)](#52-model-manager-dashboardcoremodel_managerpy)
    - 5.3 [Dashboard API (dashboard/core/dashboard_api.py)](#53-dashboard-api-dashboardcoredashboard_apipy)
    - 5.4 [Flight Simulator (dashboard/data/real_data_flight_simulator.py)](#54-flight-simulator-dashboarddatareal_data_flight_simulatorpy)
    - 5.5 [Main Dashboard Entry Point (dashboard/main.py)](#55-main-dashboard-entry-point-dashboardmainpy)
    - 5.6 [Dashboard Pages](#56-dashboard-pages)
    - 5.7 [Algorithms Module](#57-algorithms-module)
    - 5.8 [Supporting Dashboard Modules](#58-supporting-dashboard-modules)
6. [Data Files (data/)](#6-data-files-data)
7. [Trained Model Outputs (outputs/)](#7-trained-model-outputs-outputs)
8. [End-to-End Data Flow](#8-end-to-end-data-flow)
    - 8.1 [Training Data Flow](#81-training-data-flow)
    - 8.2 [Dashboard Runtime Data Flow](#82-dashboard-runtime-data-flow)
    - 8.3 [Prediction Data Flow (Inference)](#83-prediction-data-flow-inference)
9. [Model Architecture Deep Dive](#9-model-architecture-deep-dive)
10. [How the Ensemble Works](#10-how-the-ensemble-works)
11. [Feature Engineering and Scaling](#11-feature-engineering-and-scaling)
12. [Session State Architecture (Dashboard)](#12-session-state-architecture-dashboard)
13. [How to Run the System](#13-how-to-run-the-system)
14. [Dependencies](#14-dependencies)

---

## 1. High-Level Architecture

The system has two major subsystems:

```
+------------------------------------------------------+
|                  TRAINING SUBSYSTEM                   |
|   main_pipeline.py  -->  src/  modules                |
|   Trains 4 DL models on 4 NASA C-MAPSS datasets      |
|   Saves: .h5 models, .pkl scalers, .pkl features      |
+------------------------------------------------------+
                          |
                          |  outputs/ folder
                          v
+------------------------------------------------------+
|                  DASHBOARD SUBSYSTEM                  |
|   dashboard/main.py  (Streamlit)                      |
|   Loads trained models, runs real-time inference       |
|   Interactive fleet monitoring with cockpit-style UI   |
+------------------------------------------------------+
```

**Training subsystem** (`main_pipeline.py` + `src/`): Orchestrates the complete machine
learning pipeline -- data loading, preprocessing, model building, training, evaluation,
and artifact saving. Trains 4 deep learning architectures across all 4 C-MAPSS subsets.

**Dashboard subsystem** (`dashboard/`): A Streamlit web application that loads the trained
models, simulates a fleet of turbofan engines using real C-MAPSS test data, runs live
inference through the 4-model ensemble, and visualizes everything through an aviation
cockpit-style dark-themed interface.

---

## 2. Project Directory Structure

```
finalproject_prelfs/
|
|-- main_pipeline.py                    # Training orchestrator (entry point)
|
|-- src/                                # Training-side source code
|   |-- __init__.py
|   |-- data/
|   |   |-- loader.py                  # CMAPSSDataLoader class
|   |   |-- preprocessor.py            # RUL labeling, feature selection, scaling, sequences
|   |-- models/
|   |   |-- final_models_architectures.py  # 4 priority + 7 baseline model definitions
|   |   |-- final_models_training.py       # EnhancedModelTrainer, EnhancedModelCompiler
|   |   |-- losses.py                      # Custom loss functions (asymmetric, NASA, etc.)
|   |   |-- training.py                    # (Legacy/unused training module)
|   |-- evaluation/
|   |   |-- metrics.py                 # ComprehensiveEvaluator, RULMetrics, NASA score
|   |   |-- visualization.py           # ResultsVisualizer (matplotlib plots)
|   |-- optimization/
|   |   |-- fleet_manager.py           # FleetOptimizationSystem, MaintenanceScheduler
|   |-- utils/
|       |-- config.py                  # SystemConfig with DataConfig, ModelConfig, etc.
|
|-- dashboard/                          # Streamlit dashboard application
|   |-- main.py                        # Entry point: streamlit run main.py
|   |-- config/
|   |   |-- settings.py               # All dashboard configuration & model metadata
|   |-- core/
|   |   |-- model_manager.py          # Loads .h5 models, runs real inference
|   |   |-- dashboard_api.py          # Session state management API
|   |   |-- data_manager.py           # Data loading/caching utility
|   |   |-- utils.py                  # Core utility helpers
|   |-- data/
|   |   |-- real_data_flight_simulator.py  # Engine simulation with real C-MAPSS data
|   |   |-- fleet_state.py            # FleetStateManager for state tracking
|   |   |-- scenario_loader.py        # Pre-built scenario loading
|   |-- algorithms/
|   |   |-- algorithm_1_rul_prediction.py     # Multi-model RUL prediction system
|   |   |-- algorithm_2_fleet_health.py       # Fleet health assessment
|   |   |-- algorithm_3_maintenance.py        # Maintenance scheduling optimization
|   |   |-- algorithm_4_monitoring.py         # Real-time monitoring
|   |   |-- algorithm_5_flight_ops.py         # Flight operations optimization
|   |   |-- algorithm_6_orchestration.py      # System orchestration
|   |   |-- algorithm_7_performance.py        # Performance analytics
|   |-- components/
|   |   |-- alerts.py                 # Alert UI components
|   |   |-- reports.py                # Report generation components
|   |   |-- visualization.py          # Shared visualization components
|   |-- pages/
|   |   |-- executive_summary.py      # Executive KPIs and cost analysis
|   |   |-- fleet_overview.py         # Fleet-wide health monitoring
|   |   |-- engine_details.py         # Individual engine deep-dive
|   |   |-- flight_operations.py      # Dispatch board and readiness
|   |   |-- maintenance_scheduling.py # Maintenance schedule with Algorithm 3
|   |   |-- alerts_notifications.py   # Alert management center
|   |   |-- system_performance.py     # Model performance analytics
|   |-- logs/                         # Dashboard runtime logs
|   |-- requirements.txt              # Dashboard-specific dependencies
|
|-- data/                              # NASA C-MAPSS raw dataset files
|   |-- train_FD001.txt ... train_FD004.txt
|   |-- test_FD001.txt  ... test_FD004.txt
|   |-- RUL_FD001.txt   ... RUL_FD004.txt
|   |-- readme.txt
|
|-- outputs/                           # Trained models and artifacts
|   |-- FD001/ through FD004/
|       |-- gru_lstm/
|       |-- resnet_lstm/
|       |-- multi_branch/
|       |-- lstm_autoencoder/
|           |-- models/                # .h5 model weights
|           |-- artifacts/             # feature_scaler.pkl, feature_columns.pkl
|           |-- logs/                  # TensorBoard event files
|           |-- plots/                 # Training/evaluation plots
|           |-- reports/               # Text reports
```

---

## 3. Key Concepts and Terminology

### RUL (Remaining Useful Life)
The number of operational cycles remaining before an engine reaches failure. A cycle
represents one flight operation. RUL = 0 means the engine has failed. During training,
RUL is capped at 130 (a standard practice in C-MAPSS literature) because engines in
their early life have a constant health that does not convey useful degradation
information.

### NASA C-MAPSS Dataset
Commercial Modular Aero-Propulsion System Simulation (C-MAPSS). A collection of
simulated turbofan engine degradation data from NASA. Each engine runs from some
initial healthy state to failure. The data contains:

| Dataset | Train Engines | Test Engines | Operating Conditions | Fault Modes |
|---------|--------------|-------------|---------------------|-------------|
| FD001   | 100          | 100         | 1 (Sea Level)       | 1 (HPC Degradation) |
| FD002   | 260          | 259         | 6 (Multiple)        | 1 (HPC Degradation) |
| FD003   | 100          | 100         | 1 (Sea Level)       | 2 (HPC + Fan Degradation) |
| FD004   | 248          | 249         | 6 (Multiple)        | 2 (HPC + Fan Degradation) |

Each row contains: `engine_id`, `cycle`, 3 operational settings, and 21 sensor readings.

### Sequence Length
Models consume a sliding window of 50 consecutive cycles of sensor readings. This is
the temporal context the model uses to predict how many cycles remain. Input shape to
every model is `(50, 24)` -- 50 time steps with 24 features (3 op_settings + 21 sensors).

### Feature Scaling
`sklearn.preprocessing.StandardScaler` is fitted on training data and the same scaler
is used during inference. The scaler object is saved as `feature_scaler.pkl` and loaded
by the dashboard for runtime predictions.

### Ensemble Prediction
All 4 models predict RUL independently, then a weighted average produces the final
ensemble prediction. Weights are derived from each model's training RMSE performance
(better models get more weight). The weights are stored in `dashboard/config/settings.py`
inside the `DATASET_INFO` dictionary.

### Health Status Thresholds
- **Healthy**: RUL > 80 cycles
- **Warning**: 30 < RUL <= 80 cycles
- **Critical**: RUL <= 30 cycles

---

## 4. Training Pipeline (src/)

### 4.1 Main Pipeline Orchestrator (main_pipeline.py)

**File:** `main_pipeline.py` (root directory)

This is the main entry point for training. It defines the `PredictiveMaintenancePipeline`
class that orchestrates the entire training workflow.

**Class: `PredictiveMaintenancePipeline`**

Constructor parameters:
- `data_path`: Path to the `data/` folder containing C-MAPSS .txt files
- `output_dir`: Where to save trained models and artifacts
- `enable_logs`: Whether to create TensorBoard log files

Key methods:

```python
def load_data(self, dataset='FD001')
```
Calls `CMAPSSDataLoader.load_dataset()` to read train/test/RUL files.

```python
def preprocess_data(self, sequence_length=50, overlap=0.5)
```
Calls `CMAPSSPreprocessor.preprocess_training_data()` which:
1. Adds RUL labels (capped at 130)
2. Selects features (removes low-variance sensors)
3. Scales features with StandardScaler
4. Creates overlapping sequences of length 50
Then splits data into 80/20 train/validation by engine ID.

```python
def build_and_train_model(self, architecture='gru_lstm', epochs=100, ...)
```
Builds the specified architecture via `ModelBuilder.build_model()`, compiles it with
architecture-specific optimizer settings via `EnhancedModelCompiler.compile_model()`,
and trains it via `EnhancedModelTrainer.train_model()`.

```python
def evaluate_model(self, generate_plots=True)
```
Runs `model.predict()` on train and validation sets, computes comprehensive metrics
via `ComprehensiveEvaluator`, and generates visualization plots.

```python
def run_complete_pipeline(self, dataset, architecture, ...)
```
Runs all steps end-to-end: load -> preprocess -> build/train -> evaluate -> fleet demo ->
save -> generate report.

**Function: `main()`**

The `main()` function at module level defines the experiment configuration:

```python
config = {
    'datasets': ['FD001', 'FD002', 'FD003', 'FD004'],
    'priority_architectures': ['gru_lstm', 'resnet_lstm', 'multi_branch', 'lstm_autoencoder'],
    'sequence_length': 50,
    'epochs': 120,
}
```

It iterates over every (dataset, architecture) combination, creating a separate
`PredictiveMaintenancePipeline` instance for each. Each combination gets its own output
directory: `outputs/{dataset}/{architecture}/`. After each dataset, it produces a CSV
comparison summary (`outputs/comparison_summary_{dataset}.csv`) and a detailed text
report (`outputs/detailed_comparison_{dataset}.txt`).

**What gets saved per (dataset, architecture):**
- `models/{arch}_best_model.h5` -- The best model checkpoint (lowest val_loss)
- `models/{arch}_rul_model.h5` -- The final model after training
- `artifacts/feature_scaler.pkl` -- The fitted StandardScaler
- `artifacts/feature_columns.pkl` -- List of selected feature column names
- `artifacts/sensor_stats.pkl` -- Sensor statistics dictionary
- `plots/` -- Comprehensive evaluation plots (PNG)
- `reports/` -- Final text reports, fleet analysis reports
- `logs/` -- TensorBoard event files (if enabled)

---

### 4.2 Data Loading (src/data/loader.py)

**File:** `src/data/loader.py`

**Class: `CMAPSSDataLoader`**

Responsible for reading raw NASA C-MAPSS text files from disk.

```python
class CMAPSSDataLoader:
    def __init__(self, data_path: str)      # Validates path exists
    def load_dataset(self, dataset='FD001')  # Returns (train_df, test_df, rul_df)
    def load_all_datasets(self)              # Loads FD001-FD004
    def get_dataset_statistics(self, dataset) # Returns dict of stats
```

The column names are hard-coded to match C-MAPSS format:
```python
columns = ['engine_id', 'cycle', 'op_setting1', 'op_setting2', 'op_setting3']
columns += [f'sensor_{i}' for i in range(1, 24)]
```
Note: sensors 22 and 23 are typically empty/NaN columns from trailing spaces in the
data files. These get removed by `data.dropna(axis=1, how='all')`.

The files are space-delimited text files read with `pd.read_csv(file, sep=' ')`.

---

### 4.3 Data Preprocessing (src/data/preprocessor.py)

**File:** `src/data/preprocessor.py`

This is the most critical file for understanding how raw data becomes model-ready input.
It contains four classes:

**Class: `RULLabeler`**

```python
@staticmethod
def add_rul_labels(data, max_rul=130)
```
- For each engine, calculates RUL = max_cycle - current_cycle
- Caps RUL at `max_rul=130` (early cycles all get RUL=130)
- Adds `degradation_stage` column: Critical (0-30), Warning (30-80), Healthy (80-130), New (130+)

**Class: `IntelligentFeatureSelector`**

```python
def select_features(self, data) -> List[str]
```
- Runs `VarianceThreshold(threshold=0.01)` to remove constant/near-constant sensors
- Combines with domain-knowledge priority sensors (all 21 mapped sensors)
- Returns a list of selected feature names like `['op_setting1', 'op_setting2', 'op_setting3', 'sensor_1', ..., 'sensor_21']`
- Typically yields ~24 features (3 operational settings + ~21 variable sensors)

The sensor mapping is documented inline, for example:
```
sensor_1  -> T2   -- Total temperature at fan inlet (deg R)
sensor_7  -> P30  -- Total pressure at HPC outlet (psia)
sensor_12 -> phi  -- Ratio of fuel flow to Ps30 (pps/psi)
```

**Class: `SequenceCreator`**

```python
def create_sequences(self, data, feature_columns, sequence_length=50, overlap=0.5)
```
- Fits `StandardScaler` on the selected features (first call) or transforms (subsequent calls)
- For each engine, creates sliding windows of `sequence_length=50` with `step_size = 50 * (1 - 0.5) = 25`
- Returns: `(X, y, engine_ids, cycles)` where X shape is `(num_sequences, 50, n_features)`
- Target `y` is the RUL value at the last time step of each sequence

**Class: `CMAPSSPreprocessor`**

The main facade that combines all three classes:

```python
def preprocess_training_data(self, train_data, sequence_length=50, overlap=0.5)
```
1. `RULLabeler.add_rul_labels()` -- add RUL targets
2. `IntelligentFeatureSelector.select_features()` -- select informative features
3. `SequenceCreator.create_sequences()` -- scale and window the data

```python
def get_preprocessing_artifacts(self) -> Dict
```
Returns and saves:
- `scaler`: The fitted StandardScaler object
- `selected_features`: List of feature column names in their exact order
- `sensor_stats`: Per-sensor statistics dictionary
- `max_rul`: The RUL cap value (130)

**CRITICAL:** The order of features in `selected_features` determines the column
ordering that models expect at inference time. The dashboard must use this exact same
order when constructing input data.

---

### 4.4 Model Architectures (src/models/final_models_architectures.py)

**File:** `src/models/final_models_architectures.py`

This file defines all neural network architectures. There are 4 priority models
(optimized for C-MAPSS) and 7 baseline models (for comparison).

**Custom Layers:**

`AttentionLayer(tf.keras.layers.Layer)`: Implements Bahdanau-style additive attention
with learnable weight matrix W, bias b, and context vector u. Computes attention weights
via softmax and returns a weighted sum of input time steps.

`PositionalEncoding(tf.keras.layers.Layer)`: Adds sinusoidal positional encoding to
input sequences (used by the Transformer model). Generates sin/cos position vectors
of dimension `d_model`.

**Class: `ModelArchitectures`** -- Static methods for each architecture:

#### Priority Model 1: GRU-LSTM Hybrid (`build_gru_lstm`)

*Novel research contribution.* Combines GRU's computational efficiency with LSTM's
long-term memory capability.

```
Input (50, 24)
  |-> GRU(128, return_sequences=True) + BatchNorm
  |-> GRU(64, return_sequences=True) + BatchNorm
  |-> Bidirectional LSTM(128, return_sequences=True) + BatchNorm
  |-> Bidirectional LSTM(64, return_sequences=False) + BatchNorm
  |-> Dense(128, relu) + BatchNorm + Dropout(0.4)
  |-> Dense(64, relu) + BatchNorm + Dropout(0.3)
  |-> Dense(32, relu) + Dropout(0.2)
  |-> Dense(1, linear) --> RUL prediction
```

**Design rationale:** GRU layers first extract efficient short-to-medium-term features
(fewer gates than LSTM, so faster). Then Bidirectional LSTM layers capture long-range
temporal dependencies in both forward and backward directions. This two-stage design
balances speed and accuracy.

#### Priority Model 2: ResNet-LSTM (`build_resnet_lstm`)

*Designed for maximum accuracy.* Uses residual (skip) connections from ResNet to
prevent vanishing gradients in deep networks.

```
Input (50, 24)
  |-> Conv1D(64, k=3, relu) + BatchNorm           [initial extraction]
  |
  |-> Residual Block 1:
  |     Conv1D(64, k=3, relu) + BN
  |     Conv1D(64, k=3) + BN
  |     Add(input_to_block) + ReLU + Dropout(0.2)
  |
  |-> Residual Block 2:  (same structure)
  |-> Residual Block 3:  (same structure)
  |
  |-> LSTM(128, return_sequences=True)
  |-> LSTM(64, return_sequences=False)
  |-> Dense(128, relu) + BN + Dropout(0.3)
  |-> Dense(64, relu) + Dropout(0.2)
  |-> Dense(1, linear) --> RUL prediction
```

**Design rationale:** The 3 residual blocks extract increasingly abstract spatial
features from sensor data while the skip connections ensure stable gradient flow. The
LSTM layers then model temporal degradation patterns. Best suited for complex scenarios
like FD003/FD004 with multiple fault modes.

#### Priority Model 3: Multi-Branch CNN-LSTM (`build_multi_branch_cnn_lstm`)

*Multi-scale sensor fusion architecture.*

```
Input (50, 24)
  |
  |-> Branch 1 (Short-term, kernel=3):
  |     Conv1D(48, k=3) + BN + Conv1D(48, k=3) + BN + MaxPool + LSTM(64)
  |
  |-> Branch 2 (Medium-term, kernel=5):
  |     Conv1D(48, k=5) + BN + Conv1D(48, k=5) + BN + MaxPool + LSTM(64)
  |
  |-> Branch 3 (Long-term, kernel=7):
  |     Conv1D(48, k=7) + BN + Conv1D(48, k=7) + BN + MaxPool + LSTM(64)
  |
  |-> Concatenate [branch1, branch2, branch3]  (64+64+64 = 192 dims)
  |-> Dense(192, relu) + BN + Dropout(0.4)
  |-> Dense(96, relu) + BN + Dropout(0.3)
  |-> Dense(48, relu) + Dropout(0.2)
  |-> Dense(1, linear) --> RUL prediction
```

**Design rationale:** Different kernel sizes (3, 5, 7) capture degradation patterns at
different time scales. Short kernels detect sudden changes; long kernels detect gradual
trends. The fusion layer learns to weight these different views.

#### Priority Model 4: LSTM Autoencoder (`build_lstm_autoencoder`)

*Dual-purpose: anomaly detection + RUL prediction.*

```
Input (50, 24)
  |
  |-- ENCODER:
  |   |-> LSTM(128, return_sequences=True) + BN
  |   |-> LSTM(64, return_sequences=True) + BN
  |   |-> LSTM(32, return_sequences=False) + BN  [bottleneck]
  |
  |-- RUL BRANCH (from bottleneck):
  |   |-> Dense(64, relu) + BN + Dropout(0.3)
  |   |-> Dense(32, relu) + BN + Dropout(0.2)
  |   |-> Dense(16, relu)
  |   |-> Dense(1, linear) --> RUL prediction
```

**Design rationale:** The encoder compresses 50 time steps of 24-dimensional sensor data
into a 32-dimensional bottleneck representation. This bottleneck captures the essential
degradation state. In a full autoencoder, a decoder would reconstruct the input (useful
for anomaly detection via reconstruction error). Here, only the RUL prediction branch is
used for training, but the architecture supports adding a decoder for health monitoring.

**Class: `ModelBuilder`**

The factory class that maps string keys to builder functions:

```python
PRIORITY_ARCHITECTURES = {
    'gru_lstm':          ModelArchitectures.build_gru_lstm,
    'resnet_lstm':       ModelArchitectures.build_resnet_lstm,
    'multi_branch':      ModelArchitectures.build_multi_branch_cnn_lstm,
    'lstm_autoencoder':  ModelArchitectures.build_lstm_autoencoder,
}
```

```python
def build_model(self, architecture_type, input_shape, **kwargs) -> Model
```
Looks up the architecture in `AVAILABLE_ARCHITECTURES` and calls the appropriate
static method. For `lstm_autoencoder`, it also passes `encoding_dim=32`.

---

### 4.5 Custom Loss Functions (src/models/losses.py)

**File:** `src/models/losses.py`

Defines custom loss functions specific to RUL prediction:

| Loss Function | Description |
|---------------|-------------|
| `asymmetric_loss` | Penalizes late predictions (under-estimating RUL) 10x more than early predictions. Safety-motivated: missing a failure is worse than false alarm. |
| `huber_asymmetric_loss` | Combines Huber loss (robust to outliers) with asymmetric penalty. |
| `nasa_scoring_loss` | Differentiable version of the NASA asymmetric scoring function. Uses exponential penalties: `exp(-d/10)-1` for late, `exp(d/13)-1` for early. |
| `quantile_loss` | Quantile regression loss for uncertainty estimation. |
| `focal_mse_loss` | Focuses training on hard-to-predict samples by upweighting large errors. |

**Class: `LossSelector`** provides `get_loss_function(loss_type, **kwargs)` to retrieve
any loss by name. The default training configuration uses standard `'mse'`.

---

### 4.6 Model Training (src/models/final_models_training.py)

**File:** `src/models/final_models_training.py`

The most complex training module. Contains three major classes:

**Class: `AdvancedCallbacks`**

Defines custom Keras callbacks:

`RULProgressCallback`: The core monitoring callback. On each epoch end, it:
1. Runs `model.predict()` on the validation set
2. Computes NASA asymmetric score
3. Computes tolerance-band accuracy (within 10, 20, 30 cycles)
4. Computes prediction bias (early vs late percentage)
5. Computes correlation metrics (Pearson, MASE)
6. Optionally tracks gradient norms via `GradientTape`
7. Stores all metrics in `self.epoch_metrics` list

Also provides factory methods for standard callbacks:
- `create_early_stopping()`: Monitors val_loss, patience varies by architecture (20-30)
- `create_model_checkpoint()`: Saves best model to `.h5`
- `create_lr_scheduler()`: ReduceLROnPlateau with architecture-specific settings
- `create_tensorboard()`: TensorBoard logging

**Class: `EnhancedModelCompiler`**

Architecture-specific optimizer configurations:

```python
ARCHITECTURE_CONFIGS = {
    'gru_lstm':         {'optimizer': 'adam', 'lr': 1e-3, 'clipnorm': 1.0},
    'resnet_lstm':      {'optimizer': 'adam', 'lr': 1e-3, 'clipnorm': 1.0},
    'multi_branch':     {'optimizer': 'adam', 'lr': 1e-3, 'clipnorm': 0.5},
    'lstm_autoencoder': {'optimizer': 'adam', 'lr': 5e-4, 'clipnorm': 0.5},
}
```

The `compile_model()` method sets up the optimizer, loss function, and metrics
(`['mae', 'mse', 'mape']`). Gradient clipping via `clipnorm` prevents exploding
gradients in recurrent architectures.

**Class: `EnhancedModelTrainer`**

The main training executor:

```python
def train_model(self, model, X_train, y_train, X_val, y_val,
                architecture_type, epochs, batch_size, ...)
```

Architecture-specific training parameters:

| Architecture | Batch Size | Epochs | Early Stop Patience | LR Patience |
|-------------|-----------|--------|-------------------|------------|
| gru_lstm | 64 | 120 | 25 | 12 |
| resnet_lstm | 128 | 120 | 25 | 12 |
| multi_branch | 64 | 120 | 25 | 12 |
| lstm_autoencoder | 64 | 150 | 30 | 15 |

The method:
1. Determines optimal batch size and epoch count for the architecture
2. Creates architecture-specific callbacks
3. Sets random seeds (42) for reproducibility
4. Calls `model.fit()` with the callback list
5. Returns `(history, callbacks)` for post-training analysis

`get_enhanced_training_summary()`: Extracts a comprehensive summary dictionary from the
training history and custom callback metrics, including convergence epoch, improvement
rate, final scores, gradient statistics, and training time.

`save_training_artifacts()`: Persists training history JSON, training summary JSON,
epoch metrics JSON, and training plots (loss, MAE, learning rate, MAPE curves).

---

### 4.7 Evaluation Metrics (src/evaluation/metrics.py)

**File:** `src/evaluation/metrics.py`

**Class: `RULMetrics`** -- Domain-specific evaluation functions:

`nasa_asymmetric_score(y_true, y_pred)`: The standard NASA C-MAPSS scoring metric.
Late predictions (under-predicting RUL) are penalized more heavily:
```
d = y_pred - y_true
score = mean( exp(-d/10) - 1  if d < 0   else   exp(d/13) - 1 )
```
Lower is better.

`prediction_bias_analysis()`: Counts early vs. late predictions, computes mean errors
for each direction, and the bias ratio.

`prognostic_horizon_analysis()`: Evaluates accuracy across RUL ranges (0-30, 30-80,
80-130, 130+). Critical-range accuracy is especially important for safety.

`maintenance_decision_metrics()`: Converts RUL predictions into binary maintenance
decisions at a threshold (e.g., 30 cycles) and computes precision, recall, F1, and the
missed-maintenance rate.

**Class: `ComprehensiveEvaluator`**

Orchestrates all metrics:
```python
def evaluate_model(self, y_true, y_pred, model_name) -> Dict
```
Returns a dictionary containing basic_metrics (RMSE, MAE, R2, MAPE), NASA score, bias
analysis, prognostic horizon, and maintenance metrics at thresholds [20, 30, 50].

---

### 4.8 Visualization (src/evaluation/visualization.py)

**File:** `src/evaluation/visualization.py`

**Class: `ResultsVisualizer`**

Generates matplotlib plots saved as high-resolution PNGs:

`plot_comprehensive_results()`: Creates a 2x3 subplot figure:
1. Predicted vs Actual scatter plot with R-squared
2. Error distribution histogram with mean/std annotation
3. Time series comparison (sample of 300 points)
4. Training loss history with best epoch marker
5. Error vs RUL level box plot (how error varies by degradation stage)
6. Metrics summary text panel

Also provides: `plot_fleet_health_dashboard()`, `plot_maintenance_schedule()`,
`plot_model_comparison()`, and `create_summary_dashboard()`.

---

### 4.9 Fleet Optimization (src/optimization/fleet_manager.py)

**File:** `src/optimization/fleet_manager.py`

Provides fleet-level analysis capabilities:

**Class: `HealthStatusManager`** -- Maps RUL to health status (Critical/Warning/Healthy).

**Class: `PredictionConfidenceEstimator`** -- Two confidence estimation methods:
- Monte Carlo Dropout: Runs inference multiple times with dropout enabled, uses
  prediction variance as uncertainty measure
- Ensemble Confidence: Uses standard deviation across multiple models

**Class: `FleetRULPredictor`** -- Predicts RUL for an entire fleet:
```python
def predict_single_aircraft(self, sensor_data, aircraft_id, sequence_length=50)
def predict_fleet_rul(self, fleet_sensor_data, sequence_length=50)
def get_priority_aircraft(self, fleet_predictions, top_n=5)
```

**Class: `MaintenanceScheduler`** -- Generates maintenance schedules with priority
ranking and cost estimation.

**Class: `FleetOptimizationSystem`** -- Facade that runs the complete fleet analysis:
predict fleet RUL -> generate maintenance schedule -> estimate costs -> identify priority
aircraft -> produce health summary.

---

### 4.10 Configuration (src/utils/config.py)

**File:** `src/utils/config.py`

Dataclass-based configuration system:

| Config Class | Parameters |
|-------------|-----------|
| `DataConfig` | data_path, dataset, sequence_length=50, overlap_ratio=0.5, max_rul=130 |
| `ModelConfig` | architecture, learning_rate=0.001, batch_size=64, epochs=100, loss_type |
| `TrainingConfig` | early_stopping_patience=20, lr_reduction_patience=10, monitor_metric |
| `FleetConfig` | maintenance_threshold=50, cost_per_maintenance_day=50000 |
| `OutputConfig` | output_dir, save_plots, plot_format, plot_dpi |

`SystemConfig`: Combines all config classes. Supports loading from JSON files and
environment variables. Provides `validate()` and `get_summary()` methods.

`ConfigPresets`: Pre-defined configurations for `development()`, `production()`,
`lightweight()`, and `research()` scenarios.

---

## 5. Dashboard Application (dashboard/)

### 5.1 Dashboard Configuration (dashboard/config/settings.py)

**File:** `dashboard/config/settings.py`

The single source of truth for all dashboard configuration. Key contents:

**Path Configuration:**
```python
DASHBOARD_ROOT = Path(__file__).parent.parent      # dashboard/
PROJECT_ROOT = DASHBOARD_ROOT.parent               # finalproject_prelfs/
OUTPUTS_PATH = PROJECT_ROOT / "outputs"
DATA_PATH = PROJECT_ROOT / "data"
```

**Model Configuration:**
```python
MODEL_TYPES = ['lstm_autoencoder', 'gru_lstm', 'multi_branch', 'resnet_lstm']

MODEL_DISPLAY_NAMES = {
    'lstm_autoencoder': 'LSTM Autoencoder',
    'gru_lstm': 'GRU-LSTM Hybrid',
    'multi_branch': 'Multi-Branch CNN-LSTM',
    'resnet_lstm': 'ResNet-LSTM',
}
```

**Dataset Performance Metadata (`DATASET_INFO`):**

This is the most important data structure in the dashboard. For each dataset, it stores
the empirical performance of every model:

```python
DATASET_INFO = {
    'FD001': {
        'conditions': 1, 'faults': 1,
        'fault_types': ['HPC Degradation'],
        'best_model': 'lstm_autoencoder',
        'best_rmse': 13.731,
        'model_performance': {
            'lstm_autoencoder': {'rmse': 13.731, 'mae': 10.483, 'r2': 0.897, 'weight': 0.35, 'rank': 1},
            'gru_lstm':         {'rmse': 16.994, 'mae': 14.142, 'r2': 0.846, 'weight': 0.25, 'rank': 2},
            'multi_branch':     {'rmse': 19.477, 'mae': 14.684, 'r2': 0.793, 'weight': 0.20, 'rank': 3},
            'resnet_lstm':      {'rmse': 21.398, 'mae': 15.393, 'r2': 0.750, 'weight': 0.20, 'rank': 4},
        }
    },
    # ... FD002, FD003, FD004 similarly
}
```

The `weight` values are the ensemble weights. They sum to 1.0 and are inversely
proportional to RMSE -- the model with lower RMSE gets higher weight.

**Best model per dataset:**
- FD001: LSTM Autoencoder (RMSE 13.731)
- FD002: ResNet-LSTM (RMSE 23.722)
- FD003: GRU-LSTM (RMSE 15.030)
- FD004: GRU-LSTM (RMSE 22.261)

**Health Thresholds:**
```python
HEALTH_THRESHOLDS = {'HEALTHY': 80, 'WARNING': 30, 'CRITICAL': 0}
```

**Helper functions:**
- `get_display_name(dataset, model_name)` -- Returns human-readable name
- `get_actual_model(dataset, display_or_actual)` -- Resolves model key from display name
- `get_dataset_best_model(dataset)` -- Returns best model for a dataset
- `get_model_path(dataset, model_type)` -- Builds full path to `.h5` file
- `get_artifacts_path(dataset, model_type)` -- Builds full path to artifacts directory
- `get_health_status(rul)` -- Maps RUL to Healthy/Warning/Critical

Additional configurations: simulation parameters, degradation rates, alert thresholds,
maintenance costs, sensor metadata, KPI definitions, user roles, and feature flags.

---

### 5.2 Model Manager (dashboard/core/model_manager.py)

**File:** `dashboard/core/model_manager.py`

This is the brain of the dashboard's prediction system. It loads trained `.h5` models
and their preprocessing artifacts, then runs real neural network inference.

**Data classes:**
- `ModelPrediction`: Container for a single model's output (predicted_rul, confidence,
  prediction_time, raw_prediction, preprocessing_stats)
- `EnsemblePrediction`: Container for weighted ensemble output (ensemble_rul,
  ensemble_confidence, individual_predictions, model_agreement, best_model, worst_model)

**Class: `ModelManager`**

```python
def load_models(self, dataset: str) -> bool
```
For each of the 4 model types, loads:
1. The `.h5` model file from `outputs/{dataset}/{model}/models/{model}_best_model.h5`
   using `tf.keras.models.load_model(..., compile=False)` with custom_objects for
   handling any metric name mismatches
2. Calls `_load_artifacts()` to load `feature_scaler.pkl` and `feature_columns.pkl`

Models and artifacts are cached in dictionaries keyed by `"{dataset}_{model}"`.

```python
def preprocess_data(self, data: pd.DataFrame, dataset, model_name, sequence_length=50)
```
1. Reorders DataFrame columns to match the training feature order (from `feature_columns.pkl`)
2. Applies the saved StandardScaler via `scaler.transform()`
3. Pads (with zeros) if fewer than 50 rows, or trims to last 50 rows if more
4. Reshapes to `(1, 50, n_features)` for model input

```python
def predict_single_model(self, data, dataset, model_name, sequence_length=50)
```
1. Preprocesses data via `preprocess_data()`
2. Runs `model.predict(X, verbose=0)` -- actual TensorFlow inference
3. Clips the raw prediction to [0, 130]
4. Calculates confidence from training RMSE: `confidence = 1.0 - (rmse / 130.0)`
5. Applies a padding penalty to confidence if heavy zero-padding was needed
6. Returns a `ModelPrediction` object

**No artificial offsets are applied.** The predicted RUL is the direct model output.

```python
def predict_ensemble(self, data, dataset, sequence_length=50, actual_rul=None)
```
1. Calls `predict_single_model()` for every loaded model
2. Retrieves per-model weights from `DATASET_INFO`
3. Computes weighted average: `ensemble_rul = sum(pred_i * weight_i) / sum(weights)`
4. Computes model agreement: `agreement = 1 / (1 + std_dev / mean_rul)`
   Higher agreement means models agree closely
5. Returns an `EnsemblePrediction` object

The `actual_rul` parameter is only used for debug logging, never for prediction.

---

### 5.3 Dashboard API (dashboard/core/dashboard_api.py)

**File:** `dashboard/core/dashboard_api.py`

A thin API layer over Streamlit's `st.session_state`. Every dashboard page imports
functions from here instead of directly accessing `st.session_state`.

Key functions:

```python
active_dataset() -> str                        # Currently selected dataset (FD001-FD004)
set_active_dataset(dataset_type)               # Set active dataset
has_fleet(dataset_type) -> bool                # Check if fleet is initialized
get_fleet(dataset_type) -> Dict[int, EngineState]  # Get all engines
get_engine(engine_id, dataset_type) -> EngineState  # Get single engine
update_engine(engine_obj, dataset_type)        # Update engine in state
get_simulator(dataset_type) -> RealDataFlightSimulator  # Get simulator instance
get_model_manager() -> ModelManager            # Get model manager instance
ensure_models_loaded(dataset_type) -> bool     # Load models if not loaded
```

```python
def run_ensemble_prediction_for_engine(engine_id, sequence_length=50, dataset_type=None)
```
Convenience function used by pages:
1. Gets the simulator and engine from session state
2. Creates sensor DataFrame via `simulator.create_sensor_dataframe(engine)`
3. Calls `model_manager.predict_ensemble(sensor_df, dataset, ...)`
4. Returns the `EnsemblePrediction` result

---

### 5.4 Flight Simulator (dashboard/data/real_data_flight_simulator.py)

**File:** `dashboard/data/real_data_flight_simulator.py`

The flight simulator uses **real NASA C-MAPSS test data** (not synthetic generation)
to ensure sensor readings are realistic and match what models were trained on.

**Enum: `FlightMode`**
```python
NORMAL       = "Normal Operations"     # 1x degradation
HIGH_STRESS  = "High-Stress Flight"    # 2x degradation
EMERGENCY    = "Emergency Conditions"  # 3.5x degradation
IDLE         = "Ground Idle"           # 0.3x degradation
MAINTENANCE  = "Post-Maintenance"      # recovery
```

**Dataclass: `EngineState`**

Holds the complete state of one engine:
- `engine_id`, `current_cycle`, `current_rul`, `dataset_type`
- `operating_condition`, `health_status`, `total_flights`
- `sensor_readings`: Dict of latest sensor values
- `degradation_rate`, `anomaly_detected`, `last_maintenance_cycle`
- `trajectory_data`: Full DataFrame of this engine's real test data
- `current_index`: Current position within the trajectory

**Class: `RealDataFlightSimulator`**

Constructor:
```python
def __init__(self, dataset_type="FD001", data_path="data")
```
Loads `test_{dataset}.txt` and `RUL_{dataset}.txt` from the data folder.

```python
def initialize_engine(self, engine_id, initial_rul=None) -> EngineState
```
1. Retrieves the real trajectory for `engine_id` from the test data
2. Looks up the ground-truth RUL from `RUL_{dataset}.txt`
3. Calculates RUL for each cycle: `RUL = true_final_rul + (max_cycle - cycle)`
4. Creates an `EngineState` starting at cycle index 0
5. Sensor readings include all 3 op_settings + 21 sensors

```python
def simulate_flight_cycle(self, engine, flight_mode) -> EngineState
```
Advances the engine by one cycle:
1. Moves `current_index` forward by 1 in the trajectory
2. Reads REAL sensor data from the next row of the trajectory
3. Decreases RUL by `1.0 * flight_mode_multiplier`
4. If trajectory is exhausted, loops back to the start (sensor data loops, RUL keeps decreasing)
5. Updates health_status based on new RUL
6. Randomly triggers anomaly_detected based on flight mode

**CRITICAL feature ordering in `create_sensor_dataframe()`:**

```python
def create_sensor_dataframe(self, engine, sequence_length=50) -> pd.DataFrame
```
Returns a DataFrame with exactly 24 columns in a specific "scrambled" order that
matches how the features were ordered during training:

```python
SCRAMBLED_ORDER = [
    'op_setting1', 'op_setting2', 'op_setting3',
    'sensor_13', 'sensor_3', 'sensor_18', 'sensor_15', 'sensor_17',
    'sensor_8', 'sensor_14', 'sensor_2', 'sensor_10', 'sensor_4',
    'sensor_21', 'sensor_11', 'sensor_5', 'sensor_12', 'sensor_6',
    'sensor_9', 'sensor_16', 'sensor_7', 'sensor_1', 'sensor_20', 'sensor_19'
]
```

This ordering is determined by how `IntelligentFeatureSelector` in the training
pipeline selected features. The saved `feature_columns.pkl` records this order, and the
model_manager also enforces it via its `preprocess_data()` method. The DataFrame returned
contains **only** these 24 feature columns, with no metadata columns (engine_id, cycle,
RUL) that could confuse the model.

```python
def apply_maintenance(self, engine, recovery_amount=30) -> EngineState
```
Increases RUL by `recovery_amount`, capped at 110 (engines do not become brand new).
Recovery amount varies by health: critical engines get up to 50, warning up to 40.

---

### 5.5 Main Dashboard Entry Point (dashboard/main.py)

**File:** `dashboard/main.py`

Run with: `streamlit run dashboard/main.py`

**Structure:**

1. **CSS Theme**: Injects approximately 170 lines of custom CSS for the aviation cockpit
   dark theme. Key design tokens:
   - Background: `#0a0e17` (app), `#0f1923` (panels)
   - Accent: `#00d4ff` (cyan)
   - Status colors: `#00ff88` (healthy/green), `#ffa500` (warning/amber), `#ff4444` (critical/red)
   - Font: `Courier New, monospace`

2. **Helper functions**:
   - `render_hud_metric(label, value, delta, delta_type)`: Generates HTML for a
     HUD-style metric card with label, large value, and delta indicator
   - `get_plotly_dark_layout(title, height)`: Returns a Plotly layout dictionary
     matching the dark theme

3. **Session State Initialization**:
   ```python
   st.session_state.fleet = {}           # {dataset: {engine_id: EngineState}}
   st.session_state.model_manager = None  # ModelManager instance
   st.session_state.simulators = {}       # {dataset: FlightSimulator}
   st.session_state.models_loaded = {}    # {dataset: True/False}
   st.session_state.history = []          # Event log
   ```

4. **Sidebar Control Panel**:
   - Dataset selector (FD001-FD004) with best model info
   - Fleet initialization: Creates FlightSimulator, initializes N engines with random
     initial RUL (80-130), stores in session_state
   - Model loading: Creates ModelManager, loads all 4 models for the active dataset

5. **Fleet Status Overview**:
   - 5 HUD metric cards: healthy/warning/critical count, average RUL, minimum RUL
   - Bar chart: RUL per engine with WARNING (80) and CRITICAL (30) threshold lines
   - Pie chart: Fleet health distribution with donut hole showing total count
   - Styled data table with color-coded status column

6. **Flight Simulation Controls**:
   - Engine selector dropdown
   - Flight mode selector (Normal/High-Stress/Emergency/Ground Idle)
   - RUN 1 CYCLE button: Advances selected engine by 1 flight cycle
   - RUN BATCH button: Advances by N cycles with progress bar
   - MAINTENANCE button: Applies maintenance recovery
   - Engine status HUD: RUL gauge (0-130), cycle count, status, degradation rate

7. **Deep Learning Predictions Section** (visible only when models are loaded):
   - RUN ENSEMBLE PREDICTION button
   - Auto-advances engine to 20 cycles if too few data points
   - Creates sensor DataFrame, runs ensemble prediction
   - Displays: ensemble RUL, agreement score, simulated RUL, prediction error
   - Individual model predictions table
   - Bar chart comparing all 4 model predictions with ensemble and simulated RUL lines

8. **Footer**: System identification string

---

### 5.6 Dashboard Pages

Each page is a Streamlit module in `dashboard/pages/`. They all:
- Import from `core.dashboard_api` to access fleet data
- Import from `config.settings` for configuration
- Use the same dark theme constants (BG, CYAN, GREEN, etc.)
- Define a `_dark_layout()` helper for consistent Plotly theming

#### `pages/executive_summary.py`
**Purpose:** High-level KPIs and cost analysis for executives.
- Fleet health distribution (healthy/warning/critical percentages)
- Estimated maintenance costs based on engine health status
- Cost risk assessment
- Strategic recommendations
- Data-driven: all KPIs computed from actual fleet state, nothing hardcoded

#### `pages/fleet_overview.py`
**Purpose:** Real-time fleet health monitoring dashboard.
- Fleet-wide RUL distribution charts
- Per-engine status table with color coding
- Sensor group summaries (temperature, pressure, speed, performance, bleed)
- Health trend visualization

#### `pages/engine_details.py`
**Purpose:** Deep-dive into a single engine.
- Individual sensor readings with current values
- RUL prediction with ensemble model breakdown
- Maintenance history
- Degradation trend analysis
- Provides `render_engine_details()` function

#### `pages/flight_operations.py`
**Purpose:** Dispatch board and operational readiness.
- Engine dispatch status (CLEARED / RESTRICTED / GROUNDED)
- Fleet readiness percentage
- Operational risk assessment per engine
- Flight mode impact analysis

#### `pages/maintenance_scheduling.py`
**Purpose:** Integrates Algorithm 3 (maintenance optimization) with real fleet data.
- Imports `MaintenanceScheduler` from `algorithm_3_maintenance.py`
- Generates optimal maintenance schedule based on fleet health
- Resource allocation (bays, teams, equipment)
- Schedule timeline visualization (Gantt-style)
- Cost projections

#### `pages/alerts_notifications.py`
**Purpose:** Alert management center.
- Severity-based alert categorization (CRITICAL, HIGH, WARNING, MEDIUM, INFO)
- Alert threshold configuration from `settings.py`
- Real-time alert generation based on fleet health changes
- Alert history and acknowledgment tracking

#### `pages/system_performance.py`
**Purpose:** Model performance analytics and cross-dataset comparison.
- Per-model RMSE, MAE, R-squared across all datasets
- Model ranking visualization
- Best model identification per dataset
- Color-coded by model type (LSTM Autoencoder=cyan, GRU-LSTM=green,
  Multi-Branch=orange, ResNet-LSTM=red)

---

### 5.7 Algorithms Module

The `dashboard/algorithms/` directory contains 7 algorithm implementations:

| File | Algorithm | Description |
|------|-----------|-------------|
| `algorithm_1_rul_prediction.py` | Multi-Model RUL Prediction | Ensemble prediction with confidence weighting and adaptive model selection |
| `algorithm_2_fleet_health.py` | Fleet Health Assessment | Fleet-wide health scoring and risk assessment |
| `algorithm_3_maintenance.py` | Maintenance Scheduling | AI-driven maintenance optimization with resource allocation (detailed below) |
| `algorithm_4_monitoring.py` | Real-Time Monitoring | Continuous monitoring with anomaly detection |
| `algorithm_5_flight_ops.py` | Flight Operations | Flight dispatch optimization |
| `algorithm_6_orchestration.py` | System Orchestration | Coordinates all algorithms |
| `algorithm_7_performance.py` | Performance Analytics | Model and system performance tracking |

**Algorithm 3 Deep Dive** (`algorithm_3_maintenance.py`):

This is the most complex algorithm. Key classes:

`MaintenanceType` enum: PREVENTIVE, CORRECTIVE, PREDICTIVE, EMERGENCY

`MaintenanceItem` dataclass: Holds engine_id, priority_score, rul_remaining,
maintenance_type, estimated_duration, required_resources, cost_estimate, etc.

`ScheduleEntry` dataclass: Assigned schedule with start/end times, bay, team.

`MaintenanceScheduler` class:
- Initializes resources: 4 maintenance bays (A-D, heavy to inspection capacity),
  specialized equipment, spare parts inventory, 4 technician teams
- `calculate_comprehensive_priority()`: Multi-criteria scoring with weights:
  RUL(0.35) + health_status(0.25) + trend(0.20) + criticality(0.15) + operational(0.05)
- `optimize_maintenance_schedule()`: Main optimization function
  1. Builds maintenance queue from fleet status
  2. Sorts by priority score (highest first)
  3. Solves scheduling problem with timing optimization
  4. Allocates resources with conflict resolution
  5. Validates schedule integrity
- `adapt_maintenance_schedule()`: Dynamic adaptation for trigger events
  (critical RUL changes, resource unavailability, operational demand changes)

---

### 5.8 Supporting Dashboard Modules

**`dashboard/core/data_manager.py`** (`DataManager` class):
Handles loading raw C-MAPSS datasets, caching with 5-minute TTL, and integration with
the project data directory.

**`dashboard/core/utils.py`**: Shared utility functions for the dashboard.

**`dashboard/data/fleet_state.py`** (`FleetStateManager` class):
Manages fleet state, history tracking, and fleet-wide analytics. Provides
`initialize_fleet()`, event logging, and alert management.

**`dashboard/data/scenario_loader.py`**: Loads pre-built simulation scenarios.

**`dashboard/components/`**:
- `alerts.py`: Alert UI rendering components
- `reports.py`: Report generation and export
- `visualization.py`: Shared Plotly visualization helpers

---

## 6. Data Files (data/)

The `data/` directory contains the raw NASA C-MAPSS dataset:

| File | Description |
|------|-------------|
| `train_FD001.txt` - `train_FD004.txt` | Training data (run-to-failure) |
| `test_FD001.txt` - `test_FD004.txt` | Test data (truncated before failure) |
| `RUL_FD001.txt` - `RUL_FD004.txt` | Ground truth RUL for last cycle of each test engine |
| `readme.txt` | Dataset documentation |

File format: Space-delimited text, no header row. Columns:
```
engine_id  cycle  op1  op2  op3  sensor1 ... sensor21  [empty cols from trailing spaces]
```

Training data: Each engine runs from healthy to failure. The last cycle is the failure
point. RUL is computed as `max_cycle - current_cycle` for each engine.

Test data: Each engine's trajectory is truncated at some point before failure. The
`RUL_FD00x.txt` file provides the true remaining cycles at the truncation point.

---

## 7. Trained Model Outputs (outputs/)

The `outputs/` directory has a hierarchical structure:

```
outputs/
  FD001/
    gru_lstm/
      models/
        gru_lstm_best_model.h5         # Best checkpoint (lowest val_loss)
        gru_lstm_rul_model.h5          # Final model after training
        gru_lstm_model_artifacts/
          training_history.json         # Loss/metric curves per epoch
          training_summary.json         # Final performance summary
          epoch_metrics.json            # Detailed per-epoch metrics
          training_plots.png            # Loss/MAE/LR/MAPE curves
      artifacts/
        feature_scaler.pkl              # Fitted StandardScaler
        feature_columns.pkl             # Ordered list of feature names
        sensor_stats.pkl                # Per-sensor statistics
      logs/
        gru_lstm_rul_model_gru_lstm/
          train/events.out.tfevents.*   # TensorBoard training events
          validation/events.out.tfevents.*
      plots/
        rul_prediction_-_gru_lstm_comprehensive.png
      reports/
        final_report_gru_lstm.txt
        fleet_analysis_report.txt
    lstm_autoencoder/
      ... (same structure)
    multi_branch/
      ... (same structure)
    resnet_lstm/
      ... (same structure)
  FD002/
    ... (same 4 model directories)
  FD003/
    ...
  FD004/
    ...
```

The dashboard loads files using this exact path convention:
```python
model_path = outputs/{dataset}/{model}/models/{model}_best_model.h5
scaler_path = outputs/{dataset}/{model}/artifacts/feature_scaler.pkl
features_path = outputs/{dataset}/{model}/artifacts/feature_columns.pkl
```

---

## 8. End-to-End Data Flow

### 8.1 Training Data Flow

```
train_FD001.txt
    |
    v
CMAPSSDataLoader.load_dataset("FD001")
    |  Returns: train_df (26 cols), test_df, rul_df
    v
RULLabeler.add_rul_labels(train_df, max_rul=130)
    |  Adds 'RUL' column: min(max_cycle - cycle, 130)
    |  Adds 'degradation_stage' column
    v
IntelligentFeatureSelector.select_features(train_df)
    |  Removes constant sensors via VarianceThreshold
    |  Returns ~24 feature column names
    v
SequenceCreator.create_sequences(train_df, features, seq_len=50, overlap=0.5)
    |  Fits StandardScaler on selected features
    |  Creates sliding windows: step_size = 25
    |  X shape: (N, 50, 24), y shape: (N,)
    v
Pipeline._split_train_validation(val_split=0.2)
    |  Splits by engine_id (not random row split)
    |  X_train_split, X_val, y_train_split, y_val
    v
ModelBuilder.build_model("gru_lstm", input_shape=(50, 24))
    |  Creates Keras Model
    v
EnhancedModelCompiler.compile_model(model, architecture_type="gru_lstm")
    |  Adam optimizer, lr=1e-3, clipnorm=1.0, loss='mse'
    v
EnhancedModelTrainer.train_model(model, X_train, y_train, X_val, y_val)
    |  batch_size=64, epochs=120, patience=25
    |  Callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau,
    |             RULProgressCallback, TensorBoard
    v
model.fit() runs training
    |
    v
Saved outputs:
    outputs/FD001/gru_lstm/models/gru_lstm_best_model.h5
    outputs/FD001/gru_lstm/artifacts/feature_scaler.pkl
    outputs/FD001/gru_lstm/artifacts/feature_columns.pkl
```

### 8.2 Dashboard Runtime Data Flow

```
User clicks "INITIALIZE FLEET" in sidebar
    |
    v
FlightSimulator("FD001", data_path="../data")
    |  Loads test_FD001.txt and RUL_FD001.txt
    v
simulator.initialize_engine(engine_id=1, initial_rul=random(80,130))
    |  Gets real trajectory for engine 1 from test data
    |  Computes per-cycle RUL from ground truth
    |  Creates EngineState with trajectory_data, sensor_readings
    v
st.session_state.fleet["FD001"][1] = engine_state
    |  (Repeat for each engine in the fleet)
    v
User clicks "LOAD DL MODELS"
    |
    v
ModelManager(outputs_path="../outputs")
manager.load_models("FD001")
    |  For each of 4 model types:
    |    tf.keras.models.load_model("outputs/FD001/{model}/models/{model}_best_model.h5")
    |    joblib.load("outputs/FD001/{model}/artifacts/feature_scaler.pkl")
    |    joblib.load("outputs/FD001/{model}/artifacts/feature_columns.pkl")
    v
st.session_state.model_manager = manager
st.session_state.models_loaded["FD001"] = True
```

### 8.3 Prediction Data Flow (Inference)

```
User clicks "RUN ENSEMBLE PREDICTION"
    |
    v
selected_engine = fleet["FD001"][engine_id]  (EngineState object)
    |
    v
simulator.create_sensor_dataframe(selected_engine, sequence_length=50)
    |  Gets trajectory rows [current_index-49 : current_index+1]
    |  Selects ONLY the 24 features in SCRAMBLED_ORDER
    |  Returns DataFrame: shape (up_to_50, 24), no metadata columns
    v
manager.predict_ensemble(sensor_df, "FD001", sequence_length=50)
    |
    |  For each loaded model (e.g., gru_lstm):
    |    v
    |  manager.preprocess_data(sensor_df, "FD001", "gru_lstm", 50)
    |    |  Reorders columns to match feature_columns.pkl order
    |    |  scaler.transform(data)  -- applies saved StandardScaler
    |    |  Zero-pads if < 50 rows, trims if > 50
    |    |  Reshapes to (1, 50, 24)
    |    v
    |  model.predict(X, verbose=0)  -- TensorFlow inference
    |    |  Returns raw float (e.g., 47.3)
    |    v
    |  np.clip(raw_rul, 0, 130)  -- clip to valid range
    |    |
    |    v
    |  ModelPrediction(predicted_rul=47.3, confidence=0.87, ...)
    |
    v  (all 4 models produce predictions)
    |
    v
Weighted ensemble:
    ensemble_rul = (47.3*0.35 + 52.1*0.25 + 44.8*0.20 + 49.0*0.20) / 1.0
    agreement = 1 / (1 + std_dev / mean)
    |
    v
EnsemblePrediction displayed on dashboard:
    - Ensemble RUL, Confidence, Agreement
    - Individual model predictions table
    - Bar chart with ensemble line and simulated RUL line
```

---

## 9. Model Architecture Deep Dive

### Input Shape

All 4 models expect input of shape `(batch_size, 50, 24)`:
- 50 = sequence_length (number of consecutive cycles)
- 24 = number of features (3 operational settings + 21 sensors)

### Output

All models output a single scalar: `Dense(1, activation='linear')`. This is the
predicted RUL in cycles. The linear activation allows any positive value; clipping
to [0, 130] is applied post-inference.

### Parameter Counts (approximate for input shape (50, 24))

| Model | Parameters | Layers | Characteristics |
|-------|-----------|--------|-----------------|
| GRU-LSTM | ~800K | ~20 | Balanced accuracy/speed |
| ResNet-LSTM | ~500K | ~30 | Deep with skip connections |
| Multi-Branch | ~400K | ~25 | Three parallel branches |
| LSTM Autoencoder | ~300K | ~15 | Compact bottleneck |

### Regularization Techniques Used

- **Dropout**: 0.2-0.4 between layers (prevents overfitting)
- **BatchNormalization**: After most layers (stabilizes training, acts as regularizer)
- **Recurrent Dropout**: 0.2 in LSTM/GRU layers (prevents co-adaptation of recurrent weights)
- **Gradient Clipping**: clipnorm=0.5-1.0 (prevents exploding gradients)
- **Early Stopping**: patience=25 epochs monitoring val_loss
- **ReduceLROnPlateau**: Halves learning rate after 12 epochs without improvement

---

## 10. How the Ensemble Works

The ensemble is a **weighted average** of the 4 models' predictions.

**Weight Assignment Strategy:**

Weights are inversely proportional to training RMSE. Models that performed better during
training receive higher weight. The weights are dataset-specific because different models
excel on different dataset characteristics.

Example for FD001:
```
LSTM Autoencoder: RMSE=13.731 -> weight=0.35 (rank 1)
GRU-LSTM:         RMSE=16.994 -> weight=0.25 (rank 2)
Multi-Branch:     RMSE=19.477 -> weight=0.20 (rank 3)
ResNet-LSTM:      RMSE=21.398 -> weight=0.20 (rank 4)
```

**Ensemble Calculation:**
```python
ensemble_rul = (pred_1 * 0.35 + pred_2 * 0.25 + pred_3 * 0.20 + pred_4 * 0.20) / 1.0
```

**Model Agreement:**
```python
std_dev = np.std([pred_1, pred_2, pred_3, pred_4])
mean_rul = np.mean([pred_1, pred_2, pred_3, pred_4])
agreement = 1.0 / (1.0 + std_dev / max(mean_rul, 1.0))
```
Agreement close to 1.0 means all models agree. Low agreement signals uncertainty.

**Confidence Estimation:**

Per-model confidence is based on training performance:
```python
base_confidence = 1.0 - (training_rmse / 130.0)
# Penalize if heavy zero-padding was needed
padding_penalty = padding_rows / 50
quality_multiplier = 1.0 - (0.3 * padding_penalty)
final_confidence = base_confidence * quality_multiplier
```

Ensemble confidence is the weighted average of individual confidences.

---

## 11. Feature Engineering and Scaling

### Feature Selection Pipeline

1. Start with 26 raw columns: engine_id, cycle, 3 op_settings, 21 sensors
2. Remove engine_id and cycle (metadata, not features)
3. Apply `VarianceThreshold(0.01)` to remove near-constant sensors
4. Merge with domain-knowledge priority sensors (sensors 1-21)
5. Final feature set: 3 op_settings + selected sensors (~24 total)

### StandardScaler

The scaler performs: `X_scaled = (X - mean) / std` per feature.

- **Fitted during training** on the training set only
- **Applied during inference** using the saved scaler object
- **Saved as**: `feature_scaler.pkl` (sklearn StandardScaler with `mean_` and `scale_` attributes)

### Feature Order

The order of features matters because neural networks are not permutation-invariant.
The exact feature order is saved in `feature_columns.pkl` and enforced during inference.

The typical order (which may appear "scrambled" compared to sensor_1...sensor_21) is:
```
op_setting1, op_setting2, op_setting3,
sensor_13, sensor_3, sensor_18, sensor_15, sensor_17,
sensor_8, sensor_14, sensor_2, sensor_10, sensor_4,
sensor_21, sensor_11, sensor_5, sensor_12, sensor_6,
sensor_9, sensor_16, sensor_7, sensor_1, sensor_20, sensor_19
```

This order is a consequence of how Python set union and list operations resolved during
feature selection. It is consistent across training and inference because the order is
persisted via pickle.

### Sequence Padding

During inference, if an engine has fewer than 50 cycles of data:
- Zero-padding is prepended: `np.vstack([np.zeros((pad_len, 24)), X_scaled])`
- This means early time steps are zeros, which the model has seen during training
  (test data preprocessing in `preprocessor.py` uses the same strategy)

---

## 12. Session State Architecture (Dashboard)

Streamlit re-runs the entire script on every user interaction. To persist state across
runs, the dashboard uses `st.session_state`:

```python
st.session_state = {
    "initialized": True,

    "fleet": {
        "FD001": {
            1: EngineState(...),   # Engine 1
            2: EngineState(...),   # Engine 2
            ...
        },
        "FD002": { ... },
    },

    "simulators": {
        "FD001": RealDataFlightSimulator("FD001"),
        "FD002": RealDataFlightSimulator("FD002"),
    },

    "model_manager": ModelManager(outputs_path="../outputs"),

    "models_loaded": {
        "FD001": True,
        "FD002": True,
    },

    "active_dataset": "FD001",
    "selected_engine": 3,
    "simulation_running": False,
    "history": [
        {"timestamp": ..., "engine_id": 1, "cycle": 5, "rul": 125.0, "status": "Healthy"},
        ...
    ],
}
```

**Data access pattern:** All pages import `dashboard_api` functions (never directly
access `st.session_state`) to maintain clean separation of concerns.

---

## 13. How to Run the System

### Training

From the project root directory:
```bash
python main_pipeline.py
```
This trains all 4 models on all 4 datasets (16 training runs total). Each run takes
several minutes depending on hardware. Outputs are saved to `outputs/`.

For a quick test:
```python
# In main_pipeline.py, uncomment:
run_quick_test()    # Trains gru_lstm on FD001 with 20 epochs
```

### Dashboard

From the project root directory:
```bash
cd dashboard
streamlit run main.py
```

**Required setup before running dashboard:**
1. Training must have been completed (or output files must be present)
2. The `data/` directory must contain C-MAPSS text files
3. The `outputs/` directory must contain trained model files

**Dashboard startup sequence:**
1. Select dataset in sidebar (e.g., FD001)
2. Click "INITIALIZE FLEET" -- creates simulated fleet from real test data
3. Click "LOAD DL MODELS" -- loads all 4 trained models for the selected dataset
4. Use simulation controls to advance engine cycles
5. Click "RUN ENSEMBLE PREDICTION" to see model predictions

---

## 14. Dependencies

### Training Pipeline (root level)
- Python >= 3.8
- tensorflow >= 2.13.0
- numpy >= 1.24.0
- pandas >= 2.0.0
- scikit-learn >= 1.3.0
- matplotlib (for training plots)
- seaborn (for visualization)
- joblib (for pickle serialization)

### Dashboard (dashboard/requirements.txt)
- streamlit >= 1.28.0
- tensorflow >= 2.13.0
- numpy >= 1.24.0
- pandas >= 2.0.0
- scikit-learn >= 1.3.0
- plotly >= 5.17.0
- joblib >= 1.3.0

---

## Summary of Key Design Decisions

1. **RUL Capping at 130**: Engines in early life have constant health. Capping prevents
   the model from wasting capacity predicting uninformative high RUL values.

2. **Engine-based train/val split**: Splitting by engine_id (not randomly by row)
   prevents data leakage from the same engine appearing in both sets.

3. **Overlapping sequences (50% overlap)**: Increases training data volume while
   maintaining temporal coherence.

4. **4-model ensemble**: Different architectures capture different aspects of
   degradation, and their combination is more robust than any single model.

5. **Real test data in simulator**: Using actual C-MAPSS test trajectories (not
   synthetic data) ensures sensor patterns match what models were trained on, making
   predictions meaningful.

6. **Feature order preservation**: The exact column ordering from training is saved and
   enforced during inference to prevent silent data corruption.

7. **No artificial prediction offsets**: Model predictions are used as-is (only clipped
   to [0, 130]). This ensures the dashboard shows genuine model performance.

8. **Architecture-specific hyperparameters**: Each model gets tuned learning rate,
   batch size, gradient clipping, and patience values based on its characteristics.

---

*This document was generated to support a technical walkthrough of the complete codebase.
Every file path, class name, function signature, and data flow described here reflects
the actual source code as of the current commit.*
