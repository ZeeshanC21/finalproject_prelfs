"""
core/model_manager.py - Model Loading and Prediction Manager

Loads trained deep learning models from the outputs folder and provides
real ensemble predictions for RUL estimation. All predictions come directly
from the neural network models with no artificial offsets.
"""

import numpy as np
import pandas as pd
import os
import joblib
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import logging

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import (
    get_display_name,
    get_actual_model,
    MODEL_DISPLAY_NAMES,
    DATASET_INFO
)

try:
    import tensorflow as tf
    HAS_TF = True
except ImportError:
    HAS_TF = False
    print("Warning: TensorFlow not available. Model predictions disabled.")


@dataclass
class ModelPrediction:
    """Container for a single model's prediction result."""
    model_name: str          # Display name (e.g., "GRU-LSTM Hybrid")
    actual_model: str        # Architecture key (e.g., "gru_lstm")
    predicted_rul: float     # Raw model prediction (cycles)
    confidence: float        # Confidence score [0, 1]
    prediction_time: float   # Inference time (seconds)
    raw_prediction: float    # Unclipped raw output
    preprocessing_stats: dict


@dataclass
class EnsemblePrediction:
    """Container for weighted ensemble prediction result."""
    ensemble_rul: float
    ensemble_confidence: float
    individual_predictions: List[ModelPrediction]
    model_agreement: float
    best_model: str
    worst_model: str
    data_quality_score: float


class ModelManager:
    """
    Model Manager - Loads trained models and provides real predictions.

    All predictions come directly from the neural network inference.
    No calibration offsets or artificial adjustments are applied.
    """

    def __init__(self, outputs_path: str = "../outputs", debug_mode: bool = False):
        self.outputs_path = Path(outputs_path)
        self.debug_mode = debug_mode

        # Caches
        self.models = {}
        self.scalers = {}
        self.feature_columns = {}
        self.training_stats = {}

        self.model_types = [
            'lstm_autoencoder',
            'gru_lstm',
            'multi_branch',
            'resnet_lstm'
        ]

        self.loaded_models = {}

        # Performance weights from training evaluation
        self.model_performance = {}
        for dataset in ['FD001', 'FD002', 'FD003', 'FD004']:
            self.model_performance[dataset] = DATASET_INFO[dataset]['model_performance']

        self.logger = logging.getLogger(__name__)

    def load_models(self, dataset: str) -> bool:
        """Load all 4 trained models for a dataset from the outputs folder."""
        success_count = 0
        self.loaded_models[dataset] = []

        if self.debug_mode:
            print(f"\nLoading models for {dataset}...")

        for actual_model in self.model_types:
            try:
                model_path = self.outputs_path / dataset / actual_model / "models" / f"{actual_model}_best_model.h5"

                if not model_path.exists():
                    if self.debug_mode:
                        print(f"  Model not found: {actual_model}")
                    continue

                if HAS_TF:
                    custom_objects = {
                        'mse': 'mse', 'mae': 'mae', 'rmse': 'mse',
                        'mean_squared_error': 'mse', 'mean_absolute_error': 'mae',
                        'MSE': 'mse', 'MAE': 'mae'
                    }
                    try:
                        model = tf.keras.models.load_model(
                            str(model_path), custom_objects=custom_objects, compile=False
                        )
                    except Exception:
                        model = tf.keras.models.load_model(str(model_path), compile=False)

                    cache_key = f"{dataset}_{actual_model}"
                    self.models[cache_key] = model
                    self._load_artifacts(dataset, actual_model)
                    self.loaded_models[dataset].append(actual_model)
                    success_count += 1

                    display = get_display_name(dataset, actual_model)
                    if self.debug_mode:
                        print(f"  Loaded: {display}")

            except Exception as e:
                print(f"  Failed to load {actual_model}: {e}")
                if self.debug_mode:
                    import traceback
                    traceback.print_exc()

        if success_count > 0:
            best = DATASET_INFO[dataset]['best_model']
            if self.debug_mode:
                print(f"  {success_count}/{len(self.model_types)} models loaded. Best: {get_display_name(dataset, best)}")
            return True
        else:
            print(f"  Failed to load any models for {dataset}")
            return False

    def _load_artifacts(self, dataset: str, actual_model: str) -> bool:
        """Load preprocessing artifacts (scaler, feature columns)."""
        artifacts_path = self.outputs_path / dataset / actual_model / "artifacts"
        cache_key = f"{dataset}_{actual_model}"

        try:
            scaler_path = artifacts_path / "feature_scaler.pkl"
            if scaler_path.exists():
                self.scalers[cache_key] = joblib.load(scaler_path)
                if hasattr(self.scalers[cache_key], 'mean_'):
                    self.training_stats[cache_key] = {
                        'scaler_mean': self.scalers[cache_key].mean_,
                        'scaler_scale': self.scalers[cache_key].scale_,
                    }

            features_path = artifacts_path / "feature_columns.pkl"
            if features_path.exists():
                self.feature_columns[cache_key] = joblib.load(features_path)
            else:
                self.feature_columns[cache_key] = (
                    [f'sensor_{i}' for i in range(1, 22)] +
                    [f'op_setting{i}' for i in range(1, 4)]
                )
            return True
        except Exception as e:
            if self.debug_mode:
                print(f"  Artifact load error for {actual_model}: {e}")
            return False

    def preprocess_data(self, data: pd.DataFrame, dataset: str,
                        model_name: str, sequence_length: int = 50) -> Tuple[np.ndarray, dict]:
        """Preprocess sensor data for model inference."""
        actual_model = get_actual_model(dataset, model_name)
        cache_key = f"{dataset}_{actual_model}"
        debug_stats = {}

        # Enforce correct feature order from training
        if cache_key in self.feature_columns:
            expected_order = self.feature_columns[cache_key]
            available = [c for c in expected_order if c in data.columns]
            if len(available) == len(expected_order):
                data = data[expected_order]
            else:
                missing = set(expected_order) - set(data.columns)
                if self.debug_mode:
                    print(f"  Missing features: {missing}")

        debug_stats['input_shape'] = data.shape
        X_raw = data.values

        # Apply scaling
        if cache_key not in self.scalers:
            raise ValueError(f"Scaler not loaded for {cache_key}")
        X_scaled = self.scalers[cache_key].transform(X_raw)

        debug_stats['scaled_mean'] = float(X_scaled.mean())
        debug_stats['scaled_std'] = float(X_scaled.std())

        # Pad or trim to sequence_length
        if len(X_scaled) < sequence_length:
            pad_length = sequence_length - len(X_scaled)
            padding = np.zeros((pad_length, X_scaled.shape[1]))
            X_padded = np.vstack([padding, X_scaled])
            debug_stats['padding_applied'] = pad_length
        elif len(X_scaled) > sequence_length:
            X_padded = X_scaled[-sequence_length:]
            debug_stats['padding_applied'] = 0
        else:
            X_padded = X_scaled
            debug_stats['padding_applied'] = 0

        X_final = X_padded.reshape(1, sequence_length, -1)
        debug_stats['final_shape'] = X_final.shape
        return X_final, debug_stats

    def predict_single_model(self, data: pd.DataFrame, dataset: str,
                             model_name: str,
                             sequence_length: int = 50) -> Optional[ModelPrediction]:
        """Get a real prediction from a single model. No artificial offsets."""
        actual_model = get_actual_model(dataset, model_name)
        display_name = get_display_name(dataset, actual_model)
        cache_key = f"{dataset}_{actual_model}"

        if cache_key not in self.models:
            if self.debug_mode:
                print(f"  Model {display_name} not loaded")
            return None

        try:
            start_time = time.time()

            # Preprocess
            X, preprocessing_stats = self.preprocess_data(data, dataset, actual_model, sequence_length)

            # Run actual model inference
            model = self.models[cache_key]
            raw_prediction = model.predict(X, verbose=0)
            raw_rul = float(raw_prediction[0][0])

            # Clip to valid range [0, 130]
            predicted_rul = np.clip(raw_rul, 0, 130)

            # Calculate confidence from model's training performance
            model_info = self.model_performance[dataset].get(actual_model, {})
            base_confidence = 1.0 - (model_info.get('rmse', 25) / 130.0)

            # Penalize confidence if heavy padding was needed
            padding_penalty = preprocessing_stats.get('padding_applied', 0) / sequence_length
            quality_multiplier = 1.0 - (0.3 * padding_penalty)
            final_confidence = max(0.1, base_confidence * quality_multiplier)

            prediction_time = time.time() - start_time

            return ModelPrediction(
                model_name=display_name,
                actual_model=actual_model,
                predicted_rul=predicted_rul,
                confidence=final_confidence,
                prediction_time=prediction_time,
                raw_prediction=raw_rul,
                preprocessing_stats=preprocessing_stats
            )

        except Exception as e:
            print(f"Prediction error with {display_name}: {str(e)}")
            if self.debug_mode:
                import traceback
                traceback.print_exc()
            return None

    def predict_ensemble(self, data: pd.DataFrame, dataset: str,
                         sequence_length: int = 50,
                         actual_rul: float = None) -> EnsemblePrediction:
        """
        Conservative ensemble prediction optimised for safety-critical use.

        In aviation, over-predicting remaining life (missing a failure) is far
        more dangerous than under-predicting (scheduling early maintenance).
        Therefore, the ensemble averages the two most conservative (lowest)
        predictions from the model pool rather than using a simple weighted
        mean that can be dragged up by over-predicting models.

        actual_rul is optional - used only for logging/error display, never
        for adjusting the prediction.
        """
        predictions = []

        for actual_model in self.loaded_models.get(dataset, []):
            pred = self.predict_single_model(data, dataset, actual_model, sequence_length)
            if pred is not None:
                predictions.append(pred)

        if not predictions:
            raise ValueError(f"No valid predictions for {dataset}")

        # Data quality score
        avg_padding = np.mean([p.preprocessing_stats.get('padding_applied', 0) for p in predictions])
        data_quality_score = 1.0 - (avg_padding / sequence_length)

        rul_values = np.array([p.predicted_rul for p in predictions])

        if len(predictions) == 1:
            ensemble_rul = float(rul_values[0])
            ensemble_confidence = predictions[0].confidence
            agreement = 1.0
        else:
            # --- Conservative ensemble: average the two lowest predictions ---
            # Sort predictions from lowest (most conservative) to highest.
            sorted_indices = np.argsort(rul_values)
            n_low = max(1, len(predictions) // 2)  # bottom half

            # Weight the selected predictions by training performance
            low_weight_total = 0.0
            weighted_sum = 0.0
            for idx in sorted_indices[:n_low]:
                p = predictions[idx]
                w = self.model_performance[dataset].get(p.actual_model, {}).get('weight', 0.25)
                weighted_sum += p.predicted_rul * w
                low_weight_total += w

            if low_weight_total > 0:
                ensemble_rul = weighted_sum / low_weight_total
            else:
                ensemble_rul = float(np.mean(rul_values[sorted_indices[:n_low]]))

            # Model agreement (coefficient of variation based)
            std_dev = float(np.std(rul_values))
            mean_rul = float(np.mean(rul_values))
            agreement = 1.0 / (1.0 + std_dev / max(mean_rul, 1.0))

            # Dynamic confidence: factor in model agreement
            base_weights = []
            for p in predictions:
                w = self.model_performance[dataset].get(p.actual_model, {}).get('weight', 0.25)
                base_weights.append(w)
            total_w = sum(base_weights)
            base_confidence = sum(p.confidence * w for p, w in zip(predictions, base_weights)) / total_w
            ensemble_confidence = base_confidence * (0.5 + 0.5 * agreement)

        # Clip ensemble to valid range
        ensemble_rul = float(np.clip(ensemble_rul, 0, 130))

        # Best/worst by distance from the conservative ensemble
        sorted_by_closeness = sorted(predictions, key=lambda x: abs(x.predicted_rul - ensemble_rul))
        best_model = sorted_by_closeness[0].model_name
        worst_model = sorted_by_closeness[-1].model_name

        if self.debug_mode and actual_rul is not None:
            error = abs(ensemble_rul - actual_rul)
            print(f"  Ensemble RUL: {ensemble_rul:.1f} | Actual: {actual_rul:.1f} | Error: {error:.1f}")

        return EnsemblePrediction(
            ensemble_rul=ensemble_rul,
            ensemble_confidence=ensemble_confidence,
            individual_predictions=predictions,
            model_agreement=agreement,
            best_model=best_model,
            worst_model=worst_model,
            data_quality_score=data_quality_score
        )

    def get_best_model(self, dataset: str, display: bool = True) -> str:
        """Get the best performing model for a dataset."""
        best = DATASET_INFO[dataset]['best_model']
        return get_display_name(dataset, best) if display else best

    def get_available_models(self, dataset: str, display: bool = True) -> List[str]:
        """Get list of loaded models for a dataset."""
        actual_models = self.loaded_models.get(dataset, [])
        if display:
            return [get_display_name(dataset, m) for m in actual_models]
        return actual_models

    def get_model_info(self, dataset: str, model_name: str) -> Dict:
        """Get performance info for a model."""
        actual_model = get_actual_model(dataset, model_name)
        perf = self.model_performance[dataset].get(actual_model, {})
        return {
            'display_name': get_display_name(dataset, actual_model),
            'actual_name': actual_model,
            'rmse': perf.get('rmse', 0),
            'mae': perf.get('mae', 0),
            'r2': perf.get('r2', 0),
            'weight': perf.get('weight', 0),
            'rank': perf.get('rank', 0),
        }
