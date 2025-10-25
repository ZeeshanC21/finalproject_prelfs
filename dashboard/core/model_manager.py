"""
core/model_manager.py - Compatible Model Manager
Works with both old and new dashboard code
"""

import numpy as np
import pandas as pd
import os
import joblib
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import logging

# Try to import TensorFlow
try:
    import tensorflow as tf
    HAS_TF = True
except ImportError:
    HAS_TF = False
    print("Warning: TensorFlow not available")

@dataclass
class ModelPrediction:
    """Container for model prediction results"""
    model_name: str
    predicted_rul: float
    confidence: float
    prediction_time: float

@dataclass
class EnsemblePrediction:
    """Container for ensemble prediction results"""
    ensemble_rul: float
    ensemble_confidence: float
    individual_predictions: List[ModelPrediction]
    model_agreement: float
    best_model: str
    worst_model: str

class ModelManager:
    """
    Compatible Model Manager - works with both old and new code
    Manages loading and predictions from trained deep learning models
    """
    
    def __init__(self, outputs_path: str = "../outputs"):
        """Initialize model manager"""
        self.outputs_path = Path(outputs_path)
        
        # Model cache
        self.models = {}
        self.scalers = {}
        self.feature_columns = {}
        
        # Model types
        self.model_types = [
            'lstm_autoencoder',
            'gru_lstm',
            'multi_branch',
            'resnet_lstm'
        ]
        
        # Performance weights (from your comparison reports)
        self.model_performance = {
            'FD001': {
                'lstm_autoencoder': {'rmse': 13.731, 'weight': 0.35},
                'gru_lstm': {'rmse': 16.994, 'weight': 0.25},
                'multi_branch': {'rmse': 19.477, 'weight': 0.20},
                'resnet_lstm': {'rmse': 21.398, 'weight': 0.20}
            },
            'FD002': {
                'resnet_lstm': {'rmse': 23.722, 'weight': 0.35},
                'multi_branch': {'rmse': 24.093, 'weight': 0.25},
                'lstm_autoencoder': {'rmse': 24.312, 'weight': 0.20},
                'gru_lstm': {'rmse': 25.482, 'weight': 0.20}
            },
            'FD003': {
                'gru_lstm': {'rmse': 15.030, 'weight': 0.35},
                'lstm_autoencoder': {'rmse': 15.433, 'weight': 0.25},
                'multi_branch': {'rmse': 17.414, 'weight': 0.20},
                'resnet_lstm': {'rmse': 18.719, 'weight': 0.20}
            },
            'FD004': {
                'gru_lstm': {'rmse': 22.261, 'weight': 0.35},
                'resnet_lstm': {'rmse': 23.483, 'weight': 0.25},
                'lstm_autoencoder': {'rmse': 23.548, 'weight': 0.20},
                'multi_branch': {'rmse': 25.251, 'weight': 0.20}
            }
        }
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
    
    def load_model(self, dataset: str, model_type: str = None) -> Optional[Any]:
        """
        Load a single model (backward compatible method)
        If model_type is None, loads the best model for the dataset
        """
        if model_type is None:
            # Auto-select best model
            model_type = self.get_best_model(dataset)
        
        cache_key = f"{dataset}_{model_type}"
        
        # Return cached if available
        if cache_key in self.models:
            return self.models[cache_key]
        
        try:
            model_path = self.outputs_path / dataset / model_type / "models" / f"{model_type}_best_model.h5"
            
            if not model_path.exists():
                self.logger.warning(f"Model not found: {model_path}")
                return None
            
            if HAS_TF:
                # Define custom objects - use STRING names
                custom_objects = {
                    'mse': 'mse',
                    'mae': 'mae', 
                    'rmse': 'mse',
                    'mean_squared_error': 'mse',
                    'mean_absolute_error': 'mae'
                }
                
                try:
                    model = tf.keras.models.load_model(
                        str(model_path), 
                        custom_objects=custom_objects, 
                        compile=False
                    )
                except:
                    # Fallback: try without custom objects
                    model = tf.keras.models.load_model(str(model_path), compile=False)
                
                self.models[cache_key] = model
                
                # Load artifacts
                self._load_artifacts(dataset, model_type)
                
                self.logger.info(f"✓ Loaded {model_type} for {dataset}")
                return model
            else:
                self.logger.error("TensorFlow not available")
                return None
                
        except Exception as e:
            self.logger.error(f"Error loading {model_type}: {e}")
            return None
    
    def load_models(self, dataset: str) -> bool:
        """
        Load ALL 4 models for a dataset (new method for dashboard)
        Returns True if at least one model loaded successfully
        """
        success_count = 0
        
        print(f"\n Loading models for {dataset}...")
        
        for model_type in self.model_types:
            try:
                model_path = self.outputs_path / dataset / model_type / "models" / f"{model_type}_best_model.h5"
                
                if not model_path.exists():
                    print(f"  ✗ Model not found: {model_type}")
                    continue
                
                if HAS_TF:
                    # Define custom objects - use STRING names for metrics
                    custom_objects = {
                        'mse': 'mse',  # Use string, not object
                        'mae': 'mae',
                        'rmse': 'mse',  # Map to standard mse
                        'mean_squared_error': 'mse',
                        'mean_absolute_error': 'mae',
                        'MSE': 'mse',
                        'MAE': 'mae'
                    }
                    
                    try:
                        model = tf.keras.models.load_model(
                            str(model_path), 
                            custom_objects=custom_objects, 
                            compile=False
                        )
                        cache_key = f"{dataset}_{model_type}"
                        self.models[cache_key] = model
                        
                        # Load preprocessing artifacts
                        self._load_artifacts(dataset, model_type)
                        
                        print(f"  ✓ Loaded {model_type}")
                        success_count += 1
                    except Exception as e:
                        # Try without custom objects
                        try:
                            model = tf.keras.models.load_model(str(model_path), compile=False)
                            cache_key = f"{dataset}_{model_type}"
                            self.models[cache_key] = model
                            self._load_artifacts(dataset, model_type)
                            print(f"  ✓ Loaded {model_type} (no custom objects)")
                            success_count += 1
                        except Exception as e2:
                            print(f"  ✗ Failed to load {model_type}: {e2}")
                else:
                    print(f"  ✗ TensorFlow not available")
                    
            except Exception as e:
                print(f"  ✗ Failed to load {model_type}: {e}")
        
        if success_count > 0:
            print(f"\n✅ Successfully loaded {success_count}/{len(self.model_types)} models for {dataset}\n")
            return True
        else:
            print(f"\n❌ Failed to load any models for {dataset}\n")
            return False
    
    def _load_artifacts(self, dataset: str, model_type: str):
        """Load preprocessing artifacts"""
        artifacts_path = self.outputs_path / dataset / model_type / "artifacts"
        cache_key = f"{dataset}_{model_type}"
        
        try:
            # Load scaler
            scaler_path = artifacts_path / "feature_scaler.pkl"
            if scaler_path.exists():
                self.scalers[cache_key] = joblib.load(scaler_path)
            
            # Load feature columns
            features_path = artifacts_path / "feature_columns.pkl"
            if features_path.exists():
                self.feature_columns[cache_key] = joblib.load(features_path)
                
        except Exception as e:
            self.logger.error(f"Error loading artifacts: {e}")
    
    def preprocess_data(self, data: pd.DataFrame, dataset: str, 
                       model_type: str, sequence_length: int = 50) -> np.ndarray:
        """Preprocess data for model input"""
        cache_key = f"{dataset}_{model_type}"
        
        # Get feature columns
        if cache_key in self.feature_columns:
            feature_cols = self.feature_columns[cache_key]
        else:
            # Default features
            feature_cols = [col for col in data.columns if col.startswith(('sensor_', 'op_setting'))]
        
        # Ensure columns exist
        for col in feature_cols:
            if col not in data.columns:
                data[col] = 0
        
        # Select features
        X = data[feature_cols].values
        
        # Scale
        if cache_key in self.scalers:
            X = self.scalers[cache_key].transform(X)
        
        # Create sequence
        if len(X) < sequence_length:
            pad_length = sequence_length - len(X)
            padding = np.zeros((pad_length, X.shape[1]))
            X = np.vstack([padding, X])
        else:
            X = X[-sequence_length:]
        
        # Reshape for model (1, sequence_length, features)
        X = X.reshape(1, sequence_length, -1)
        
        return X
    
    def predict_single_model(self, data: pd.DataFrame, dataset: str,
                           model_type: str, sequence_length: int = 50) -> Optional[ModelPrediction]:
        """Get prediction from a single model"""
        cache_key = f"{dataset}_{model_type}"
        
        if cache_key not in self.models:
            return None
        
        try:
            import time
            start_time = time.time()
            
            # Preprocess
            X = self.preprocess_data(data, dataset, model_type, sequence_length)
            
            # Predict
            model = self.models[cache_key]
            prediction = model.predict(X, verbose=0)
            predicted_rul = float(prediction[0][0])
            
            # Calculate confidence (use R² from performance metrics)
            performance = self.model_performance[dataset][model_type]
            confidence = 1.0 - (performance['rmse'] / 130.0)  # Normalize by max RUL
            
            prediction_time = time.time() - start_time
            
            return ModelPrediction(
                model_name=model_type,
                predicted_rul=predicted_rul,
                confidence=confidence,
                prediction_time=prediction_time
            )
            
        except Exception as e:
            self.logger.error(f"Error predicting with {model_type}: {e}")
            return None
    
    def predict_ensemble(self, data: pd.DataFrame, dataset: str,
                        sequence_length: int = 50) -> EnsemblePrediction:
        """Get ensemble prediction from all models"""
        predictions = []
        
        # Get predictions from all loaded models
        for model_type in self.model_types:
            pred = self.predict_single_model(data, dataset, model_type, sequence_length)
            if pred is not None:
                predictions.append(pred)
        
        if not predictions:
            raise ValueError(f"No valid predictions for {dataset}")
        
        # Calculate weighted ensemble
        weights = [self.model_performance[dataset][p.model_name]['weight'] for p in predictions]
        total_weight = sum(weights)
        
        ensemble_rul = sum(p.predicted_rul * w for p, w in zip(predictions, weights)) / total_weight
        ensemble_confidence = sum(p.confidence * w for p, w in zip(predictions, weights)) / total_weight
        
        # Model agreement
        rul_values = [p.predicted_rul for p in predictions]
        agreement = 1.0 / (1.0 + np.std(rul_values))
        
        # Best/worst models
        sorted_preds = sorted(predictions, key=lambda x: x.confidence, reverse=True)
        best_model = sorted_preds[0].model_name
        worst_model = sorted_preds[-1].model_name
        
        return EnsemblePrediction(
            ensemble_rul=ensemble_rul,
            ensemble_confidence=ensemble_confidence,
            individual_predictions=predictions,
            model_agreement=agreement,
            best_model=best_model,
            worst_model=worst_model
        )
    
    def get_best_model(self, dataset: str) -> str:
        """Get the best performing model for a dataset"""
        performances = self.model_performance[dataset]
        best = min(performances.items(), key=lambda x: x[1]['rmse'])
        return best[0]
    
    def get_available_models(self, dataset: str) -> List[str]:
        """Get list of loaded models for a dataset"""
        available = []
        for model_type in self.model_types:
            cache_key = f"{dataset}_{model_type}"
            if cache_key in self.models:
                available.append(model_type)
        return available


# Test code
if __name__ == "__main__":
    print("=== Model Manager Test ===\n")
    
    # Initialize
    manager = ModelManager(outputs_path="../outputs")
    
    # Test loading models
    success = manager.load_models("FD001")
    
    if success:
        print("\n✅ Model Manager is working!")
        print(f"Loaded models: {manager.get_available_models('FD001')}")
    else:
        print("\n❌ Failed to load models")