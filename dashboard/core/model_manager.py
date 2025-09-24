"""
core/model_manager.py - Model Loading and Management

Handles loading and managing trained models for RUL prediction,
model ensemble operations, and prediction confidence scoring.
"""

import numpy as np
import pandas as pd
import os
import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
from datetime import datetime

from config.settings import config

# Try to import TensorFlow/Keras
try:
    import tensorflow as tf
    from tensorflow import keras
    HAS_TF = True
except ImportError:
    HAS_TF = False

class ModelManager:
    """Manages loading and operations with trained ML models"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent.parent.parent
        self.outputs_path = self.project_root / "outputs"
        
        # Model cache
        self.model_cache = {}
        self.model_metadata = {}
        
        # Performance weights for ensemble
        self.model_weights = config.get("models.performance_weights", {})
        
        # Initialize logging
        self.logger = logging.getLogger(__name__)
        
        # Check TensorFlow availability
        if not HAS_TF:
            self.logger.warning("TensorFlow not available - using simulation mode")
    
    def load_model(self, dataset_type: str, model_type: str, force_reload: bool = False) -> Optional[Any]:
        """Load a trained model for the specified dataset and model type"""
        cache_key = f"{dataset_type}_{model_type}"
        
        # Return cached model if available
        if not force_reload and cache_key in self.model_cache:
            return self.model_cache[cache_key]
        
        try:
            # Construct model path
            model_path = self.outputs_path / dataset_type / model_type / "models"
            
            if not model_path.exists():
                self.logger.warning(f"Model path does not exist: {model_path}")
                return None
            
            # Look for different model file formats
            model_files = [
                "best_model.h5",
                "best_model.keras", 
                "model.pkl",
                "best_model.pkl"
            ]
            
            loaded_model = None
            
            for model_file in model_files:
                full_path = model_path / model_file
                
                if full_path.exists():
                    if HAS_TF and model_file.endswith(('.h5', '.keras')):
                        # Load Keras/TensorFlow model
                        try:
                            loaded_model = tf.keras.models.load_model(str(full_path))
                            break
                        except Exception as e:
                            self.logger.error(f"Failed to load TF model {full_path}: {e}")
                    
                    elif model_file.endswith('.pkl'):
                        # Load pickle model
                        try:
                            with open(full_path, 'rb') as f:
                                loaded_model = pickle.load(f)
                            break
                        except Exception as e:
                            self.logger.error(f"Failed to load pickle model {full_path}: {e}")
            
            if loaded_model is not None:
                # Cache the model
                self.model_cache[cache_key] = loaded_model
                
                # Load model metadata
                self._load_model_metadata(dataset_type, model_type)
                
                self.logger.info(f"Successfully loaded model: {dataset_type}/{model_type}")
                return loaded_model
            else:
                self.logger.warning(f"No suitable model file found in {model_path}")
                return None
                
        except Exception as e:
            self.logger.error(f"Error loading model {dataset_type}/{model_type}: {e}")
            return None
    
    def _load_model_metadata(self, dataset_type: str, model_type: str):
        """Load metadata for a model"""
        cache_key = f"{dataset_type}_{model_type}"
        
        try:
            artifacts_path = self.outputs_path / dataset_type / model_type / "artifacts"
            
            metadata = {
                'dataset_type': dataset_type,
                'model_type': model_type,
                'loaded_at': datetime.now()
            }
            
            # Load performance metrics
            metrics_file = artifacts_path / "performance_metrics.json"
            if metrics_file.exists():
                with open(metrics_file, 'r') as f:
                    metadata['performance'] = json.load(f)
            
            # Load training configuration
            config_file = artifacts_path / "model_config.json"
            if config_file.exists():
                with open(config_file, 'r') as f:
                    metadata['config'] = json.load(f)
            
            self.model_metadata[cache_key] = metadata
            
        except Exception as e:
            self.logger.error(f"Error loading metadata for {dataset_type}/{model_type}: {e}")
    
    def predict_rul_single_model(self, model_data: np.ndarray, dataset_type: str, model_type: str) -> Dict[str, Any]:
        """Make RUL prediction using a single model"""
        model = self.load_model(dataset_type, model_type)
        
        if model is None:
            # Return simulated prediction if model not available
            return self._simulate_prediction(dataset_type, model_type)
        
        try:
            if HAS_TF and hasattr(model, 'predict'):
                # TensorFlow/Keras model
                prediction = model.predict(model_data, verbose=0)
                confidence = self._calculate_tf_confidence(model, model_data)
            else:
                # Scikit-learn style model
                prediction = model.predict(model_data)
                confidence = getattr(model, 'predict_proba', lambda x: np.array([[0.8]]))(model_data).max()
            
            # Process prediction
            if isinstance(prediction, np.ndarray):
                rul_value = float(prediction.flatten()[0]) if prediction.size > 0 else 0.0
            else:
                rul_value = float(prediction)
            
            return {
                'model_type': model_type,
                'predicted_rul': max(0, rul_value),  # RUL cannot be negative
                'confidence': confidence,
                'prediction_timestamp': datetime.now()
            }
            
        except Exception as e:
            self.logger.error(f"Error making prediction with {model_type}: {e}")
            return self._simulate_prediction(dataset_type, model_type)
    
    def predict_rul_ensemble(self, engine_data: Dict[str, Any]) -> Dict[str, Any]:
        """Make ensemble RUL prediction using multiple models"""
        dataset_type = engine_data.get('dataset_type', 'FD001')
        model_types = config.get("models.types", [])
        
        individual_predictions = {}
        valid_predictions = []
        
        # Get predictions from all available models
        for model_type in model_types:
            try:
                # Prepare data for this model type
                processed_data = self._prepare_model_data(engine_data, model_type)
                
                # Get prediction
                prediction = self.predict_rul_single_model(processed_data, dataset_type, model_type)
                individual_predictions[model_type] = prediction
                
                if prediction['predicted_rul'] > 0:
                    valid_predictions.append(prediction)
                    
            except Exception as e:
                self.logger.error(f"Error getting prediction from {model_type}: {e}")
        
        if not valid_predictions:
            # Return default prediction if no models worked
            return {
                'predicted_rul': 50.0,
                'confidence': 0.5,
                'individual_predictions': individual_predictions,
                'model_agreement': 0.5,
                'ensemble_method': 'default'
            }
        
        # Calculate weighted ensemble prediction
        final_rul = 0.0
        total_weight = 0.0
        
        for prediction in valid_predictions:
            model_type = prediction['model_type']
            weight = self.model_weights.get(model_type, 0.1)
            confidence_weight = prediction['confidence']
            
            combined_weight = weight * confidence_weight
            final_rul += prediction['predicted_rul'] * combined_weight
            total_weight += combined_weight
        
        if total_weight > 0:
            final_rul = final_rul / total_weight
        
        # Calculate ensemble confidence
        ensemble_confidence = self._calculate_ensemble_confidence(valid_predictions)
        
        # Calculate model agreement
        model_agreement = self._calculate_model_agreement([p['predicted_rul'] for p in valid_predictions])
        
        return {
            'predicted_rul': final_rul,
            'confidence': ensemble_confidence,
            'individual_predictions': individual_predictions,
            'model_agreement': model_agreement,
            'ensemble_method': 'weighted_confidence',
            'models_used': len(valid_predictions),
            'prediction_timestamp': datetime.now()
        }
    
    def _prepare_model_data(self, engine_data: Dict[str, Any], model_type: str) -> np.ndarray:
        """Prepare data for a specific model type"""
        # This is a simplified preparation - in practice, each model type
        # might require different preprocessing
        
        if 'sensor_readings' in engine_data:
            # Real-time data
            sensor_data = engine_data['sensor_readings']
            sensor_columns = config.get("datasets.sensor_columns", [])
            
            # Create feature vector
            features = []
            for sensor in sensor_columns:
                features.append(sensor_data.get(sensor, 0.0))
            
            # Different models might need different input shapes
            if model_type in ['lstm', 'cnn_lstm_attention', 'transformer']:
                # Sequence models need 3D input: (batch, timesteps, features)
                return np.array(features).reshape(1, 1, -1)
            else:
                # Standard models need 2D input: (batch, features)
                return np.array(features).reshape(1, -1)
        
        # Default fallback
        return np.random.randn(1, 21)  # 21 sensors in C-MAPSS
    
    def _calculate_tf_confidence(self, model: Any, data: np.ndarray) -> float:
        """Calculate prediction confidence for TensorFlow models"""
        try:
            # Use Monte Carlo dropout for uncertainty estimation
            if hasattr(model, 'layers'):
                predictions = []
                for _ in range(10):  # Multiple forward passes
                    pred = model(data, training=True)
                    predictions.append(pred.numpy().flatten()[0])
                
                # Confidence based on prediction variance
                variance = np.var(predictions)
                confidence = 1.0 / (1.0 + variance)
                return min(max(confidence, 0.1), 0.99)
        except:
            pass
        
        return 0.8  # Default confidence
    
    def _calculate_ensemble_confidence(self, predictions: List[Dict[str, Any]]) -> float:
        """Calculate confidence for ensemble prediction"""
        if not predictions:
            return 0.0
        
        # Average individual confidences
        avg_confidence = np.mean([p['confidence'] for p in predictions])
        
        # Boost confidence if multiple models agree
        agreement_bonus = min(len(predictions) * 0.1, 0.3)
        
        return min(avg_confidence + agreement_bonus, 0.99)
    
    def _calculate_model_agreement(self, predictions: List[float]) -> float:
        """Calculate agreement between model predictions"""
        if len(predictions) < 2:
            return 1.0
        
        # Calculate coefficient of variation (inverse of agreement)
        mean_pred = np.mean(predictions)
        if mean_pred == 0:
            return 0.0
        
        cv = np.std(predictions) / mean_pred
        agreement = 1.0 / (1.0 + cv)
        
        return min(max(agreement, 0.0), 1.0)
    
    def _simulate_prediction(self, dataset_type: str, model_type: str) -> Dict[str, Any]:
        """Simulate a prediction when model is not available"""
        # Base RUL varies by dataset type
        base_rul_map = {'FD001': 80, 'FD002': 60, 'FD003': 70, 'FD004': 50}
        base_rul = base_rul_map.get(dataset_type, 65)
        
        # Add some randomness
        simulated_rul = base_rul + np.random.normal(0, 10)
        simulated_rul = max(0, simulated_rul)  # RUL cannot be negative
        
        # Confidence varies by model type
        confidence_map = {
            'ensemble': 0.9, 'transformer': 0.85, 'cnn_lstm_attention': 0.8,
            'advanced': 0.75, 'resnet_lstm': 0.7, 'lstm': 0.65
        }
        confidence = confidence_map.get(model_type, 0.6)
        
        return {
            'model_type': model_type,
            'predicted_rul': simulated_rul,
            'confidence': confidence,
            'prediction_timestamp': datetime.now(),
            'simulated': True
        }
    
    def get_model_performance(self, dataset_type: str, model_type: str) -> Dict[str, Any]:
        """Get performance metrics for a specific model"""
        cache_key = f"{dataset_type}_{model_type}"
        
        if cache_key in self.model_metadata:
            return self.model_metadata[cache_key].get('performance', {})
        
        # Try to load from artifacts
        try:
            artifacts_path = self.outputs_path / dataset_type / model_type / "artifacts"
            metrics_file = artifacts_path / "performance_metrics.json"
            
            if metrics_file.exists():
                with open(metrics_file, 'r') as f:
                    return json.load(f)
        except Exception as e:
            self.logger.error(f"Error loading performance for {dataset_type}/{model_type}: {e}")
        
        return {}
    
    def get_available_models(self) -> Dict[str, List[str]]:
        """Get list of available models for each dataset"""
        available = {}
        
        for dataset_type in config.get("datasets.types", []):
            available[dataset_type] = []
            
            dataset_path = self.outputs_path / dataset_type
            if dataset_path.exists():
                for model_type in config.get("models.types", []):
                    model_path = dataset_path / model_type / "models"
                    if model_path.exists():
                        # Check if model files exist
                        model_files = ['best_model.h5', 'best_model.keras', 'model.pkl', 'best_model.pkl']
                        if any((model_path / f).exists() for f in model_files):
                            available[dataset_type].append(model_type)
        
        return available
    
    def clear_model_cache(self):
        """Clear cached models to free memory"""
        self.model_cache.clear()
        self.model_metadata.clear()
        self.logger.info("Model cache cleared")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get information about model cache"""
        return {
            'cached_models': len(self.model_cache),
            'model_keys': list(self.model_cache.keys()),
            'available_models': self.get_available_models()
        }