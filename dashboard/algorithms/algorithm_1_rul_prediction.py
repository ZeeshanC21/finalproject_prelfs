"""
algorithms/algorithm_1_rul_prediction.py - Multi-Model RUL Prediction System

Algorithm 1: Multi-Model RUL Prediction System
- Ensemble prediction using multiple trained models
- Confidence-based weighting
- Adaptive model selection based on operational context
"""

import numpy as np
import pandas as pd
import json
from typing import Dict, List, Any, Optional
import logging
from datetime import datetime, timedelta

from config.settings import config
from core.data_manager import DataManager
from core.model_manager import ModelManager



class MultiModelRULPredictor:
    """
    Algorithm 1: Multi-Model RUL Prediction System
    
    Implements ensemble RUL prediction using multiple trained models
    with confidence-based weighting and adaptive model selection.
    """
    
    def __init__(self):
        self.data_manager = DataManager()
        self.model_manager = ModelManager()
        self.logger = logging.getLogger(__name__)
        
        # Cache for recent predictions
        self.prediction_cache = {}
        self.cache_duration = config.get("refresh_intervals.rul_predictions", 60)
    
    def predict_rul_ensemble(self, engine_data: Dict[str, Any], engine_id: str) -> Dict[str, Any]:
        """
        FUNCTION predict_rul_ensemble(engine_data, engine_id)
        
        Main ensemble prediction function that combines multiple models
        for improved accuracy and confidence estimation.
        """
        try:
            # Check cache first
            cache_key = f"{engine_id}_{hash(str(engine_data))}"
            if self._is_prediction_cached(cache_key):
                cached_result = self.prediction_cache[cache_key]
                self.logger.info(f"Returning cached prediction for engine {engine_id}")
                return cached_result
            
            # Determine dataset type based on engine characteristics
            dataset_type = self._classify_engine_dataset(engine_data)
            
            # Load all available models for the dataset - FIXED: Added dataset parameter
            available_models = self.model_manager.get_available_models(dataset_type)
            
            if not available_models:
                self.logger.warning(f"No models available for dataset {dataset_type}")
                return self._generate_fallback_prediction(engine_id, dataset_type)
            
            # Get model performance weights
            model_weights = self._load_model_weights(dataset_type)
            
            # Generate predictions from all models
            individual_predictions = {}
            confidence_scores = {}
            valid_predictions = []
            
            for model_type in available_models:
                try:
                    # Preprocess data for this model type
                    processed_data = self._preprocess_for_model(engine_data, model_type)
                    
                    # Get prediction
                    prediction_result = self.model_manager.predict_rul_single_model(
                        processed_data, dataset_type, model_type
                    )
                    
                    individual_predictions[model_type] = prediction_result['predicted_rul']
                    confidence_scores[model_type] = prediction_result['confidence']
                    
                    if prediction_result['predicted_rul'] > 0:
                        valid_predictions.append({
                            'model_type': model_type,
                            'rul': prediction_result['predicted_rul'],
                            'confidence': prediction_result['confidence']
                        })
                    
                except Exception as e:
                    self.logger.error(f"Error getting prediction from {model_type}: {e}")
                    individual_predictions[model_type] = None
                    confidence_scores[model_type] = 0.0
            
            if not valid_predictions:
                self.logger.warning(f"No valid predictions obtained for engine {engine_id}")
                return self._generate_fallback_prediction(engine_id, dataset_type)
            
            # Weighted ensemble prediction
            final_rul, total_weight = 0.0, 0.0
            
            for pred in valid_predictions:
                model_type = pred['model_type']
                base_weight = model_weights.get(model_type, 0.1)
                confidence_weight = pred['confidence']
                
                # Combined weight = base performance weight * confidence
                combined_weight = base_weight * confidence_weight
                
                final_rul += pred['rul'] * combined_weight
                total_weight += combined_weight
            
            if total_weight > 0:
                final_rul = final_rul / total_weight
            else:
                final_rul = np.mean([p['rul'] for p in valid_predictions])
            
            # Calculate ensemble confidence and model agreement
            ensemble_confidence = self._calculate_ensemble_confidence(valid_predictions)
            model_agreement = self._calculate_model_agreement([p['rul'] for p in valid_predictions])
            
            # Create prediction result
            prediction_result = {
                'engine_id': engine_id,
                'predicted_rul': max(0, final_rul),  # RUL cannot be negative
                'confidence': ensemble_confidence,
                'individual_predictions': individual_predictions,
                'confidence_scores': confidence_scores,
                'model_agreement': model_agreement,
                'timestamp': datetime.now(),
                'dataset_type': dataset_type,
                'models_used': len(valid_predictions),
                'ensemble_method': 'weighted_confidence'
            }
            
            # Cache the prediction
            self.prediction_cache[cache_key] = prediction_result
            
            # Save prediction results to file
            self._save_prediction_result(prediction_result)
            
            self.logger.info(f"Generated ensemble RUL prediction for engine {engine_id}: {final_rul:.1f} cycles")
            return prediction_result
            
        except Exception as e:
            self.logger.error(f"Error in ensemble RUL prediction for engine {engine_id}: {e}")
            return self._generate_fallback_prediction(engine_id, 'FD001')
    
    def select_optimal_model(self, engine_data: Dict[str, Any], historical_performance: Dict[str, Any]) -> tuple:
        """
        FUNCTION select_optimal_model(engine_data, historical_performance)
        
        Adaptive model selection based on operational context and historical performance.
        """
        try:
            dataset_type = self._classify_engine_dataset(engine_data)
            
            # Load performance metrics for all models
            performance_data = self._load_performance_data(dataset_type)
            
            if not performance_data:
                return 'ensemble', {}
            
            # Analyze operational context
            operational_context = {
                'flight_cycles': self._extract_flight_cycles(engine_data),
                'operating_conditions': self._extract_operating_conditions(engine_data),
                'degradation_pattern': self._analyze_degradation_pattern(engine_data)
            }
            
            # Calculate model scores based on multiple criteria
            model_scores = {}
            
            for model_type in performance_data:
                # Base performance score (40%)
                base_score = performance_data[model_type].get('test_rmse_inverse', 0.5)
                
                # Context fitness score (30%)
                context_bonus = self._calculate_context_fitness(model_type, operational_context)
                
                # Recent performance score (30%)
                recent_performance = self._get_recent_accuracy(model_type, dataset_type)
                
                # Weighted final score
                final_score = (base_score * 0.4) + (context_bonus * 0.3) + (recent_performance * 0.3)
                model_scores[model_type] = final_score
            
            # Select optimal model
            if model_scores:
                optimal_model = max(model_scores.keys(), key=lambda k: model_scores[k])
            else:
                optimal_model = 'ensemble'  # Default fallback
            
            self.logger.info(f"Selected optimal model: {optimal_model} with score {model_scores.get(optimal_model, 0):.3f}")
            return optimal_model, model_scores
            
        except Exception as e:
            self.logger.error(f"Error in model selection: {e}")
            return 'ensemble', {}
    
    def _classify_engine_dataset(self, engine_data: Dict[str, Any]) -> str:
        """Classify which dataset type (FD001-FD004) best matches the engine characteristics"""
        # If explicitly provided, use it
        if 'dataset_type' in engine_data:
            return engine_data['dataset_type']
        
        # Otherwise, analyze characteristics to classify
        sensor_readings = engine_data.get('sensor_readings', {})
        
        # Simple heuristic based on sensor value ranges
        # This would be more sophisticated in a real implementation
        temp_variation = self._calculate_sensor_variation(sensor_readings, ['T24', 'T30', 'T50'])
        pressure_variation = self._calculate_sensor_variation(sensor_readings, ['P2', 'P15', 'P30'])
        
        if temp_variation < 0.1 and pressure_variation < 0.1:
            return 'FD001'  # Single fault, single condition
        elif temp_variation < 0.1:
            return 'FD003'  # Multiple fault, single condition  
        elif pressure_variation < 0.1:
            return 'FD002'  # Single fault, multiple conditions
        else:
            return 'FD004'  # Multiple fault, multiple conditions
    
    def _load_model_weights(self, dataset_type: str) -> Dict[str, float]:
        """Load model performance weights for ensemble"""
        try:
            # Try to load from saved performance data
            artifacts_path = config.get_model_path(dataset_type, 'ensemble', 'artifacts')
            weights_file = artifacts_path / 'model_performance.json'
            
            if weights_file.exists():
                with open(weights_file, 'r') as f:
                    data = json.load(f)
                    return data.get('model_weights', config.get('models.performance_weights', {}))
        except Exception as e:
            self.logger.error(f"Error loading model weights: {e}")
        
        # Return default weights
        return config.get('models.performance_weights', {})
    
    def _preprocess_for_model(self, engine_data: Dict[str, Any], model_type: str) -> np.ndarray:
        """Preprocess engine data for specific model architecture"""
        return self.model_manager._prepare_model_data(engine_data, model_type)
    
    def _calculate_ensemble_confidence(self, predictions: List[Dict[str, Any]]) -> float:
        """Calculate confidence for ensemble prediction"""
        if not predictions:
            return 0.0
        
        # Average individual confidences
        avg_confidence = np.mean([p['confidence'] for p in predictions])
        
        # Agreement bonus - higher confidence when models agree
        rul_values = [p['rul'] for p in predictions]
        agreement = self._calculate_model_agreement(rul_values)
        agreement_bonus = agreement * 0.2
        
        # Model count bonus - more models = higher confidence
        count_bonus = min(len(predictions) * 0.05, 0.15)
        
        final_confidence = min(avg_confidence + agreement_bonus + count_bonus, 0.99)
        return max(final_confidence, 0.1)
    
    def _calculate_model_agreement(self, predictions: List[float]) -> float:
        """Calculate agreement between model predictions (0-1 scale)"""
        if len(predictions) < 2:
            return 1.0
        
        # Calculate coefficient of variation
        mean_pred = np.mean(predictions)
        if mean_pred == 0:
            return 0.0
        
        cv = np.std(predictions) / mean_pred
        
        # Convert to agreement score (lower variation = higher agreement)
        agreement = 1.0 / (1.0 + cv)
        return min(max(agreement, 0.0), 1.0)
    
    def _extract_flight_cycles(self, engine_data: Dict[str, Any]) -> int:
        """Extract flight cycle count from engine data"""
        return engine_data.get('cycle', engine_data.get('total_cycles', 0))
    
    def _extract_operating_conditions(self, engine_data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract operating conditions from sensor data"""
        sensor_readings = engine_data.get('sensor_readings', {})
        
        return {
            'altitude_setting': sensor_readings.get('P2', 0),
            'mach_number': sensor_readings.get('P15', 0),
            'throttle_resolver_angle': sensor_readings.get('P30', 0)
        }
    
    def _analyze_degradation_pattern(self, engine_data: Dict[str, Any]) -> str:
        """Analyze degradation pattern from historical data"""
        # This would analyze historical trends in a real implementation
        # For now, return a simulated pattern
        patterns = ['gradual', 'accelerating', 'stable', 'irregular']
        return np.random.choice(patterns)
    
    def _load_performance_data(self, dataset_type: str) -> Dict[str, Any]:
        """Load model performance comparison data"""
        try:
            comparison_file = config.get_model_path(dataset_type, 'ensemble', 'artifacts') / 'model_comparison.json'
            
            if comparison_file.exists():
                with open(comparison_file, 'r') as f:
                    return json.load(f)
        except Exception as e:
            self.logger.error(f"Error loading performance data: {e}")
        
        return {}
    
    def _calculate_context_fitness(self, model_type: str, operational_context: Dict[str, Any]) -> float:
        """Calculate how well a model fits the operational context"""
        # Model-specific fitness based on operational context
        fitness_scores = {
            'lstm': 0.7,           # Good for sequential patterns
            'transformer': 0.9,    # Excellent for complex patterns
            'cnn_lstm_attention': 0.85,  # Very good for multi-modal patterns
            'ensemble': 0.8,       # Good overall performance
            'resnet_lstm': 0.75,   # Good for deep patterns
            'advanced': 0.8,       # Good for complex scenarios
            'lightweight': 0.6,    # Fast but less accurate
            'standard': 0.65       # Baseline performance
        }
        
        base_fitness = fitness_scores.get(model_type, 0.5)
        
        # Adjust based on degradation pattern
        degradation_pattern = operational_context.get('degradation_pattern', 'gradual')
        if degradation_pattern == 'irregular' and model_type in ['transformer', 'cnn_lstm_attention']:
            base_fitness += 0.1
        elif degradation_pattern == 'gradual' and model_type in ['lstm', 'standard']:
            base_fitness += 0.05
        
        return min(base_fitness, 1.0)
    
    def _get_recent_accuracy(self, model_type: str, dataset_type: str) -> float:
        """Get recent accuracy performance for a model"""
        # In a real implementation, this would track recent prediction accuracy
        # For now, return simulated recent performance
        base_accuracy = {
            'ensemble': 0.9, 'transformer': 0.85, 'cnn_lstm_attention': 0.82,
            'advanced': 0.8, 'resnet_lstm': 0.78, 'lstm': 0.75,
            'lightweight': 0.7, 'standard': 0.68
        }
        
        # Add some random variation to simulate recent performance
        base = base_accuracy.get(model_type, 0.6)
        variation = np.random.normal(0, 0.05)
        return min(max(base + variation, 0.1), 0.99)
    
    def _calculate_sensor_variation(self, sensor_readings: Dict[str, float], sensor_list: List[str]) -> float:
        """Calculate variation in sensor readings"""
        values = [sensor_readings.get(sensor, 0) for sensor in sensor_list if sensor in sensor_readings]
        
        if len(values) < 2:
            return 0.0
        
        return np.std(values) / (np.mean(values) + 1e-6)  # Coefficient of variation
    
    def _generate_fallback_prediction(self, engine_id: str, dataset_type: str) -> Dict[str, Any]:
        """Generate a fallback prediction when models are unavailable"""
        # Simple fallback based on dataset characteristics
        base_rul_map = {'FD001': 80, 'FD002': 60, 'FD003': 70, 'FD004': 50}
        base_rul = base_rul_map.get(dataset_type, 65)
        
        # Add some randomness but keep it reasonable
        simulated_rul = max(0, base_rul + np.random.normal(0, 15))
        
        return {
            'engine_id': engine_id,
            'predicted_rul': simulated_rul,
            'confidence': 0.5,
            'individual_predictions': {'fallback': simulated_rul},
            'confidence_scores': {'fallback': 0.5},
            'model_agreement': 1.0,
            'timestamp': datetime.now(),
            'dataset_type': dataset_type,
            'models_used': 0,
            'ensemble_method': 'fallback',
            'is_fallback': True
        }
    
    def _save_prediction_result(self, prediction_result: Dict[str, Any]):
        """Save prediction result to file"""
        try:
            # Create outputs directory for predictions
            predictions_dir = self.data_manager.project_root / "outputs" / "artifacts" / "predictions"
            predictions_dir.mkdir(parents=True, exist_ok=True)
            
            # Save individual prediction
            engine_id = prediction_result['engine_id']
            filename = f"{engine_id}_latest.json"
            
            with open(predictions_dir / filename, 'w') as f:
                # Convert datetime to string for JSON serialization
                result_copy = prediction_result.copy()
                result_copy['timestamp'] = result_copy['timestamp'].isoformat()
                json.dump(result_copy, f, indent=2)
                
        except Exception as e:
            self.logger.error(f"Error saving prediction result: {e}")
    
    def _is_prediction_cached(self, cache_key: str) -> bool:
        """Check if a prediction is cached and still valid"""
        if cache_key not in self.prediction_cache:
            return False
        
        cached_result = self.prediction_cache[cache_key]
        cache_time = cached_result.get('timestamp')
        
        if not cache_time:
            return False
        
        # Check if cache is still valid
        if isinstance(cache_time, str):
            cache_time = datetime.fromisoformat(cache_time)
        
        elapsed = datetime.now() - cache_time
        return elapsed.total_seconds() < self.cache_duration
    
    def get_prediction_history(self, engine_id: str, days: int = 7) -> List[Dict[str, Any]]:
        """Get prediction history for an engine"""
        history = []
        
        try:
            predictions_dir = self.data_manager.project_root / "outputs" / "artifacts" / "predictions"
            
            # In a real implementation, this would load from a database or multiple files
            # For now, return simulated history
            for i in range(days):
                date = datetime.now() - timedelta(days=i)
                base_rul = 100 - i * 5  # Decreasing RUL over time
                
                history.append({
                    'timestamp': date,
                    'predicted_rul': max(0, base_rul + np.random.normal(0, 3)),
                    'confidence': 0.8 + np.random.normal(0, 0.1),
                    'engine_id': engine_id
                })
                
        except Exception as e:
            self.logger.error(f"Error loading prediction history: {e}")
        
        return history
    
    def clear_prediction_cache(self):
        """Clear prediction cache"""
        self.prediction_cache.clear()
        self.logger.info("Prediction cache cleared")

_global_predictor = MultiModelRULPredictor()

def predict_rul_ensemble(engine_data, engine_id):
    """
    Wrapper around MultiModelRULPredictor.predict_rul_ensemble
    for easy import by other algorithms or dashboard pages.
    """
    return _global_predictor.predict_rul_ensemble(engine_data, engine_id)