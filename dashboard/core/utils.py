"""
Core utility functions for the fleet management system.
"""

import json
import os
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SystemConfig:
    """System configuration constants and settings."""
    
    # Model paths
    BASE_OUTPUT_DIR = "outputs"
    MODELS_DIR = "models"
    ARTIFACTS_DIR = "artifacts"
    
    # Dataset types
    DATASET_TYPES = ['FD001', 'FD002', 'FD003', 'FD004']
    
    # Model architectures (must match actual trained models)
    MODEL_ARCHITECTURES = [
        'lstm_autoencoder', 'gru_lstm_hybrid',
        'multi_branch_cnn_lstm', 'resnet_lstm'
    ]

    # Health status categories (matches config/settings.py HEALTH_THRESHOLDS)
    HEALTH_STATUS = {
        'HEALTHY': {'min_rul': 80, 'color': 'green'},
        'WARNING': {'min_rul': 30, 'color': 'yellow'},
        'CRITICAL': {'min_rul': 0, 'color': 'red'},
    }

    # Alert thresholds (matches config/settings.py ALERT_THRESHOLDS)
    ALERT_THRESHOLDS = {
        'rul_critical': 20,
        'rul_warning': 50,
        'anomaly_score': 0.8,
        'trend_degradation': 2.0
    }
    
    # Dashboard refresh intervals (seconds)
    REFRESH_INTERVALS = {
        'realtime': 5,
        'fleet_overview': 30,
        'maintenance': 60,
        'performance': 300
    }

def current_timestamp() -> str:
    """Get current timestamp as ISO format string."""
    return datetime.now().isoformat()

def load_json(file_path: str) -> Dict[str, Any]:
    """Load JSON data from file with error handling."""
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        return {}
    except json.JSONDecodeError:
        logger.error(f"Invalid JSON in file: {file_path}")
        return {}

def save_json(data: Dict[str, Any], file_path: str) -> bool:
    """Save data to JSON file with error handling."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        return True
    except Exception as e:
        logger.error(f"Error saving JSON to {file_path}: {str(e)}")
        return False

def classify_engine_dataset(engine_data: Dict[str, Any]) -> str:
    """
    Classify engine data to determine dataset type (FD001-FD004).
    
    Args:
        engine_data: Engine sensor data and characteristics
        
    Returns:
        Dataset type string (FD001, FD002, FD003, or FD004)
    """
    # Simple classification based on operating conditions
    # In real implementation, this would use more sophisticated logic
    if 'operating_conditions' in engine_data:
        conditions = engine_data['operating_conditions']
        if conditions.get('fault_modes', 1) == 1:
            if conditions.get('operating_settings', 1) == 1:
                return 'FD001'
            else:
                return 'FD002'
        else:
            if conditions.get('operating_settings', 1) == 1:
                return 'FD003'
            else:
                return 'FD004'
    
    # Default classification
    return 'FD001'

def calculate_prediction_confidence(prediction: np.ndarray) -> float:
    """
    Calculate confidence score for a prediction.
    
    Args:
        prediction: Model prediction array
        
    Returns:
        Confidence score between 0 and 1
    """
    if len(prediction.shape) > 1:
        # For multi-output predictions, use variance-based confidence
        variance = np.var(prediction)
        confidence = 1.0 / (1.0 + variance)
    else:
        # For single predictions, use a default confidence
        confidence = 0.85
    
    return min(max(confidence, 0.0), 1.0)

def calculate_ensemble_confidence(predictions: Dict[str, float], 
                                confidence_scores: Dict[str, float]) -> float:
    """
    Calculate ensemble confidence based on individual model predictions.
    
    Args:
        predictions: Dictionary of model predictions
        confidence_scores: Dictionary of individual confidence scores
        
    Returns:
        Ensemble confidence score
    """
    # Calculate prediction agreement (lower variance = higher confidence)
    pred_values = list(predictions.values())
    agreement = 1.0 / (1.0 + np.var(pred_values))
    
    # Average individual confidences
    avg_confidence = np.mean(list(confidence_scores.values()))
    
    # Combine agreement and average confidence
    ensemble_confidence = 0.6 * agreement + 0.4 * avg_confidence
    
    return min(max(ensemble_confidence, 0.0), 1.0)

def calculate_model_agreement(predictions: Dict[str, float]) -> float:
    """
    Calculate agreement score between model predictions.
    
    Args:
        predictions: Dictionary of model predictions
        
    Returns:
        Agreement score between 0 and 1
    """
    if len(predictions) < 2:
        return 1.0
    
    pred_values = list(predictions.values())
    std_dev = np.std(pred_values)
    mean_pred = np.mean(pred_values)
    
    # Normalize by mean to get coefficient of variation
    if mean_pred > 0:
        cv = std_dev / mean_pred
        agreement = 1.0 / (1.0 + cv)
    else:
        agreement = 0.5
    
    return min(max(agreement, 0.0), 1.0)

def categorize_health_with_confidence(rul: float, confidence: float) -> str:
    """
    Categorize engine health status considering prediction confidence.
    
    Args:
        rul: Predicted remaining useful life
        confidence: Prediction confidence score
        
    Returns:
        Health status category
    """
    # Adjust thresholds based on confidence
    confidence_factor = 0.8 + 0.2 * confidence  # Scale: 0.8 to 1.0
    
    adjusted_rul = rul * confidence_factor

    if adjusted_rul >= SystemConfig.HEALTH_STATUS['HEALTHY']['min_rul']:
        return 'HEALTHY'
    elif adjusted_rul >= SystemConfig.HEALTH_STATUS['WARNING']['min_rul']:
        return 'WARNING'
    else:
        return 'CRITICAL'

def estimate_maintenance_window(rul: float) -> Dict[str, Any]:
    """
    Estimate maintenance window based on RUL prediction.
    
    Args:
        rul: Predicted remaining useful life
        
    Returns:
        Dictionary with maintenance window information
    """
    current_date = datetime.now()
    
    # Assume RUL is in flight cycles, convert to days
    # (assuming 2 flight cycles per day on average)
    days_remaining = rul / 2
    
    # Add safety margin (10% of RUL)
    safety_margin = days_remaining * 0.1
    maintenance_date = current_date + timedelta(days=(days_remaining - safety_margin))
    
    return {
        'estimated_date': maintenance_date.isoformat(),
        'days_remaining': int(days_remaining),
        'safety_margin_days': int(safety_margin),
        'urgency_level': 'HIGH' if days_remaining < 30 else 'MEDIUM' if days_remaining < 60 else 'LOW'
    }

def get_model_path(dataset_type: str, model_type: str, file_name: str = "best_model.h5") -> str:
    """
    Get the file path for a specific model.
    
    Args:
        dataset_type: Dataset type (FD001-FD004)
        model_type: Model architecture type
        file_name: Model file name
        
    Returns:
        Full path to the model file
    """
    return os.path.join(
        SystemConfig.BASE_OUTPUT_DIR,
        dataset_type,
        model_type,
        SystemConfig.MODELS_DIR,
        file_name
    )

def get_artifacts_path(dataset_type: str, model_type: str, file_name: str) -> str:
    """
    Get the file path for model artifacts.
    
    Args:
        dataset_type: Dataset type (FD001-FD004)
        model_type: Model architecture type
        file_name: Artifact file name
        
    Returns:
        Full path to the artifact file
    """
    return os.path.join(
        SystemConfig.BASE_OUTPUT_DIR,
        dataset_type,
        model_type,
        SystemConfig.ARTIFACTS_DIR,
        file_name
    )

def generate_engine_id(engine_data: Dict[str, Any]) -> str:
    """
    Generate a unique engine ID from engine data.
    
    Args:
        engine_data: Engine information dictionary
        
    Returns:
        Unique engine identifier
    """
    if 'engine_id' in engine_data:
        return str(engine_data['engine_id'])
    
    # Generate ID based on available data
    dataset_type = classify_engine_dataset(engine_data)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    return f"{dataset_type}_{timestamp}"

def validate_engine_data(engine_data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Validate engine data completeness and format.
    
    Args:
        engine_data: Engine data dictionary
        
    Returns:
        Tuple of (is_valid, error_messages)
    """
    errors = []
    
    # Required fields
    required_fields = ['sensor_data', 'operational_settings']
    for field in required_fields:
        if field not in engine_data:
            errors.append(f"Missing required field: {field}")
    
    # Validate sensor data
    if 'sensor_data' in engine_data:
        sensor_data = engine_data['sensor_data']
        if not isinstance(sensor_data, (dict, pd.DataFrame, np.ndarray)):
            errors.append("Invalid sensor_data format")
        elif isinstance(sensor_data, dict) and len(sensor_data) == 0:
            errors.append("Empty sensor_data")
    
    return len(errors) == 0, errors

def create_directory_structure(base_path: str):
    """
    Create necessary directory structure for the system.
    
    Args:
        base_path: Base directory path
    """
    directories = [
        'artifacts/predictions',
        'artifacts/reports',
        'artifacts/performance',
        'artifacts/maintenance',
        'artifacts/fleet_status'
    ]
    
    for directory in directories:
        full_path = os.path.join(base_path, directory)
        os.makedirs(full_path, exist_ok=True)
        logger.info(f"Created directory: {full_path}")

def format_rul_display(rul: float) -> str:
    """
    Format RUL value for display purposes.
    
    Args:
        rul: RUL value
        
    Returns:
        Formatted RUL string
    """
    if rul < 0:
        return "Maintenance Required"
    elif rul < SystemConfig.HEALTH_STATUS['WARNING']['min_rul']:
        return f"{rul:.1f} cycles (Critical)"
    elif rul < SystemConfig.HEALTH_STATUS['HEALTHY']['min_rul']:
        return f"{rul:.1f} cycles (Warning)"
    else:
        return f"{rul:.1f} cycles (Healthy)"

def get_health_color(health_status: str) -> str:
    """
    Get color code for health status.
    
    Args:
        health_status: Health status string
        
    Returns:
        Color code for the status
    """
    return SystemConfig.HEALTH_STATUS.get(health_status, {}).get('color', 'gray')

def calculate_system_uptime() -> Dict[str, Any]:
    """
    Calculate system uptime and availability metrics.
    
    Returns:
        Dictionary with uptime information
    """
    # In a real system, this would track actual uptime
    # For now, return mock data
    current_time = datetime.now()
    start_time = current_time - timedelta(days=30)  # Mock 30-day uptime
    
    return {
        'start_time': start_time.isoformat(),
        'current_time': current_time.isoformat(),
        'uptime_hours': 30 * 24,
        'availability_percentage': 99.5,
        'last_restart': (current_time - timedelta(days=7)).isoformat()
    }