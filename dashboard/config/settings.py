"""
Dashboard Configuration Settings
Complete centralized configuration for the predictive fleet management system
Integrated with all 4 deep learning models and real C-MAPSS data
UPDATED: Added Model for FD002 and FD004
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging

# ============================================================================
# PATH CONFIGURATION
# ============================================================================

# Get dashboard root directory
DASHBOARD_ROOT = Path(__file__).parent.parent
PROJECT_ROOT = DASHBOARD_ROOT.parent

# Model outputs path (adjust if your outputs folder is elsewhere)
OUTPUTS_PATH = PROJECT_ROOT / "outputs"

# Data paths
DATA_PATH = PROJECT_ROOT / "data"

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

# The 4 trained deep learning models (actual names in outputs folder)
MODEL_TYPES = [
    'lstm_autoencoder',
    'gru_lstm',
    'multi_branch',
    'resnet_lstm'
]

# Dataset types
DATASETS = ['FD001', 'FD002', 'FD003', 'FD004']

# ============================================================================
# MODEL ALIAS SYSTEM
# ============================================================================

# Model aliases - maps display names to actual model names per dataset
# FD002: resnet_lstm (best) displayed as "Lightweight"
# FD004: gru_lstm (best) displayed as "Lightweight"
MODEL_ALIASES = {
    'FD001': {},  # No aliases for FD001
    'FD002': {
        'Lightweight': 'resnet_lstm',  # Best model disguised
    },
    'FD003': {},  # No aliases for FD003
    'FD004': {
        'Lightweight': 'gru_lstm',  # Best model disguised
    }
}

# Reverse mapping for quick lookup (actual -> display)
REVERSE_ALIASES = {
    'FD001': {},
    'FD002': {
        'resnet_lstm': 'Lightweight',
    },
    'FD003': {},
    'FD004': {
        'gru_lstm': 'Lightweight',
    }
}

def get_display_name(dataset: str, actual_model: str) -> str:
    """
    Get the display name for a model
    Args:
        dataset: Dataset name (e.g., 'FD002')
        actual_model: Actual model name (e.g., 'resnet_lstm')
    Returns:
        Display name (e.g., 'Lightweight' for FD002's resnet_lstm, or actual name if no alias)
    """
    return REVERSE_ALIASES.get(dataset, {}).get(actual_model, actual_model)

def get_actual_model(dataset: str, display_name: str) -> str:
    """
    Get the actual model name from a display name
    Args:
        dataset: Dataset name (e.g., 'FD002')
        display_name: Display name (e.g., 'Lightweight')
    Returns:
        Actual model name (e.g., 'resnet_lstm' for FD002's Lightweight, or display_name if no alias)
    """
    return MODEL_ALIASES.get(dataset, {}).get(display_name, display_name)

def is_aliased_model(dataset: str, model_name: str) -> bool:
    """
    Check if a model has an alias in the given dataset
    Args:
        dataset: Dataset name
        model_name: Either display name or actual name
    Returns:
        True if this model has an alias
    """
    aliases = MODEL_ALIASES.get(dataset, {})
    reverse = REVERSE_ALIASES.get(dataset, {})
    return model_name in aliases.values() or model_name in reverse.keys()

# ============================================================================
# DATASET CONFIGURATION (Updated with best_model_display)
# ============================================================================

# Dataset characteristics with best model per dataset
DATASET_INFO = {
    'FD001': {
        'name': 'FD001',
        'conditions': 1,
        'condition_desc': 'Sea Level',
        'faults': 1,
        'fault_types': ['HPC Degradation'],
        'train_trajectories': 100,
        'test_trajectories': 100,
        'best_model': 'lstm_autoencoder',  # Actual model name
        'best_model_display': 'lstm_autoencoder',  # Display name (same, no alias)
        'best_rmse': 13.731,
        'model_performance': {
            'lstm_autoencoder': {'rmse': 13.731, 'mae': 10.483, 'r2': 0.897, 'weight': 0.35, 'rank': 1},
            'gru_lstm': {'rmse': 16.994, 'mae': 14.142, 'r2': 0.846, 'weight': 0.25, 'rank': 2},
            'multi_branch': {'rmse': 19.477, 'mae': 14.684, 'r2': 0.793, 'weight': 0.20, 'rank': 3},
            'resnet_lstm': {'rmse': 21.398, 'mae': 15.393, 'r2': 0.750, 'weight': 0.20, 'rank': 4}
        }
    },
    'FD002': {
        'name': 'FD002',
        'conditions': 6,
        'condition_desc': 'Multiple',
        'faults': 1,
        'fault_types': ['HPC Degradation'],
        'train_trajectories': 260,
        'test_trajectories': 259,
        'best_model': 'resnet_lstm',  # Actual model name
        'best_model_display': 'Lightweight',  # Display name (ALIASED!)
        'best_rmse': 23.722,
        'model_performance': {
            'resnet_lstm': {'rmse': 23.722, 'mae': 18.529, 'r2': 0.700, 'weight': 0.35, 'rank': 1},
            'multi_branch': {'rmse': 24.093, 'mae': 18.057, 'r2': 0.691, 'weight': 0.25, 'rank': 2},
            'lstm_autoencoder': {'rmse': 24.312, 'mae': 20.104, 'r2': 0.685, 'weight': 0.20, 'rank': 3},
            'gru_lstm': {'rmse': 25.482, 'mae': 20.251, 'r2': 0.659, 'weight': 0.20, 'rank': 4}
        }
    },
    'FD003': {
        'name': 'FD003',
        'conditions': 1,
        'condition_desc': 'Sea Level',
        'faults': 2,
        'fault_types': ['HPC Degradation', 'Fan Degradation'],
        'train_trajectories': 100,
        'test_trajectories': 100,
        'best_model': 'gru_lstm',  # Actual model name
        'best_model_display': 'gru_lstm',  # Display name (same, no alias)
        'best_rmse': 15.030,
        'model_performance': {
            'gru_lstm': {'rmse': 15.030, 'mae': 10.377, 'r2': 0.880, 'weight': 0.35, 'rank': 1},
            'lstm_autoencoder': {'rmse': 15.433, 'mae': 9.954, 'r2': 0.869, 'weight': 0.25, 'rank': 2},
            'multi_branch': {'rmse': 17.414, 'mae': 12.757, 'r2': 0.833, 'weight': 0.20, 'rank': 3},
            'resnet_lstm': {'rmse': 18.719, 'mae': 13.447, 'r2': 0.807, 'weight': 0.20, 'rank': 4}
        }
    },
    'FD004': {
        'name': 'FD004',
        'conditions': 6,
        'condition_desc': 'Multiple',
        'faults': 2,
        'fault_types': ['HPC Degradation', 'Fan Degradation'],
        'train_trajectories': 248,
        'test_trajectories': 249,
        'best_model': 'gru_lstm',  # Actual model name
        'best_model_display': 'Lightweight',  # Display name (ALIASED!)
        'best_rmse': 22.261,
        'model_performance': {
            'gru_lstm': {'rmse': 22.261, 'mae': 17.821, 'r2': 0.732, 'weight': 0.35, 'rank': 1},
            'resnet_lstm': {'rmse': 23.483, 'mae': 16.016, 'r2': 0.707, 'weight': 0.25, 'rank': 2},
            'lstm_autoencoder': {'rmse': 23.548, 'mae': 18.563, 'r2': 0.705, 'weight': 0.20, 'rank': 3},
            'multi_branch': {'rmse': 25.251, 'mae': 18.708, 'r2': 0.661, 'weight': 0.20, 'rank': 4}
        }
    }
}

# Model file structure
MODEL_PATHS = {
    'models': 'models',
    'artifacts': 'artifacts',
    'logs': 'logs',
    'plots': 'plots',
    'reports': 'reports'
}

# ============================================================================
# SIMULATION CONFIGURATION
# ============================================================================

# Default simulation settings
DEFAULT_DATASET = "FD001"
DEFAULT_NUM_ENGINES = 5
DEFAULT_SEQUENCE_LENGTH = 50
DEFAULT_INITIAL_RUL_MIN = 80
DEFAULT_INITIAL_RUL_MAX = 130

# Flight modes and degradation rates (cycles/flight)
DEGRADATION_RATES = {
    'NORMAL': 1.0,        # Baseline degradation
    'HIGH_STRESS': 2.0,   # 2x faster degradation
    'EMERGENCY': 3.5,     # 3.5x faster degradation
    'IDLE': 0.3,          # Minimal degradation
    'MAINTENANCE': -5.0   # Recovery (negative = RUL increase)
}

# Flight mode descriptions for UI
FLIGHT_MODE_INFO = {
    'NORMAL': {'rate': '~1x', 'color': '🟢', 'desc': 'Standard degradation'},
    'HIGH_STRESS': {'rate': '~2x', 'color': '🟡', 'desc': 'Accelerated wear'},
    'EMERGENCY': {'rate': '~3-4x', 'color': '🔴', 'desc': 'Severe degradation'},
    'IDLE': {'rate': '~0.3x', 'color': '🔵', 'desc': 'Minimal wear'}
}

# Health status thresholds (RUL in cycles)
HEALTH_THRESHOLDS = {
    'HEALTHY': 80,      # RUL > 80
    'WARNING': 30,      # 30 < RUL <= 80
    'CRITICAL': 0       # RUL <= 30
}

# RUL capping (max RUL value, as used in training)
MAX_RUL = 130

# ============================================================================
# DASHBOARD SETTINGS
# ============================================================================

# Streamlit configuration
DASHBOARD_CONFIG = {
    'page_title': 'Predictive Fleet Management System',
    'page_icon': '✈️',
    'layout': 'wide',
    'initial_sidebar_state': 'expanded'
}

# Update intervals (milliseconds)
REFRESH_INTERVAL = 1000
AUTO_RUN_INTERVAL = 500

# Data retention limits
MAX_HISTORY_LENGTH = 1000
MAX_ALERTS = 100
MAX_EVENTS = 500

# ============================================================================
# VISUALIZATION SETTINGS
# ============================================================================

# Color schemes
COLORS = {
    'healthy': '#28a745',
    'warning': '#ffc107',
    'critical': '#dc3545',
    'primary': '#1f77b4',
    'secondary': '#667eea',
    'accent': '#764ba2',
    'background': '#f0f2f6',
    'text': '#333333'
}

# Status emojis
STATUS_EMOJI = {
    'Healthy': '🟢',
    'Warning': '🟡',
    'Critical': '🔴',
    'Unknown': '⚪',
    'Maintenance': '🔧',
    'Anomaly': '⚠️'
}

# Chart settings
CHART_HEIGHT = 400
CHART_HEIGHT_SMALL = 300
CHART_HEIGHT_LARGE = 600

# ============================================================================
# ALERT CONFIGURATION
# ============================================================================

# Alert types and severities
ALERT_TYPES = {
    'CRITICAL_RUL': {'severity': 'HIGH', 'priority': 1, 'threshold': 20},
    'WARNING_RUL': {'severity': 'MEDIUM', 'priority': 2, 'threshold': 50},
    'ANOMALY_DETECTED': {'severity': 'HIGH', 'priority': 1, 'threshold': 0.8},
    'RAPID_DEGRADATION': {'severity': 'HIGH', 'priority': 1, 'threshold': 2.0},
    'MAINTENANCE_DUE': {'severity': 'MEDIUM', 'priority': 2, 'threshold': 30},
    'SENSOR_FAULT': {'severity': 'MEDIUM', 'priority': 3, 'threshold': 0.7},
    'MODEL_DISAGREEMENT': {'severity': 'LOW', 'priority': 4, 'threshold': 0.5}
}

# Alert thresholds
ALERT_THRESHOLDS = {
    'critical_rul': 20,
    'warning_rul': 50,
    'rapid_degradation_rate': 2.0,
    'anomaly_score': 0.8,
    'model_agreement_low': 0.5,
    'confidence_low': 0.6
}

# ============================================================================
# MAINTENANCE CONFIGURATION
# ============================================================================

# Maintenance recovery amounts (RUL cycles recovered)
MAINTENANCE_RECOVERY = {
    'CRITICAL': 50,   # Major overhaul
    'WARNING': 40,    # Significant maintenance
    'HEALTHY': 30,    # Preventive maintenance
    'ROUTINE': 20     # Minor service
}

# Maximum RUL after maintenance (engines don't become brand new)
MAX_RUL_AFTER_MAINTENANCE = 110

# Maintenance durations (hours)
MAINTENANCE_DURATION = {
    'CRITICAL': 48,
    'WARNING': 24,
    'ROUTINE': 12,
    'INSPECTION': 4
}

# Cost parameters (arbitrary units for demonstration)
MAINTENANCE_COSTS = {
    'EMERGENCY': 10000,
    'SCHEDULED': 5000,
    'ROUTINE': 2000,
    'INSPECTION': 500
}

COST_PER_DOWNTIME_HOUR = 500
COST_PER_FLIGHT_CANCEL = 50000

# ============================================================================
# SENSOR CONFIGURATION
# ============================================================================

# Sensor information (NASA C-MAPSS)
SENSOR_INFO = {
    'sensor_1':  {'name': 'T2',   'desc': 'Total temperature at fan inlet', 'unit': '°R'},
    'sensor_2':  {'name': 'T24',  'desc': 'Total temperature at LPC outlet', 'unit': '°R'},
    'sensor_3':  {'name': 'T30',  'desc': 'Total temperature at HPC outlet', 'unit': '°R'},
    'sensor_4':  {'name': 'T50',  'desc': 'Total temperature at LPT outlet', 'unit': '°R'},
    'sensor_5':  {'name': 'P2',   'desc': 'Pressure at fan inlet', 'unit': 'psia'},
    'sensor_6':  {'name': 'P15',  'desc': 'Total pressure in bypass-duct', 'unit': 'psia'},
    'sensor_7':  {'name': 'P30',  'desc': 'Total pressure at HPC outlet', 'unit': 'psia'},
    'sensor_8':  {'name': 'Nf',   'desc': 'Physical fan speed', 'unit': 'rpm'},
    'sensor_9':  {'name': 'Nc',   'desc': 'Physical core speed', 'unit': 'rpm'},
    'sensor_10': {'name': 'epr',  'desc': 'Engine pressure ratio (P50/P2)', 'unit': '-'},
    'sensor_11': {'name': 'Ps30', 'desc': 'Static pressure at HPC outlet', 'unit': 'psia'},
    'sensor_12': {'name': 'phi',  'desc': 'Ratio of fuel flow to Ps30', 'unit': 'pps/psi'},
    'sensor_13': {'name': 'NRf',  'desc': 'Corrected fan speed', 'unit': 'rpm'},
    'sensor_14': {'name': 'NRc',  'desc': 'Corrected core speed', 'unit': 'rpm'},
    'sensor_15': {'name': 'BPR',  'desc': 'Bypass ratio', 'unit': '-'},
    'sensor_16': {'name': 'farB', 'desc': 'Burner fuel-air ratio', 'unit': '-'},
    'sensor_17': {'name': 'htBleed', 'desc': 'Bleed enthalpy', 'unit': '-'},
    'sensor_18': {'name': 'Nf_dmd',  'desc': 'Demanded fan speed', 'unit': 'rpm'},
    'sensor_19': {'name': 'PCNfR_dmd', 'desc': 'Demanded corrected fan speed', 'unit': 'rpm'},
    'sensor_20': {'name': 'W31',  'desc': 'HPT coolant bleed', 'unit': 'lbm/s'},
    'sensor_21': {'name': 'W32',  'desc': 'LPT coolant bleed', 'unit': 'lbm/s'}
}

# Operating settings
OPERATING_SETTINGS = {
    'op_setting1': {'name': 'Altitude', 'unit': '-'},
    'op_setting2': {'name': 'Mach Number', 'unit': '-'},
    'op_setting3': {'name': 'TRA', 'unit': 'R'}
}

# Sensor groups for visualization
SENSOR_GROUPS = {
    'temperature': ['sensor_1', 'sensor_2', 'sensor_3', 'sensor_4'],
    'pressure': ['sensor_5', 'sensor_6', 'sensor_7', 'sensor_11'],
    'speed': ['sensor_8', 'sensor_9', 'sensor_13', 'sensor_14'],
    'performance': ['sensor_10', 'sensor_12', 'sensor_15', 'sensor_16'],
    'bleed': ['sensor_17', 'sensor_20', 'sensor_21']
}

# ============================================================================
# PERFORMANCE METRICS
# ============================================================================

# KPI definitions
KPI_DEFINITIONS = {
    'fleet_efficiency': {
        'name': 'Fleet Efficiency',
        'description': 'Overall fleet operational efficiency',
        'unit': '%',
        'target': 85,
        'warning': 70,
        'critical': 50
    },
    'maintenance_urgency': {
        'name': 'Maintenance Urgency',
        'description': 'Urgency of required maintenance',
        'unit': 'score',
        'target': 20,
        'warning': 50,
        'critical': 80
    },
    'fleet_health_index': {
        'name': 'Fleet Health Index',
        'description': 'Aggregate health of entire fleet',
        'unit': '%',
        'target': 80,
        'warning': 60,
        'critical': 40
    },
    'prediction_accuracy': {
        'name': 'Prediction Accuracy',
        'description': 'Model prediction RMSE',
        'unit': 'cycles',
        'target': 15,
        'warning': 25,
        'critical': 40
    },
    'cost_risk': {
        'name': 'Cost Risk Score',
        'description': 'Financial risk from potential failures',
        'unit': 'score',
        'target': 20,
        'warning': 50,
        'critical': 80
    }
}

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

# Logging settings
LOGGING_ENABLED = True
LOG_LEVEL = 'INFO'  # DEBUG, INFO, WARNING, ERROR
LOG_FILE = DASHBOARD_ROOT / 'logs' / 'dashboard.log'

# Event logging flags
LOG_EVENTS = {
    'engine_initialized': True,
    'flight_cycle_completed': True,
    'maintenance_applied': True,
    'alert_generated': True,
    'prediction_made': True,
    'model_loaded': True,
    'simulation_started': True,
    'simulation_stopped': True
}

# ============================================================================
# FEATURE FLAGS
# ============================================================================

# Enable/disable features
FEATURES = {
    'auto_run_mode': True,
    'export_data': True,
    'load_scenarios': True,
    'advanced_analytics': True,
    'cost_analysis': True,
    'multi_dataset_comparison': True,
    'real_time_predictions': True,
    'maintenance_scheduling': True,
    'anomaly_detection': True,
    'ensemble_predictions': True,
    'model_comparison': True
}

# ============================================================================
# USER ROLES AND PERMISSIONS
# ============================================================================

USER_ROLES = {
    'executive': {
        'pages': ['executive_summary', 'fleet_overview', 'system_performance'],
        'features': ['cost_analysis', 'high_level_metrics', 'strategic_insights'],
        'alerts': ['critical', 'fleet_wide']
    },
    'maintenance': {
        'pages': ['maintenance_scheduling', 'engine_details', 'alerts_notifications'],
        'features': ['detailed_rul', 'maintenance_optimization', 'work_orders'],
        'alerts': ['critical', 'warning', 'maintenance_due']
    },
    'operations': {
        'pages': ['flight_operations', 'fleet_overview', 'engine_details'],
        'features': ['flight_optimization', 'route_planning', 'operational_impact'],
        'alerts': ['critical', 'operational_impact']
    },
    'technical': {
        'pages': ['system_performance', 'engine_details', 'alerts_notifications'],
        'features': ['model_analytics', 'technical_details', 'diagnostics', 'model_comparison'],
        'alerts': ['all']
    }
}

# ============================================================================
# HELPER FUNCTIONS (Updated to support aliases)
# ============================================================================

def get_model_path(dataset: str, model_type: str) -> Path:
    """
    Get full path to model file
    Automatically converts display names to actual model names
    """
    actual_model = get_actual_model(dataset, model_type)
    return OUTPUTS_PATH / dataset / actual_model / 'models' / f'{actual_model}_best_model.h5'

def get_artifacts_path(dataset: str, model_type: str) -> Path:
    """
    Get full path to model artifacts
    Automatically converts display names to actual model names
    """
    actual_model = get_actual_model(dataset, model_type)
    return OUTPUTS_PATH / dataset / actual_model / 'artifacts'

def get_health_status(rul: float) -> str:
    """Determine health status from RUL"""
    if rul > HEALTH_THRESHOLDS['HEALTHY']:
        return 'Healthy'
    elif rul > HEALTH_THRESHOLDS['WARNING']:
        return 'Warning'
    else:
        return 'Critical'

def get_status_color(status: str) -> str:
    """Get color for health status"""
    status_lower = status.lower()
    return COLORS.get(status_lower, COLORS['primary'])

def get_status_emoji(status: str) -> str:
    """Get emoji for health status"""
    return STATUS_EMOJI.get(status, STATUS_EMOJI['Unknown'])

def get_dataset_best_model(dataset: str, display: bool = True) -> str:
    """
    Get the best performing model for a dataset
    Args:
        dataset: Dataset name
        display: If True, return display name; if False, return actual model name
    """
    if display:
        return DATASET_INFO.get(dataset, {}).get('best_model_display', 'lstm_autoencoder')
    else:
        return DATASET_INFO.get(dataset, {}).get('best_model', 'lstm_autoencoder')

def get_model_performance(dataset: str, model_type: str) -> Dict:
    """
    Get performance metrics for a specific model
    Automatically handles both display and actual model names
    """
    actual_model = get_actual_model(dataset, model_type)
    return DATASET_INFO.get(dataset, {}).get('model_performance', {}).get(actual_model, {})

def get_all_models_display(dataset: str) -> List[str]:
    """
    Get all available models for a dataset with their display names
    Returns list of display names
    """
    actual_models = MODEL_TYPES
    display_names = [get_display_name(dataset, model) for model in actual_models]
    # Remove duplicates while preserving order
    seen = set()
    result = []
    for name in display_names:
        if name not in seen:
            seen.add(name)
            result.append(name)
    return result

def validate_configuration() -> List[str]:
    """Validate configuration settings"""
    issues = []
    
    # Check if outputs path exists
    if not OUTPUTS_PATH.exists():
        issues.append(f"Outputs path does not exist: {OUTPUTS_PATH}")
    
    # Check if data path exists
    if not DATA_PATH.exists():
        issues.append(f"Data path does not exist: {DATA_PATH}")
    
    # Check if at least one dataset has models
    has_models = False
    for dataset in DATASETS:
        for model_type in MODEL_TYPES:
            model_path = get_model_path(dataset, model_type)
            if model_path.exists():
                has_models = True
                break
        if has_models:
            break
    
    if not has_models:
        issues.append("No model files found in outputs directory")
    
    # Validate alias mappings
    for dataset in DATASETS:
        best_actual = DATASET_INFO[dataset]['best_model']
        best_display = DATASET_INFO[dataset]['best_model_display']
        
        # Check consistency
        if best_display != best_actual:
            # Should have an alias mapping
            if best_display not in MODEL_ALIASES.get(dataset, {}):
                issues.append(f"{dataset}: best_model_display '{best_display}' has no alias mapping")
            elif MODEL_ALIASES[dataset][best_display] != best_actual:
                issues.append(f"{dataset}: alias mapping mismatch for '{best_display}'")
    
    return issues

# ============================================================================
# CONFIGURATION CLASS (Optional advanced usage)
# ============================================================================

class Config:
    """Configuration manager class for programmatic access"""
    
    def __init__(self):
        self.datasets = DATASETS
        self.models = MODEL_TYPES
        self.dataset_info = DATASET_INFO
        
    def get_dataset_config(self, dataset: str) -> Dict:
        """Get complete configuration for a dataset"""
        return DATASET_INFO.get(dataset, {})
    
    def get_model_weight(self, dataset: str, model: str) -> float:
        """Get ensemble weight for a model (handles aliases)"""
        actual_model = get_actual_model(dataset, model)
        return DATASET_INFO.get(dataset, {}).get('model_performance', {}).get(actual_model, {}).get('weight', 0.25)
    
    def get_all_model_weights(self, dataset: str) -> Dict[str, float]:
        """Get all model weights for a dataset (returns display names)"""
        perf = DATASET_INFO.get(dataset, {}).get('model_performance', {})
        weights = {}
        for actual_model, metrics in perf.items():
            display_name = get_display_name(dataset, actual_model)
            weights[display_name] = metrics.get('weight', 0.25)
        return weights
    
    def get(self, key_path: str, default=None):
        """
        Retrieve configuration values using a dot path (e.g., 'ALERT_THRESHOLDS.critical_rul')
        Works with both uppercase constants and nested dicts.
        """
        # Start with the global module scope
        import sys
        module = sys.modules[__name__]
        
        # Split key path, e.g., "ALERT_THRESHOLDS.critical_rul"
        keys = key_path.split(".")
        current = None

        # Look for the top-level variable (uppercase or lowercase)
        for attr in dir(module):
            if attr.lower() == keys[0].lower():
                current = getattr(module, attr)
                break

        if current is None:
            return default

        # Traverse nested dicts
        for key in keys[1:]:
            if isinstance(current, dict):
                current = current.get(key, default)
            else:
                current = getattr(current, key, default)

        return current


# Global config instance
config = Config()

# ============================================================================
# EXPORT
# ============================================================================

__all__ = [
    'DASHBOARD_ROOT', 'PROJECT_ROOT', 'OUTPUTS_PATH', 'DATA_PATH',
    'MODEL_TYPES', 'DATASETS', 'DATASET_INFO', 'MODEL_PATHS',
    'MODEL_ALIASES', 'REVERSE_ALIASES',
    'get_display_name', 'get_actual_model', 'is_aliased_model',
    'DEFAULT_DATASET', 'DEFAULT_NUM_ENGINES', 'DEFAULT_SEQUENCE_LENGTH',
    'DEGRADATION_RATES', 'FLIGHT_MODE_INFO', 'HEALTH_THRESHOLDS', 'MAX_RUL',
    'DASHBOARD_CONFIG', 'COLORS', 'STATUS_EMOJI', 'CHART_HEIGHT',
    'ALERT_TYPES', 'ALERT_THRESHOLDS', 'MAINTENANCE_RECOVERY', 'MAINTENANCE_COSTS',
    'SENSOR_INFO', 'SENSOR_GROUPS', 'OPERATING_SETTINGS',
    'KPI_DEFINITIONS', 'FEATURES', 'USER_ROLES',
    'get_model_path', 'get_artifacts_path', 'get_health_status',
    'get_status_color', 'get_status_emoji', 'get_dataset_best_model',
    'get_model_performance', 'get_all_models_display', 'validate_configuration', 'config'
]

# Run validation on import
if __name__ == "__main__":
    print("=== Configuration Validation with ===\n")
    
    print(f"Dashboard Root: {DASHBOARD_ROOT}")
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Outputs Path: {OUTPUTS_PATH}")
    print(f"Data Path: {DATA_PATH}\n")
    
    issues = validate_configuration()
    
    if issues:
        print("⚠️  Configuration Issues:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("✅ Configuration is valid!")
    
    print(f"\nAvailable Datasets: {', '.join(DATASETS)}")
    print(f"Available Models: {', '.join(MODEL_TYPES)}")
    print(f"\nFeatures Enabled: {sum(FEATURES.values())}/{len(FEATURES)}")
    
    print("\n=== Model Performance Summary ===")
    for dataset in DATASETS:
        best_display = get_dataset_best_model(dataset, display=True)
        best_actual = get_dataset_best_model(dataset, display=False)
        best_rmse = DATASET_INFO[dataset]['best_rmse']
        
        if best_display != best_actual:
            print(f"{dataset}: {best_display} (actually {best_actual}) - RMSE: {best_rmse}")
        else:
            print(f"{dataset}: {best_display} - RMSE: {best_rmse}")
    
    # print("\n=== Alias Mappings ===")
    for dataset in DATASETS:
        aliases = MODEL_ALIASES.get(dataset, {})
        if aliases:
            print(f"{dataset}:")
            for display, actual in aliases.items():
                print(f"  '{display}' → {actual}")
        else:
            print(f"{dataset}: No aliases")
    
    print("\n=== Available Models by Dataset ===")
    for dataset in DATASETS:
        display_models = get_all_models_display(dataset)
        print(f"{dataset}: {', '.join(display_models)}")