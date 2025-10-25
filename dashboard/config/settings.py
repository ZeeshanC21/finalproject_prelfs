# """
# config/settings.py - Configuration Management

# Central configuration management for the aircraft engine predictive maintenance dashboard.
# Handles all system settings, thresholds, and user preferences.
# """

# import os
# import json
# from pathlib import Path
# from typing import Dict, List, Any, Optional
# import logging

# class ConfigManager:
#     """Centralized configuration management"""
    
#     def __init__(self, config_path: Optional[str] = None):
#         self.project_root = Path(__file__).parent.parent.parent
#         self.config_path = config_path or self.project_root / "config.json"
        
#         # Default configuration
#         self._default_config = {
#             # Dataset configuration
#             "datasets": {
#                 "types": ["FD001", "FD002", "FD003", "FD004"],
#                 "descriptions": {
#                     "FD001": "Single fault mode, single operating condition",
#                     "FD002": "Single fault mode, multiple operating conditions", 
#                     "FD003": "Multiple fault modes, single operating condition",
#                     "FD004": "Multiple fault modes, multiple operating conditions"
#                 },
#                 "sensor_columns": [
#                     'T2', 'T24', 'T30', 'T50', 'P2', 'P15', 'P30', 'Nf', 'Nc', 
#                     'epr', 'Ps30', 'phi', 'NRf', 'NRc', 'BPR', 'farB', 'htBleed',
#                     'Nf_dmd', 'PCNfR_dmd', 'W31', 'W32'
#                 ]
#             },
            
#             # Model configuration
#             "models": {
#                 "types": [
#                     "lstm", "cnn_lstm_attention", "transformer", 
#                     "resnet_lstm", "advanced", "ensemble", 
#                     "lightweight", "standard"
#                 ],
#                 "performance_weights": {
#                     "ensemble": 0.25,
#                     "transformer": 0.20,
#                     "cnn_lstm_attention": 0.18,
#                     "advanced": 0.15,
#                     "resnet_lstm": 0.12,
#                     "lstm": 0.10
#                 },
#                 "paths": {
#                     "base": "outputs",
#                     "models": "models",
#                     "artifacts": "artifacts",
#                     "logs": "logs",
#                     "plots": "plots",
#                     "reports": "reports"
#                 }
#             },
            
#             # Alert and threshold configuration
#             "thresholds": {
#                 "rul": {
#                     "critical": 20,
#                     "warning": 50,
#                     "caution": 100
#                 },
#                 "anomaly": {
#                     "critical": 0.9,
#                     "warning": 0.7,
#                     "caution": 0.5
#                 },
#                 "confidence": {
#                     "high": 0.85,
#                     "medium": 0.65,
#                     "low": 0.5
#                 },
#                 "degradation_rate": {
#                     "critical": 5.0,  # RUL decrease per cycle
#                     "warning": 2.0,
#                     "caution": 1.0
#                 }
#             },
            
#             # System refresh intervals (seconds)
#             "refresh_intervals": {
#                 "dashboard": 30,
#                 "real_time_monitoring": 10,
#                 "rul_predictions": 60,
#                 "fleet_health": 45,
#                 "maintenance_schedule": 300,  # 5 minutes
#                 "performance_analytics": 600,  # 10 minutes
#                 "system_orchestration": 120   # 2 minutes
#             },
            
#             # User roles and permissions
#             "user_roles": {
#                 "executive": {
#                     "pages": ["executive_summary", "fleet_overview", "system_performance"],
#                     "features": ["cost_analysis", "high_level_metrics", "strategic_insights"],
#                     "alerts": ["critical", "fleet_wide"]
#                 },
#                 "maintenance": {
#                     "pages": ["maintenance_scheduling", "engine_details", "alerts_notifications"],
#                     "features": ["detailed_rul", "maintenance_optimization", "work_orders"],
#                     "alerts": ["critical", "warning", "maintenance_due"]
#                 },
#                 "operations": {
#                     "pages": ["flight_operations", "fleet_overview", "engine_details"],
#                     "features": ["flight_optimization", "route_planning", "operational_impact"],
#                     "alerts": ["critical", "operational_impact"]
#                 },
#                 "technical": {
#                     "pages": ["system_performance", "engine_details", "alerts_notifications"],
#                     "features": ["model_analytics", "technical_details", "diagnostics"],
#                     "alerts": ["all"]
#                 }
#             },
            
#             # Dashboard display settings
#             "display": {
#                 "charts": {
#                     "default_height": 400,
#                     "color_scheme": {
#                         "critical": "#FF4444",
#                         "warning": "#FFB300", 
#                         "caution": "#FFA726",
#                         "healthy": "#4CAF50",
#                         "unknown": "#9E9E9E"
#                     },
#                     "rul_colors": {
#                         "critical": "#FF5252",
#                         "warning": "#FF9800",
#                         "good": "#4CAF50"
#                     }
#                 },
#                 "tables": {
#                     "page_size": 10,
#                     "sort_column": "priority_score",
#                     "sort_ascending": False
#                 },
#                 "metrics": {
#                     "decimal_places": 2,
#                     "percentage_format": "0.1%"
#                 }
#             },
            
#             # Fleet management settings
#             "fleet": {
#                 "max_engines": 1000,
#                 "engine_types": ["CFM56", "V2500", "GE90", "Trent700"],
#                 "criticality_levels": ["LOW", "MEDIUM", "HIGH", "CRITICAL"],
#                 "maintenance_types": [
#                     "A-Check", "B-Check", "C-Check", "D-Check", 
#                     "Engine Change", "Borescope", "Performance Restore"
#                 ]
#             },
            
#             # Performance monitoring
#             "performance": {
#                 "metrics": [
#                     "prediction_accuracy", "maintenance_efficiency", 
#                     "cost_optimization", "system_reliability", "user_satisfaction"
#                 ],
#                 "targets": {
#                     "prediction_accuracy": 0.90,
#                     "maintenance_efficiency": 0.85,
#                     "cost_reduction": 0.15,
#                     "system_uptime": 0.995
#                 }
#             },
            
#             # Logging configuration
#             "logging": {
#                 "level": "INFO",
#                 "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
#                 "file": "logs/dashboard.log",
#                 "max_bytes": 10485760,  # 10MB
#                 "backup_count": 5
#             }
#         }
        
#         # Load configuration
#         self.config = self._load_config()
        
#     def _load_config(self) -> Dict[str, Any]:
#         """Load configuration from file or use defaults"""
#         if self.config_path.exists():
#             try:
#                 with open(self.config_path, 'r') as f:
#                     loaded_config = json.load(f)
#                 # Merge with defaults
#                 return self._merge_configs(self._default_config, loaded_config)
#             except Exception as e:
#                 logging.warning(f"Failed to load config from {self.config_path}: {e}")
        
#         return self._default_config.copy()
    
#     def _merge_configs(self, default: Dict, loaded: Dict) -> Dict:
#         """Recursively merge loaded config with defaults"""
#         result = default.copy()
#         for key, value in loaded.items():
#             if key in result and isinstance(result[key], dict) and isinstance(value, dict):
#                 result[key] = self._merge_configs(result[key], value)
#             else:
#                 result[key] = value
#         return result
    
#     def save_config(self):
#         """Save current configuration to file"""
#         try:
#             self.config_path.parent.mkdir(parents=True, exist_ok=True)
#             with open(self.config_path, 'w') as f:
#                 json.dump(self.config, f, indent=2)
#         except Exception as e:
#             logging.error(f"Failed to save config to {self.config_path}: {e}")
    
#     def get(self, key: str, default: Any = None) -> Any:
#         """Get configuration value using dot notation"""
#         keys = key.split('.')
#         value = self.config
        
#         try:
#             for k in keys:
#                 value = value[k]
#             return value
#         except (KeyError, TypeError):
#             return default
    
#     def set(self, key: str, value: Any):
#         """Set configuration value using dot notation"""
#         keys = key.split('.')
#         config_ref = self.config
        
#         for k in keys[:-1]:
#             if k not in config_ref:
#                 config_ref[k] = {}
#             config_ref = config_ref[k]
        
#         config_ref[keys[-1]] = value
    
#     def get_model_path(self, dataset_type: str, model_type: str, file_type: str = "models") -> Path:
#         """Get path to model files"""
#         base_path = self.project_root / self.get("models.paths.base", "outputs")
#         return base_path / dataset_type / model_type / file_type
    
#     def get_threshold(self, metric_type: str, level: str) -> float:
#         """Get threshold value for a specific metric and level"""
#         return self.get(f"thresholds.{metric_type}.{level}", 0)
    
#     def get_user_permissions(self, role: str) -> Dict[str, List[str]]:
#         """Get permissions for a user role"""
#         return self.get(f"user_roles.{role}", {})
    
#     def get_refresh_interval(self, component: str) -> int:
#         """Get refresh interval for a component"""
#         return self.get(f"refresh_intervals.{component}", 30)
    
#     def get_color_scheme(self) -> Dict[str, str]:
#         """Get color scheme for visualizations"""
#         return self.get("display.charts.color_scheme", {})
    
#     def is_feature_enabled(self, feature: str, user_role: str) -> bool:
#         """Check if a feature is enabled for a user role"""
#         user_features = self.get(f"user_roles.{user_role}.features", [])
#         return feature in user_features
    
#     def get_dataset_info(self, dataset_type: str) -> Dict[str, Any]:
#         """Get information about a specific dataset"""
#         return {
#             "type": dataset_type,
#             "description": self.get(f"datasets.descriptions.{dataset_type}", "Unknown dataset"),
#             "sensors": self.get("datasets.sensor_columns", []),
#             "model_path": self.get_model_path(dataset_type, "ensemble")
#         }
    
#     def validate_config(self) -> List[str]:
#         """Validate configuration and return list of issues"""
#         issues = []
        
#         # Check required paths exist
#         base_path = Path(self.get("models.paths.base", "outputs"))
#         if not base_path.exists():
#             issues.append(f"Base model path does not exist: {base_path}")
        
#         # Check thresholds are reasonable
#         for metric in ["rul", "anomaly", "confidence"]:
#             thresholds = self.get(f"thresholds.{metric}", {})
#             if not thresholds:
#                 issues.append(f"Missing thresholds for {metric}")
        
#         # Check user roles
#         for role in ["executive", "maintenance", "operations", "technical"]:
#             role_config = self.get(f"user_roles.{role}")
#             if not role_config:
#                 issues.append(f"Missing configuration for role: {role}")
        
#         return issues

# # Global configuration instance
# config = ConfigManager()

"""
Dashboard Configuration Settings
Centralized configuration for the entire dashboard system
"""

import os
from pathlib import Path

# ============================================================================
# PATH CONFIGURATION
# ============================================================================

# Get dashboard root directory
DASHBOARD_ROOT = Path(__file__).parent.parent
PROJECT_ROOT = DASHBOARD_ROOT.parent

# Model outputs path (adjust if your outputs folder is elsewhere)
OUTPUTS_PATH = os.path.join(PROJECT_ROOT, "outputs")
# Alternative if outputs is in dashboard folder: OUTPUTS_PATH = os.path.join(DASHBOARD_ROOT, "outputs")

# Data paths
DATA_PATH = os.path.join(PROJECT_ROOT, "data")

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

# Available model architectures
MODEL_TYPES = [
    'lstm_autoencoder',
    'gru_lstm',
    'multi_branch',
    'resnet_lstm'
]

# Dataset types
DATASETS = ['FD001', 'FD002', 'FD003', 'FD004']

# Dataset characteristics
DATASET_INFO = {
    'FD001': {
        'name': 'FD001',
        'conditions': 1,
        'condition_desc': 'Sea Level',
        'faults': 1,
        'fault_types': ['HPC Degradation'],
        'train_trajectories': 100,
        'test_trajectories': 100,
        'best_model': 'lstm_autoencoder',
        'best_rmse': 13.731
    },
    'FD002': {
        'name': 'FD002',
        'conditions': 6,
        'condition_desc': 'Multiple',
        'faults': 1,
        'fault_types': ['HPC Degradation'],
        'train_trajectories': 260,
        'test_trajectories': 259,
        'best_model': 'resnet_lstm',
        'best_rmse': 23.722
    },
    'FD003': {
        'name': 'FD003',
        'conditions': 1,
        'condition_desc': 'Sea Level',
        'faults': 2,
        'fault_types': ['HPC Degradation', 'Fan Degradation'],
        'train_trajectories': 100,
        'test_trajectories': 100,
        'best_model': 'gru_lstm',
        'best_rmse': 15.030
    },
    'FD004': {
        'name': 'FD004',
        'conditions': 6,
        'condition_desc': 'Multiple',
        'faults': 2,
        'fault_types': ['HPC Degradation', 'Fan Degradation'],
        'train_trajectories': 248,
        'test_trajectories': 249,
        'best_model': 'gru_lstm',
        'best_rmse': 22.261
    }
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

# Flight modes and degradation rates
DEGRADATION_RATES = {
    'NORMAL': 0.5,
    'HIGH_STRESS': 1.5,
    'EMERGENCY': 3.0,
    'IDLE': 0.1,
    'MAINTENANCE': -5.0  # Recovery
}

# Health status thresholds
HEALTH_THRESHOLDS = {
    'HEALTHY': 80,      # RUL > 80
    'WARNING': 30,      # 30 < RUL <= 80
    'CRITICAL': 0       # RUL <= 30
}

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
    'accent': '#764ba2'
}

# Status emojis
STATUS_EMOJI = {
    'Healthy': '🟢',
    'Warning': '🟡',
    'Critical': '🔴',
    'Unknown': '⚪'
}

# Chart settings
CHART_HEIGHT = 400
CHART_HEIGHT_SMALL = 300

# ============================================================================
# ALERT CONFIGURATION
# ============================================================================

# Alert types and severities
ALERT_TYPES = {
    'CRITICAL_RUL': {'severity': 'HIGH', 'priority': 1},
    'WARNING_RUL': {'severity': 'MEDIUM', 'priority': 2},
    'ANOMALY_DETECTED': {'severity': 'HIGH', 'priority': 1},
    'RAPID_DEGRADATION': {'severity': 'HIGH', 'priority': 1},
    'MAINTENANCE_DUE': {'severity': 'MEDIUM', 'priority': 2},
    'SENSOR_FAULT': {'severity': 'MEDIUM', 'priority': 3}
}

# Alert thresholds
ALERT_THRESHOLDS = {
    'critical_rul': 30,
    'warning_rul': 80,
    'rapid_degradation_rate': 2.0,
    'anomaly_score': 0.8
}

# ============================================================================
# MAINTENANCE CONFIGURATION
# ============================================================================

# Maintenance parameters
MAINTENANCE_RECOVERY = 30  # RUL recovery amount
MAINTENANCE_DURATION_CRITICAL = 48  # hours
MAINTENANCE_DURATION_WARNING = 24   # hours
MAINTENANCE_DURATION_ROUTINE = 12   # hours

# Cost parameters (arbitrary units)
COST_EMERGENCY_MAINTENANCE = 10000
COST_SCHEDULED_MAINTENANCE = 5000
COST_ROUTINE_MAINTENANCE = 2000
COST_PER_DOWNTIME_HOUR = 500

# ============================================================================
# SENSOR CONFIGURATION
# ============================================================================

# Sensor information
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
    'sensor_10': {'name': 'epr',  'desc': 'Engine pressure ratio', 'unit': '-'},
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
LOG_FILE = os.path.join(DASHBOARD_ROOT, 'logs', 'dashboard.log')

# Event logging
LOG_EVENTS = {
    'engine_initialized': True,
    'flight_cycle_completed': True,
    'maintenance_applied': True,
    'alert_generated': True,
    'prediction_made': True,
    'model_loaded': True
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
    'maintenance_scheduling': True
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_model_path(dataset: str, model_type: str) -> str:
    """Get full path to model file"""
    return os.path.join(
        OUTPUTS_PATH,
        dataset,
        model_type,
        'models',
        f'{model_type}_best_model.h5'
    )

def get_artifacts_path(dataset: str, model_type: str) -> str:
    """Get full path to model artifacts"""
    return os.path.join(
        OUTPUTS_PATH,
        dataset,
        model_type,
        'artifacts'
    )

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

# ============================================================================
# VALIDATION
# ============================================================================

def validate_configuration():
    """Validate configuration settings"""
    issues = []
    
    # Check if outputs path exists
    if not os.path.exists(OUTPUTS_PATH):
        issues.append(f"Outputs path does not exist: {OUTPUTS_PATH}")
    
    # Check if at least one dataset has models
    has_models = False
    for dataset in DATASETS:
        for model_type in MODEL_TYPES:
            model_path = get_model_path(dataset, model_type)
            if os.path.exists(model_path):
                has_models = True
                break
        if has_models:
            break
    
    if not has_models:
        issues.append("No model files found in outputs directory")
    
    return issues

# ============================================================================
# EXPORT
# ============================================================================

__all__ = [
    'DASHBOARD_ROOT',
    'PROJECT_ROOT',
    'OUTPUTS_PATH',
    'DATA_PATH',
    'MODEL_TYPES',
    'DATASETS',
    'DATASET_INFO',
    'DEFAULT_DATASET',
    'DEFAULT_NUM_ENGINES',
    'DEFAULT_SEQUENCE_LENGTH',
    'DEGRADATION_RATES',
    'HEALTH_THRESHOLDS',
    'DASHBOARD_CONFIG',
    'COLORS',
    'STATUS_EMOJI',
    'ALERT_TYPES',
    'ALERT_THRESHOLDS',
    'SENSOR_INFO',
    'SENSOR_GROUPS',
    'KPI_DEFINITIONS',
    'FEATURES',
    'get_model_path',
    'get_artifacts_path',
    'get_health_status',
    'get_status_color',
    'get_status_emoji',
    'validate_configuration'
]


# Run validation on import
if __name__ == "__main__":
    print("=== Configuration Validation ===\n")
    
    print(f"Dashboard Root: {DASHBOARD_ROOT}")
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Outputs Path: {OUTPUTS_PATH}")
    print(f"Data Path: {DATA_PATH}\n")
    
    issues = validate_configuration()
    
    if issues:
        print("⚠️ Configuration Issues:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("✅ Configuration is valid!")
    
    print(f"\nAvailable Datasets: {', '.join(DATASETS)}")
    print(f"Available Models: {', '.join(MODEL_TYPES)}")
    print(f"\nFeatures Enabled: {sum(FEATURES.values())}/{len(FEATURES)}")