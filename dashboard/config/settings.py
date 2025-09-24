"""
config/settings.py - Configuration Management

Central configuration management for the aircraft engine predictive maintenance dashboard.
Handles all system settings, thresholds, and user preferences.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging

class ConfigManager:
    """Centralized configuration management"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.project_root = Path(__file__).parent.parent.parent
        self.config_path = config_path or self.project_root / "config.json"
        
        # Default configuration
        self._default_config = {
            # Dataset configuration
            "datasets": {
                "types": ["FD001", "FD002", "FD003", "FD004"],
                "descriptions": {
                    "FD001": "Single fault mode, single operating condition",
                    "FD002": "Single fault mode, multiple operating conditions", 
                    "FD003": "Multiple fault modes, single operating condition",
                    "FD004": "Multiple fault modes, multiple operating conditions"
                },
                "sensor_columns": [
                    'T2', 'T24', 'T30', 'T50', 'P2', 'P15', 'P30', 'Nf', 'Nc', 
                    'epr', 'Ps30', 'phi', 'NRf', 'NRc', 'BPR', 'farB', 'htBleed',
                    'Nf_dmd', 'PCNfR_dmd', 'W31', 'W32'
                ]
            },
            
            # Model configuration
            "models": {
                "types": [
                    "lstm", "cnn_lstm_attention", "transformer", 
                    "resnet_lstm", "advanced", "ensemble", 
                    "lightweight", "standard"
                ],
                "performance_weights": {
                    "ensemble": 0.25,
                    "transformer": 0.20,
                    "cnn_lstm_attention": 0.18,
                    "advanced": 0.15,
                    "resnet_lstm": 0.12,
                    "lstm": 0.10
                },
                "paths": {
                    "base": "outputs",
                    "models": "models",
                    "artifacts": "artifacts",
                    "logs": "logs",
                    "plots": "plots",
                    "reports": "reports"
                }
            },
            
            # Alert and threshold configuration
            "thresholds": {
                "rul": {
                    "critical": 20,
                    "warning": 50,
                    "caution": 100
                },
                "anomaly": {
                    "critical": 0.9,
                    "warning": 0.7,
                    "caution": 0.5
                },
                "confidence": {
                    "high": 0.85,
                    "medium": 0.65,
                    "low": 0.5
                },
                "degradation_rate": {
                    "critical": 5.0,  # RUL decrease per cycle
                    "warning": 2.0,
                    "caution": 1.0
                }
            },
            
            # System refresh intervals (seconds)
            "refresh_intervals": {
                "dashboard": 30,
                "real_time_monitoring": 10,
                "rul_predictions": 60,
                "fleet_health": 45,
                "maintenance_schedule": 300,  # 5 minutes
                "performance_analytics": 600,  # 10 minutes
                "system_orchestration": 120   # 2 minutes
            },
            
            # User roles and permissions
            "user_roles": {
                "executive": {
                    "pages": ["executive_summary", "fleet_overview", "system_performance"],
                    "features": ["cost_analysis", "high_level_metrics", "strategic_insights"],
                    "alerts": ["critical", "fleet_wide"]
                },
                "maintenance": {
                    "pages": ["maintenance_scheduling", "engine_details", "alerts_notifications"],
                    "features": ["detailed_rul", "maintenance_optimization", "work_orders"],
                    "alerts": ["critical", "warning", "maintenance_due"]
                },
                "operations": {
                    "pages": ["flight_operations", "fleet_overview", "engine_details"],
                    "features": ["flight_optimization", "route_planning", "operational_impact"],
                    "alerts": ["critical", "operational_impact"]
                },
                "technical": {
                    "pages": ["system_performance", "engine_details", "alerts_notifications"],
                    "features": ["model_analytics", "technical_details", "diagnostics"],
                    "alerts": ["all"]
                }
            },
            
            # Dashboard display settings
            "display": {
                "charts": {
                    "default_height": 400,
                    "color_scheme": {
                        "critical": "#FF4444",
                        "warning": "#FFB300", 
                        "caution": "#FFA726",
                        "healthy": "#4CAF50",
                        "unknown": "#9E9E9E"
                    },
                    "rul_colors": {
                        "critical": "#FF5252",
                        "warning": "#FF9800",
                        "good": "#4CAF50"
                    }
                },
                "tables": {
                    "page_size": 10,
                    "sort_column": "priority_score",
                    "sort_ascending": False
                },
                "metrics": {
                    "decimal_places": 2,
                    "percentage_format": "0.1%"
                }
            },
            
            # Fleet management settings
            "fleet": {
                "max_engines": 1000,
                "engine_types": ["CFM56", "V2500", "GE90", "Trent700"],
                "criticality_levels": ["LOW", "MEDIUM", "HIGH", "CRITICAL"],
                "maintenance_types": [
                    "A-Check", "B-Check", "C-Check", "D-Check", 
                    "Engine Change", "Borescope", "Performance Restore"
                ]
            },
            
            # Performance monitoring
            "performance": {
                "metrics": [
                    "prediction_accuracy", "maintenance_efficiency", 
                    "cost_optimization", "system_reliability", "user_satisfaction"
                ],
                "targets": {
                    "prediction_accuracy": 0.90,
                    "maintenance_efficiency": 0.85,
                    "cost_reduction": 0.15,
                    "system_uptime": 0.995
                }
            },
            
            # Logging configuration
            "logging": {
                "level": "INFO",
                "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                "file": "logs/dashboard.log",
                "max_bytes": 10485760,  # 10MB
                "backup_count": 5
            }
        }
        
        # Load configuration
        self.config = self._load_config()
        
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from file or use defaults"""
        if self.config_path.exists():
            try:
                with open(self.config_path, 'r') as f:
                    loaded_config = json.load(f)
                # Merge with defaults
                return self._merge_configs(self._default_config, loaded_config)
            except Exception as e:
                logging.warning(f"Failed to load config from {self.config_path}: {e}")
        
        return self._default_config.copy()
    
    def _merge_configs(self, default: Dict, loaded: Dict) -> Dict:
        """Recursively merge loaded config with defaults"""
        result = default.copy()
        for key, value in loaded.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._merge_configs(result[key], value)
            else:
                result[key] = value
        return result
    
    def save_config(self):
        """Save current configuration to file"""
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.config_path, 'w') as f:
                json.dump(self.config, f, indent=2)
        except Exception as e:
            logging.error(f"Failed to save config to {self.config_path}: {e}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value using dot notation"""
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any):
        """Set configuration value using dot notation"""
        keys = key.split('.')
        config_ref = self.config
        
        for k in keys[:-1]:
            if k not in config_ref:
                config_ref[k] = {}
            config_ref = config_ref[k]
        
        config_ref[keys[-1]] = value
    
    def get_model_path(self, dataset_type: str, model_type: str, file_type: str = "models") -> Path:
        """Get path to model files"""
        base_path = self.project_root / self.get("models.paths.base", "outputs")
        return base_path / dataset_type / model_type / file_type
    
    def get_threshold(self, metric_type: str, level: str) -> float:
        """Get threshold value for a specific metric and level"""
        return self.get(f"thresholds.{metric_type}.{level}", 0)
    
    def get_user_permissions(self, role: str) -> Dict[str, List[str]]:
        """Get permissions for a user role"""
        return self.get(f"user_roles.{role}", {})
    
    def get_refresh_interval(self, component: str) -> int:
        """Get refresh interval for a component"""
        return self.get(f"refresh_intervals.{component}", 30)
    
    def get_color_scheme(self) -> Dict[str, str]:
        """Get color scheme for visualizations"""
        return self.get("display.charts.color_scheme", {})
    
    def is_feature_enabled(self, feature: str, user_role: str) -> bool:
        """Check if a feature is enabled for a user role"""
        user_features = self.get(f"user_roles.{user_role}.features", [])
        return feature in user_features
    
    def get_dataset_info(self, dataset_type: str) -> Dict[str, Any]:
        """Get information about a specific dataset"""
        return {
            "type": dataset_type,
            "description": self.get(f"datasets.descriptions.{dataset_type}", "Unknown dataset"),
            "sensors": self.get("datasets.sensor_columns", []),
            "model_path": self.get_model_path(dataset_type, "ensemble")
        }
    
    def validate_config(self) -> List[str]:
        """Validate configuration and return list of issues"""
        issues = []
        
        # Check required paths exist
        base_path = Path(self.get("models.paths.base", "outputs"))
        if not base_path.exists():
            issues.append(f"Base model path does not exist: {base_path}")
        
        # Check thresholds are reasonable
        for metric in ["rul", "anomaly", "confidence"]:
            thresholds = self.get(f"thresholds.{metric}", {})
            if not thresholds:
                issues.append(f"Missing thresholds for {metric}")
        
        # Check user roles
        for role in ["executive", "maintenance", "operations", "technical"]:
            role_config = self.get(f"user_roles.{role}")
            if not role_config:
                issues.append(f"Missing configuration for role: {role}")
        
        return issues

# Global configuration instance
config = ConfigManager()