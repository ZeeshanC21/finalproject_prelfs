"""
Configuration Management Module

This module handles all configuration parameters and constants
used throughout the predictive maintenance system.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import os


@dataclass
class DataConfig:
    """Configuration for data loading and preprocessing"""
    data_path: str = 'data'
    dataset: str = 'FD001'  # Options: FD001, FD002, FD003, FD004
    sequence_length: int = 50
    overlap_ratio: float = 0.5
    max_rul: int = 130
    variance_threshold: float = 0.01
    validation_split: float = 0.2


@dataclass
class ModelConfig:
    """Configuration for model architecture and training"""
    architecture: str = 'advanced'  # Options: advanced, standard, lightweight, lstm
    learning_rate: float = 0.001
    batch_size: int = 64
    epochs: int = 100
    loss_type: str = 'asymmetric'  # Options: mse, mae, asymmetric, nasa_scoring
    optimizer: str = 'adam'  # Options: adam, rmsprop, sgd
    
    # Loss function parameters
    loss_params: Optional[Dict] = None
    
    def __post_init__(self):
        if self.loss_params is None:
            self.loss_params = self.get_default_loss_params()
    
    def get_default_loss_params(self) -> Dict:
        """Get default parameters for loss functions"""
        defaults = {
            'asymmetric': {'late_penalty': 10.0, 'early_penalty': 1.0},
            'nasa_scoring': {'s1': 10.0, 's2': 13.0},
            'quantile': {'quantile': 0.5},
            'focal_mse': {'alpha': 2.0, 'gamma': 2.0}
        }
        return defaults.get(self.loss_type, {})


@dataclass
class TrainingConfig:
    """Configuration for training process"""
    early_stopping_patience: int = 20
    lr_reduction_patience: int = 10
    lr_reduction_factor: float = 0.5
    min_learning_rate: float = 1e-7
    monitor_metric: str = 'val_loss'
    save_best_only: bool = True
    verbose: int = 1


@dataclass
class FleetConfig:
    """Configuration for fleet optimization"""
    maintenance_threshold: int = 50
    maintenance_duration_days: int = 3
    cost_per_maintenance_day: float = 50000.0  # INR
    confidence_method: str = 'monte_carlo'  # Options: monte_carlo, ensemble
    n_confidence_samples: int = 10


@dataclass
class OutputConfig:
    """Configuration for outputs and visualization"""
    output_dir: str = 'outputs'
    save_plots: bool = True
    plot_format: str = 'png'
    plot_dpi: int = 300
    generate_reports: bool = True


class SystemConfig:
    """Main configuration class that combines all configurations"""
    
    def __init__(self, config_file: Optional[str] = None):
        """
        Initialize system configuration
        
        Args:
            config_file: Optional path to configuration file
        """
        # Initialize default configurations
        self.data = DataConfig()
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.fleet = FleetConfig()
        self.output = OutputConfig()
        
        # Load from file if provided
        if config_file and os.path.exists(config_file):
            self.load_from_file(config_file)
        
        # Override with environment variables
        self.load_from_environment()
    
    def load_from_file(self, config_file: str):
        """Load configuration from JSON/YAML file"""
        import json
        
        try:
            with open(config_file, 'r') as f:
                config_dict = json.load(f)
            
            # Update configurations
            for section, values in config_dict.items():
                if hasattr(self, section):
                    config_obj = getattr(self, section)
                    for key, value in values.items():
                        if hasattr(config_obj, key):
                            setattr(config_obj, key, value)
            
            print(f"✅ Configuration loaded from {config_file}")
        
        except Exception as e:
            print(f"⚠️ Warning: Could not load config file {config_file}: {str(e)}")
    
    def load_from_environment(self):
        """Load configuration from environment variables"""
        env_mappings = {
            'PM_DATA_PATH': ('data', 'data_path'),
            'PM_DATASET': ('data', 'dataset'),
            'PM_ARCHITECTURE': ('model', 'architecture'),
            'PM_EPOCHS': ('model', 'epochs'),
            'PM_BATCH_SIZE': ('model', 'batch_size'),
            'PM_LEARNING_RATE': ('model', 'learning_rate'),
            'PM_OUTPUT_DIR': ('output', 'output_dir')
        }
        
        for env_var, (section, attr) in env_mappings.items():
            if env_var in os.environ:
                config_obj = getattr(self, section)
                value = os.environ[env_var]
                
                # Convert to appropriate type
                if hasattr(config_obj, attr):
                    current_value = getattr(config_obj, attr)
                    if isinstance(current_value, int):
                        value = int(value)
                    elif isinstance(current_value, float):
                        value = float(value)
                    elif isinstance(current_value, bool):
                        value = value.lower() in ('true', '1', 'yes', 'on')
                
                setattr(config_obj, attr, value)
    
    def save_to_file(self, config_file: str):
        """Save current configuration to file"""
        import json
        
        config_dict = {
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'training': self.training.__dict__,
            'fleet': self.fleet.__dict__,
            'output': self.output.__dict__
        }
        
        try:
            os.makedirs(os.path.dirname(config_file), exist_ok=True)
            with open(config_file, 'w') as f:
                json.dump(config_dict, f, indent=2)
            
            print(f"✅ Configuration saved to {config_file}")
        
        except Exception as e:
            print(f"❌ Error saving config file: {str(e)}")
    
    def validate(self) -> List[str]:
        """
        Validate configuration parameters
        
        Returns:
            List of validation errors (empty if all valid)
        """
        errors = []
        
        # Validate data config
        if not os.path.exists(self.data.data_path):
            errors.append(f"Data path does not exist: {self.data.data_path}")
        
        if self.data.dataset not in ['FD001', 'FD002', 'FD003', 'FD004']:
            errors.append(f"Invalid dataset: {self.data.dataset}")
        
        if self.data.sequence_length <= 0:
            errors.append("Sequence length must be positive")
        
        if not 0 <= self.data.overlap_ratio < 1:
            errors.append("Overlap ratio must be between 0 and 1")
        
        # Validate model config
        valid_architectures = ['advanced', 'standard', 'lightweight', 'lstm']
        if self.model.architecture not in valid_architectures:
            errors.append(f"Invalid architecture: {self.model.architecture}")
        
        if self.model.learning_rate <= 0:
            errors.append("Learning rate must be positive")
        
        if self.model.batch_size <= 0:
            errors.append("Batch size must be positive")
        
        if self.model.epochs <= 0:
            errors.append("Epochs must be positive")
        
        # Validate training config
        if self.training.early_stopping_patience <= 0:
            errors.append("Early stopping patience must be positive")
        
        # Validate fleet config
        if self.fleet.maintenance_threshold <= 0:
            errors.append("Maintenance threshold must be positive")
        
        if self.fleet.cost_per_maintenance_day < 0:
            errors.append("Maintenance cost cannot be negative")
        
        return errors
    
    def get_summary(self) -> str:
        """Get a formatted summary of all configurations"""
        summary = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                            SYSTEM CONFIGURATION                              ║
╠══════════════════════════════════════════════════════════════════════════════╣

📊 DATA CONFIGURATION
   • Dataset: {self.data.dataset}
   • Data Path: {self.data.data_path}
   • Sequence Length: {self.data.sequence_length}
   • Overlap Ratio: {self.data.overlap_ratio}
   • Max RUL: {self.data.max_rul}

🤖 MODEL CONFIGURATION
   • Architecture: {self.model.architecture}
   • Learning Rate: {self.model.learning_rate}
   • Batch Size: {self.model.batch_size}
   • Epochs: {self.model.epochs}
   • Loss Type: {self.model.loss_type}
   • Optimizer: {self.model.optimizer}

🏋️ TRAINING CONFIGURATION
   • Early Stopping Patience: {self.training.early_stopping_patience}
   • LR Reduction Patience: {self.training.lr_reduction_patience}
   • Monitor Metric: {self.training.monitor_metric}

🏭 FLEET CONFIGURATION
   • Maintenance Threshold: {self.fleet.maintenance_threshold} cycles
   • Maintenance Duration: {self.fleet.maintenance_duration_days} days
   • Cost per Day: ₹{self.fleet.cost_per_maintenance_day:,.0f}

📁 OUTPUT CONFIGURATION
   • Output Directory: {self.output.output_dir}
   • Save Plots: {self.output.save_plots}
   • Generate Reports: {self.output.generate_reports}

╚══════════════════════════════════════════════════════════════════════════════╝
        """
        return summary


# Pre-defined configuration presets
class ConfigPresets:
    """Pre-defined configuration presets for different use cases"""
    
    @staticmethod
    def development() -> SystemConfig:
        """Configuration optimized for development and testing"""
        config = SystemConfig()
        config.model.epochs = 10  # Fast training
        config.model.batch_size = 32
        config.data.sequence_length = 30
        config.output.save_plots = True
        return config
    
    @staticmethod
    def production() -> SystemConfig:
        """Configuration optimized for production deployment"""
        config = SystemConfig()
        config.model.epochs = 200
        config.model.batch_size = 64
        config.model.architecture = 'advanced'
        config.training.early_stopping_patience = 30
        config.output.plot_dpi = 300
        return config
    
    @staticmethod
    def lightweight() -> SystemConfig:
        """Configuration for resource-constrained environments"""
        config = SystemConfig()
        config.model.architecture = 'lightweight'
        config.model.batch_size = 32
        config.model.epochs = 50
        config.data.sequence_length = 30
        return config
    
    @staticmethod
    def research() -> SystemConfig:
        """Configuration for research and experimentation"""
        config = SystemConfig()
        config.model.epochs = 300
        config.model.architecture = 'advanced'
        config.training.early_stopping_patience = 50
        config.output.save_plots = True
        config.output.generate_reports = True
        return config


# Global configuration instance
_global_config = None

def get_config() -> SystemConfig:
    """Get the global configuration instance"""
    global _global_config
    if _global_config is None:
        _global_config = SystemConfig()
    return _global_config

def set_config(config: SystemConfig):
    """Set the global configuration instance"""
    global _global_config
    _global_config = config