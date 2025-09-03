"""
Predictive Maintenance System

A modular deep learning system for Remaining Useful Life (RUL) prediction
and fleet optimization in turbofan engines.
"""

__version__ = "1.0.0"
__author__ = "Predictive Maintenance Team"

# Import main components
from .data.loader import CMAPSSDataLoader
from .data.preprocessor import CMAPSSPreprocessor
from .models.architectures import ModelBuilder
from .models.training import ModelTrainer
from .optimization.fleet_manager import FleetOptimizationSystem
from .evaluation.metrics import ComprehensiveEvaluator
from .evaluation.visualization import ResultsVisualizer
from .utils.config import SystemConfig, ConfigPresets

# Define public API
__all__ = [
    'CMAPSSDataLoader',
    'CMAPSSPreprocessor', 
    'ModelBuilder',
    'ModelTrainer',
    'FleetOptimizationSystem',
    'ComprehensiveEvaluator',
    'ResultsVisualizer',
    'SystemConfig',
    'ConfigPresets'
]