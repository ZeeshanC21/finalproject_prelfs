"""
core/data_manager.py - Data Loading and Management

Handles loading, preprocessing, and caching of NASA C-MAPSS dataset
and integration with the existing project structure.
"""

import pandas as pd
import numpy as np
import os
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import logging
from datetime import datetime, timedelta
import pickle

from config.settings import config

class DataManager:
    """Manages data loading, preprocessing, and caching for the dashboard"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent.parent.parent
        self.data_path = self.project_root / "data"
        self.outputs_path = self.project_root / "outputs"
        
        # Data cache
        self.cache = {}
        self.cache_timestamps = {}
        self.cache_duration = 300  # 5 minutes
        
        # Sensor column names
        self.sensor_columns = config.get("datasets.sensor_columns", [])
        
        # Initialize logging
        self.logger = logging.getLogger(__name__)
        
    def load_nasa_dataset(self, dataset_type: str, data_split: str = 'train') -> pd.DataFrame:
        """Load NASA C-MAPSS dataset"""
        cache_key = f"{dataset_type}_{data_split}"
        
        # Check cache first
        if self._is_cache_valid(cache_key):
            return self.cache[cache_key]
        
        try:
            # Construct file path
            filename = f"{data_split}_{dataset_type}.txt"
            file_path = self.data_path / filename
            
            if not file_path.exists():
                raise FileNotFoundError(f"Dataset file not found: {file_path}")
            
            # Load data
            data = pd.read_csv(file_path, sep=' ', header=None)
            
            # Clean data (remove extra columns if present)
            data = data.dropna(axis=1, how='all')
            
            # Set column names
            if data_split in ['train', 'test']:
                columns = ['engine_id', 'cycle'] + self.sensor_columns
            else:  # RUL files
                columns = ['RUL']
            
            # Adjust columns to match data
            data.columns = columns[:len(data.columns)]
            
            # Cache the data
            self.cache[cache_key] = data
            self.cache_timestamps[cache_key] = datetime.now()
            
            self.logger.info(f"Loaded {dataset_type} {data_split} data: {data.shape}")
            return data
            
        except Exception as e:
            self.logger.error(f"Error loading {dataset_type} {data_split} data: {e}")
            return pd.DataFrame()
    
    def load_rul_targets(self, dataset_type: str) -> pd.DataFrame:
        """Load RUL target values for test data"""
        return self.load_nasa_dataset(dataset_type, 'RUL')
    
    def get_engine_data(self, dataset_type: str, engine_id: int) -> Dict[str, Any]:
        """Get comprehensive data for a specific engine"""
        cache_key = f"engine_{dataset_type}_{engine_id}"
        
        if self._is_cache_valid(cache_key):
            return self.cache[cache_key]
        
        # Load train and test data
        train_data = self.load_nasa_dataset(dataset_type, 'train')
        test_data = self.load_nasa_dataset(dataset_type, 'test')
        
        # Filter for specific engine
        engine_train = train_data[train_data['engine_id'] == engine_id] if not train_data.empty else pd.DataFrame()
        engine_test = test_data[test_data['engine_id'] == engine_id] if not test_data.empty else pd.DataFrame()
        
        # Calculate basic statistics
        engine_data = {
            'engine_id': engine_id,
            'dataset_type': dataset_type,
            'train_data': engine_train,
            'test_data': engine_test,
            'total_cycles': len(engine_train) + len(engine_test),
            'train_cycles': len(engine_train),
            'test_cycles': len(engine_test),
            'sensor_stats': self._calculate_sensor_stats(engine_train, engine_test),
            'degradation_pattern': self._analyze_degradation_pattern(engine_train, engine_test),
            'last_known_cycle': max(engine_train['cycle'].max() if not engine_train.empty else 0,
                                  engine_test['cycle'].max() if not engine_test.empty else 0)
        }
        
        # Cache the result
        self.cache[cache_key] = engine_data
        self.cache_timestamps[cache_key] = datetime.now()
        
        return engine_data
    
    def get_fleet_overview(self) -> Dict[str, Any]:
        """Get overview of entire fleet across all datasets"""
        cache_key = "fleet_overview"
        
        if self._is_cache_valid(cache_key):
            return self.cache[cache_key]
        
        fleet_data = {
            'datasets': {},
            'total_engines': 0,
            'total_cycles': 0,
            'dataset_distribution': {},
            'engine_statistics': {}
        }
        
        for dataset_type in config.get("datasets.types", []):
            try:
                train_data = self.load_nasa_dataset(dataset_type, 'train')
                test_data = self.load_nasa_dataset(dataset_type, 'test')
                
                if not train_data.empty:
                    unique_engines = train_data['engine_id'].nunique()
                    total_cycles = len(train_data) + len(test_data)
                    
                    fleet_data['datasets'][dataset_type] = {
                        'engines': unique_engines,
                        'cycles': total_cycles,
                        'train_cycles': len(train_data),
                        'test_cycles': len(test_data)
                    }
                    
                    fleet_data['total_engines'] += unique_engines
                    fleet_data['total_cycles'] += total_cycles
                    
            except Exception as e:
                self.logger.error(f"Error loading fleet data for {dataset_type}: {e}")
        
        # Calculate distributions
        if fleet_data['total_engines'] > 0:
            for dataset_type, data in fleet_data['datasets'].items():
                fleet_data['dataset_distribution'][dataset_type] = data['engines'] / fleet_data['total_engines']
        
        # Cache the result
        self.cache[cache_key] = fleet_data
        self.cache_timestamps[cache_key] = datetime.now()
        
        return fleet_data
    
    def simulate_real_time_data(self, engine_id: int, dataset_type: str) -> Dict[str, Any]:
        """Simulate real-time sensor data for an engine"""
        # Get base engine data
        engine_data = self.get_engine_data(dataset_type, engine_id)
        
        if engine_data['train_data'].empty:
            return {}
        
        # Get the last known sensor readings
        last_readings = engine_data['train_data'].iloc[-1][self.sensor_columns].to_dict()
        
        # Add some realistic noise/drift
        simulated_readings = {}
        for sensor, value in last_readings.items():
            # Add small random variations (±2%)
            noise = np.random.normal(0, 0.02 * abs(value))
            simulated_readings[sensor] = value + noise
        
        # Calculate simulated RUL (decreasing over time)
        base_rul = max(100 - engine_data['total_cycles'] * 0.5, 0)
        rul_noise = np.random.normal(0, 5)
        simulated_rul = max(base_rul + rul_noise, 0)
        
        return {
            'engine_id': engine_id,
            'dataset_type': dataset_type,
            'timestamp': datetime.now(),
            'cycle': engine_data['last_known_cycle'] + 1,
            'sensor_readings': simulated_readings,
            'simulated_rul': simulated_rul,
            'health_indicators': self._calculate_health_indicators(simulated_readings)
        }
    
    def load_model_artifacts(self, dataset_type: str, model_type: str) -> Dict[str, Any]:
        """Load model artifacts and performance metrics"""
        cache_key = f"artifacts_{dataset_type}_{model_type}"
        
        if self._is_cache_valid(cache_key):
            return self.cache[cache_key]
        
        artifacts = {}
        
        try:
            # Load from outputs directory structure
            base_path = self.outputs_path / dataset_type / model_type
            
            # Load performance metrics
            metrics_file = base_path / "artifacts" / "performance_metrics.json"
            if metrics_file.exists():
                with open(metrics_file, 'r') as f:
                    artifacts['performance_metrics'] = json.load(f)
            
            # Load model comparison data
            comparison_file = base_path / "artifacts" / "model_comparison.json"
            if comparison_file.exists():
                with open(comparison_file, 'r') as f:
                    artifacts['model_comparison'] = json.load(f)
            
            # Load training history
            history_file = base_path / "artifacts" / "training_history.json"
            if history_file.exists():
                with open(history_file, 'r') as f:
                    artifacts['training_history'] = json.load(f)
            
            # Load predictions if available
            predictions_file = base_path / "artifacts" / "test_predictions.json"
            if predictions_file.exists():
                with open(predictions_file, 'r') as f:
                    artifacts['predictions'] = json.load(f)
            
        except Exception as e:
            self.logger.error(f"Error loading artifacts for {dataset_type}/{model_type}: {e}")
        
        # Cache the result
        self.cache[cache_key] = artifacts
        self.cache_timestamps[cache_key] = datetime.now()
        
        return artifacts
    
    def _calculate_sensor_stats(self, train_data: pd.DataFrame, test_data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate statistical summary of sensor data"""
        if train_data.empty and test_data.empty:
            return {}
        
        # Combine data for statistics
        combined_data = pd.concat([train_data, test_data], ignore_index=True)
        
        stats = {}
        for sensor in self.sensor_columns:
            if sensor in combined_data.columns:
                sensor_data = combined_data[sensor]
                stats[sensor] = {
                    'mean': sensor_data.mean(),
                    'std': sensor_data.std(),
                    'min': sensor_data.min(),
                    'max': sensor_data.max(),
                    'trend': self._calculate_trend(sensor_data)
                }
        
        return stats
    
    def _analyze_degradation_pattern(self, train_data: pd.DataFrame, test_data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze engine degradation patterns"""
        if train_data.empty:
            return {'pattern': 'unknown', 'rate': 0}
        
        # Simple degradation analysis based on sensor trends
        degradation_indicators = ['T24', 'T30', 'T50', 'P30', 'Nf', 'Nc']
        degradation_score = 0
        
        for indicator in degradation_indicators:
            if indicator in train_data.columns:
                trend = self._calculate_trend(train_data[indicator])
                degradation_score += abs(trend)
        
        # Classify degradation pattern
        if degradation_score < 0.01:
            pattern = 'stable'
        elif degradation_score < 0.05:
            pattern = 'gradual'
        elif degradation_score < 0.1:
            pattern = 'moderate'
        else:
            pattern = 'rapid'
        
        return {
            'pattern': pattern,
            'score': degradation_score,
            'rate': degradation_score / len(train_data) if len(train_data) > 0 else 0
        }
    
    def _calculate_trend(self, data: pd.Series) -> float:
        """Calculate simple linear trend of data"""
        if len(data) < 2:
            return 0.0
        
        x = np.arange(len(data))
        try:
            slope = np.polyfit(x, data, 1)[0]
            return slope
        except:
            return 0.0
    
    def _calculate_health_indicators(self, sensor_readings: Dict[str, float]) -> Dict[str, Any]:
        """Calculate health indicators from sensor readings"""
        # Simple health indicators based on sensor values
        indicators = {
            'efficiency_indicator': 0.8,  # Placeholder
            'performance_indicator': 0.85,
            'condition_indicator': 0.9,
            'overall_health': 0.85
        }
        
        # Add some variation based on sensor readings
        temp_sensors = ['T24', 'T30', 'T50']
        avg_temp = np.mean([sensor_readings.get(sensor, 0) for sensor in temp_sensors])
        
        if avg_temp > 0:
            # Higher temperatures might indicate degradation
            temp_factor = min(1.0, 1000 / avg_temp) if avg_temp > 0 else 1.0
            for key in indicators:
                indicators[key] *= temp_factor
        
        return indicators
    
    def _is_cache_valid(self, cache_key: str) -> bool:
        """Check if cached data is still valid"""
        if cache_key not in self.cache:
            return False
        
        if cache_key not in self.cache_timestamps:
            return False
        
        elapsed = datetime.now() - self.cache_timestamps[cache_key]
        return elapsed.total_seconds() < self.cache_duration
    
    def clear_cache(self):
        """Clear all cached data"""
        self.cache.clear()
        self.cache_timestamps.clear()
        self.logger.info("Data cache cleared")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get information about current cache state"""
        return {
            'cached_items': len(self.cache),
            'cache_keys': list(self.cache.keys()),
            'total_memory_mb': sum(len(str(v)) for v in self.cache.values()) / (1024 * 1024),
            'oldest_entry': min(self.cache_timestamps.values()) if self.cache_timestamps else None
        }