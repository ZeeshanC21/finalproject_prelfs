"""
Data Preprocessing Module

This module handles feature engineering, RUL labeling, feature selection,
and sequence creation for time series modeling.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from typing import Tuple, List, Dict, Optional


class RULLabeler:
    """Handles RUL (Remaining Useful Life) label creation with degradation modeling"""
    
    @staticmethod
    def add_rul_labels(data: pd.DataFrame, max_rul: int = 130) -> pd.DataFrame:
        """
        Add RUL labels with exponential degradation modeling
        
        Args:
            data: Input dataframe with engine_id and cycle columns
            max_rul: Maximum RUL value for capping (common practice in literature)
            
        Returns:
            DataFrame with RUL and degradation_stage columns added
        """
        data = data.copy()
        
        # Calculate max cycle for each engine
        max_cycles = data.groupby('engine_id')['cycle'].max().reset_index()
        max_cycles.columns = ['engine_id', 'max_cycle']
        
        # Merge and calculate RUL
        data = data.merge(max_cycles, on='engine_id')
        data['RUL'] = data['max_cycle'] - data['cycle']
        
        # Apply RUL capping
        data['RUL'] = np.minimum(data['RUL'], max_rul)
        
        # Add degradation stage labels
        data['degradation_stage'] = pd.cut(
            data['RUL'], 
            bins=[0, 30, 80, max_rul, float('inf')],
            labels=['Critical', 'Warning', 'Healthy', 'New']
        )
        
        return data


class IntelligentFeatureSelector:
    """Domain-knowledge based feature selection for turbofan engines"""
    
    def __init__(self, variance_threshold: float = 0.01):
        """
        Initialize feature selector
        
        Args:
            variance_threshold: Minimum variance threshold for feature selection
        """
        self.variance_threshold = variance_threshold
        self.sensor_stats = {}
        self.selected_features = None
        
    def _get_sensor_mapping(self) -> Dict[str, str]:
        """Get domain knowledge mapping of sensors to their physical meanings"""
        return {
            'sensor_2': 'Total temperature at fan inlet',
            'sensor_3': 'Total temperature at LPC outlet', 
            'sensor_4': 'Total temperature at HPC outlet',
            'sensor_7': 'Total pressure at fan inlet',
            'sensor_8': 'Total pressure at bypass-duct',
            'sensor_9': 'Total pressure at HPC outlet',
            'sensor_11': 'Static pressure at HPC outlet',
            'sensor_12': 'Ratio of fuel flow to Ps30',
            'sensor_13': 'Corrected fan speed',
            'sensor_14': 'Corrected core speed',
            'sensor_15': 'Engine pressure ratio',
            'sensor_17': 'Corrected fan speed',
            'sensor_20': 'Ratio of fuel flow to Ps30',
            'sensor_21': 'Corrected fan speed'
        }
    
    def select_features(self, data: pd.DataFrame) -> List[str]:
        """
        Perform intelligent feature selection based on domain knowledge and variance
        
        Args:
            data: Input dataframe
            
        Returns:
            List of selected feature column names
        """
        # Get all sensor columns
        all_sensors = [col for col in data.columns if col.startswith('sensor_')]
        op_settings = ['op_setting1', 'op_setting2', 'op_setting3']
        
        # Remove constant and low-variance features
        selector = VarianceThreshold(threshold=self.variance_threshold)
        sensor_data = data[all_sensors]
        selector.fit(sensor_data)
        
        variable_sensors = np.array(all_sensors)[selector.get_support()]
        
        # Domain knowledge: Most informative sensors
        priority_sensors = []
        sensor_mapping = self._get_sensor_mapping()
        
        for sensor in sensor_mapping.keys():
            if sensor in data.columns:
                priority_sensors.append(sensor)
        
        # Combine variable sensors with priority sensors
        self.selected_features = op_settings + list(set(variable_sensors) | set(priority_sensors))
        
        # Store sensor statistics for monitoring
        self._calculate_sensor_stats(data)
        
        print(f"🔍 Selected {len(self.selected_features)} features:")
        print(f"   Operating settings: 3")
        print(f"   Sensors: {len([c for c in self.selected_features if c.startswith('sensor_')])}")
        
        return self.selected_features
    
    def _calculate_sensor_stats(self, data: pd.DataFrame) -> None:
        """Calculate and store sensor statistics for health monitoring"""
        for col in self.selected_features:
            if col.startswith('sensor_'):
                self.sensor_stats[col] = {
                    'mean': data[col].mean(),
                    'std': data[col].std(),
                    'min': data[col].min(),
                    'max': data[col].max()
                }


class SequenceCreator:
    """Creates time series sequences for temporal modeling"""
    
    def __init__(self, scaler: Optional[StandardScaler] = None):
        """
        Initialize sequence creator
        
        Args:
            scaler: Optional pre-fitted scaler, creates new StandardScaler if None
        """
        self.scaler = scaler or StandardScaler()
        self._is_fitted = scaler is not None
        
    def create_sequences(self, data: pd.DataFrame, feature_columns: List[str], 
                        sequence_length: int = 50, overlap: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Create overlapping sequences for temporal modeling
        
        Args:
            data: Input dataframe with RUL labels
            feature_columns: List of feature column names to use
            sequence_length: Length of each sequence
            overlap: Overlap ratio between sequences (0.0 to 1.0)
            
        Returns:
            Tuple of (sequences, targets, engine_ids, cycles)
        """
        # Scale features
        data_scaled = data.copy()
        
        if not self._is_fitted:
            data_scaled[feature_columns] = self.scaler.fit_transform(data[feature_columns])
            self._is_fitted = True
        else:
            data_scaled[feature_columns] = self.scaler.transform(data[feature_columns])
        
        sequences = []
        targets = []
        engine_ids = []
        cycles = []
        
        step_size = max(1, int(sequence_length * (1 - overlap)))
        
        for engine_id in data_scaled['engine_id'].unique():
            engine_data = data_scaled[data_scaled['engine_id'] == engine_id].sort_values('cycle')
            
            # Skip engines with insufficient data
            if len(engine_data) < sequence_length:
                continue
            
            # Create overlapping sequences
            for i in range(sequence_length, len(engine_data), step_size):
                seq = engine_data[feature_columns].iloc[i-sequence_length:i].values
                sequences.append(seq)
                
                # Target is RUL at the end of sequence
                target = engine_data['RUL'].iloc[i-1]
                targets.append(target)
                
                engine_ids.append(engine_id)
                cycles.append(engine_data['cycle'].iloc[i-1])
        
        sequences = np.array(sequences)
        targets = np.array(targets)
        engine_ids = np.array(engine_ids)
        cycles = np.array(cycles)
        
        print(f"⚙️ Created {len(sequences)} sequences")
        print(f"   Sequence length: {sequence_length}")
        print(f"   Features per timestep: {len(feature_columns)}")
        print(f"   Overlap ratio: {overlap}")
        print(f"   Shape: {sequences.shape}")
        
        return sequences, targets, engine_ids, cycles
    
    def get_scaler(self) -> StandardScaler:
        """Get the fitted scaler for later use"""
        if not self._is_fitted:
            raise ValueError("Scaler has not been fitted yet. Call create_sequences first.")
        return self.scaler


class CMAPSSPreprocessor:
    """Main preprocessing class that orchestrates all preprocessing steps"""
    
    def __init__(self, max_rul: int = 130, variance_threshold: float = 0.01):
        """
        Initialize preprocessor
        
        Args:
            max_rul: Maximum RUL value for capping
            variance_threshold: Minimum variance threshold for feature selection
        """
        self.max_rul = max_rul
        self.variance_threshold = variance_threshold
        
        self.rul_labeler = RULLabeler()
        self.feature_selector = IntelligentFeatureSelector(variance_threshold)
        self.sequence_creator = SequenceCreator()
        
        self.selected_features = None
        
    def preprocess_training_data(self, train_data: pd.DataFrame, 
                               sequence_length: int = 50, 
                               overlap: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """
        Complete preprocessing pipeline for training data
        
        Args:
            train_data: Raw training data
            sequence_length: Length of sequences to create
            overlap: Overlap ratio between sequences
            
        Returns:
            Tuple of (X, y, engine_ids, cycles, feature_columns)
        """
        print("📊 Starting training data preprocessing...")
        
        # Step 1: Add RUL labels
        print("🔧 Adding RUL labels...")
        train_data_labeled = self.rul_labeler.add_rul_labels(train_data, self.max_rul)
        
        # Step 2: Feature selection
        print("🔍 Performing feature selection...")
        self.selected_features = self.feature_selector.select_features(train_data_labeled)
        
        # Step 3: Create sequences
        print("⚙️ Creating sequences...")
        X, y, engine_ids, cycles = self.sequence_creator.create_sequences(
            train_data_labeled, self.selected_features, sequence_length, overlap
        )
        
        print("✅ Training data preprocessing completed")
        return X, y, engine_ids, cycles, self.selected_features
    
    def preprocess_test_data(self, test_data: pd.DataFrame, 
                           sequence_length: int = 50) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Preprocess test data using fitted transformers from training
        
        Args:
            test_data: Raw test data
            sequence_length: Length of sequences to create
            
        Returns:
            Tuple of (X, y, engine_ids, cycles)
        """
        if self.selected_features is None:
            raise ValueError("Must preprocess training data first to fit transformers")
            
        print("📊 Starting test data preprocessing...")
        
        # Add RUL labels
        test_data_labeled = self.rul_labeler.add_rul_labels(test_data, self.max_rul)
        
        # Create sequences using fitted scaler
        X, y, engine_ids, cycles = self.sequence_creator.create_sequences(
            test_data_labeled, self.selected_features, sequence_length, overlap=0.0
        )
        
        print("✅ Test data preprocessing completed")
        return X, y, engine_ids, cycles
    
    def get_preprocessing_artifacts(self) -> Dict:
        """
        Get preprocessing artifacts for saving/loading
        
        Returns:
            Dictionary containing preprocessing components
        """
        return {
            'scaler': self.sequence_creator.get_scaler(),
            'selected_features': self.selected_features,
            'sensor_stats': self.feature_selector.sensor_stats,
            'max_rul': self.max_rul
        }