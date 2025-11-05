"""
Data Preprocessing Module

This module handles feature engineering, RUL labeling, feature selection,
and sequence creation for time series modeling.
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from typing import Tuple, List, Dict, Optional
import os
import joblib


class RULLabeler:
    
    @staticmethod
    def add_rul_labels(data: pd.DataFrame, max_rul: int = 130) -> pd.DataFrame:
        print(f"Adding RUL labels (max_rul={max_rul}) to {data.shape[0]} samples...")
        
        data = data.copy()
        
        # Calculate max cycle for each engine
        max_cycles = data.groupby('engine_id')['cycle'].max().reset_index()
        max_cycles.columns = ['engine_id', 'max_cycle']
        
        # Merge and calculate RUL
        data = data.merge(max_cycles, on='engine_id')
        data['RUL'] = data['max_cycle'] - data['cycle']
        
        # Apply RUL capping
        original_rul = data['RUL'].copy()
        data['RUL'] = np.minimum(data['RUL'], max_rul)
        capped_count = (original_rul > max_rul).sum()
        
        # Add degradation stage labels
        data['degradation_stage'] = pd.cut(
            data['RUL'], 
            bins=[0, 30, 80, max_rul, float('inf')],
            labels=['Critical', 'Warning', 'Healthy', 'New']
        )
        
        print(f"RUL labeling complete: {capped_count} values capped, RUL range [{data['RUL'].min()}, {data['RUL'].max()}]")
        return data


class IntelligentFeatureSelector:
    
    def __init__(self, variance_threshold: float = 0.01):
        self.variance_threshold = variance_threshold
        self.sensor_stats = {}
        self.selected_features = None
        
    def _get_sensor_mapping(self) -> Dict[str, str]:
        return {
            'sensor_1':  'T2   — Total temperature at fan inlet (°R)',
            'sensor_2':  'T24  — Total temperature at LPC outlet (°R)',
            'sensor_3':  'T30  — Total temperature at HPC outlet (°R)',
            'sensor_4':  'T50  — Total temperature at LPT outlet (°R)',
            'sensor_5':  'P2   — Pressure at fan inlet (psia)',
            'sensor_6':  'P15  — Total pressure in bypass-duct (psia)',
            'sensor_7':  'P30  — Total pressure at HPC outlet (psia)',
            'sensor_8':  'Nf   — Physical fan speed (rpm)',
            'sensor_9':  'Nc   — Physical core speed (rpm)',
            'sensor_10': 'epr  — Engine pressure ratio (P50/P2)',
            'sensor_11': 'Ps30 — Static pressure at HPC outlet (psia)',
            'sensor_12': 'phi  — Ratio of fuel flow to Ps30 (pps/psi)',
            'sensor_13': 'NRf  — Corrected fan speed (rpm)',
            'sensor_14': 'NRc  — Corrected core speed (rpm)',
            'sensor_15': 'BPR  — Bypass ratio (-)',
            'sensor_16': 'farB — Burner fuel-air ratio (-)',
            'sensor_17': 'htBleed — Bleed enthalpy (-)',
            'sensor_18': 'Nf_dmd  — Demanded fan speed (rpm)',
            'sensor_19': 'PCNfR_dmd — Demanded corrected fan speed (rpm)',
            'sensor_20': 'W31  — HPT coolant bleed (lbm/s)',
            'sensor_21': 'W32  — LPT coolant bleed (lbm/s)'
        }
    
    def select_features(self, data: pd.DataFrame) -> List[str]:
        print(f"Selecting features from {data.shape[1]} columns...")
        
        # Get all sensor columns
        all_sensors = [col for col in data.columns if col.startswith('sensor_')]
        op_settings = [col for col in ['op_setting1', 'op_setting2', 'op_setting3'] if col in data.columns]
        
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
        combined_sensors = list(set(variable_sensors) | set(priority_sensors))
        self.selected_features = op_settings + combined_sensors
        
        # Store sensor statistics
        self._calculate_sensor_stats(data)
        
        print(f"Selected {len(self.selected_features)} features ({len(op_settings)} op_settings + {len(combined_sensors)} sensors)")
        return self.selected_features
    
    def _calculate_sensor_stats(self, data: pd.DataFrame) -> None:
        for col in self.selected_features:
            if col.startswith('sensor_'):
                self.sensor_stats[col] = {
                    'mean': data[col].mean(),
                    'std': data[col].std(),
                    'min': data[col].min(),
                    'max': data[col].max()
                }


class SequenceCreator:
    
    def __init__(self, scaler: Optional[StandardScaler] = None):
        self.scaler = scaler or StandardScaler()
        self._is_fitted = scaler is not None
        
    def create_sequences(self, data: pd.DataFrame, feature_columns: List[str], 
                        sequence_length: int = 50, overlap: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        print(f"Creating sequences (length={sequence_length}, overlap={overlap}) from {data.shape[0]} samples...")
        
        # Calculate step size
        step_size = max(1, int(sequence_length * (1 - overlap)))
        
        # Scale features
        data_scaled = data.copy()
        if not self._is_fitted:
            data_scaled[feature_columns] = self.scaler.fit_transform(data[feature_columns])
            self._is_fitted = True
        else:
            data_scaled[feature_columns] = self.scaler.transform(data[feature_columns])
        
        # Initialize containers
        sequences = []
        targets = []
        engine_ids = []
        cycles = []
        
        unique_engines = data_scaled['engine_id'].unique()
        processed_engines = 0
        skipped_engines = 0
        
        for engine_id in unique_engines:
            engine_data = data_scaled[data_scaled['engine_id'] == engine_id].sort_values('cycle')
            engine_length = len(engine_data)
            
            # Skip engines with insufficient data
            if engine_length < sequence_length:
                skipped_engines += 1
                continue
            
            # Create overlapping sequences for this engine
            for i in range(sequence_length, engine_length + 1, step_size):
                seq = engine_data[feature_columns].iloc[i-sequence_length:i].values
                sequences.append(seq)
                
                # Target is RUL at the end of sequence
                target = engine_data['RUL'].iloc[i-1]
                targets.append(target)
                
                engine_ids.append(engine_id)
                cycles.append(engine_data['cycle'].iloc[i-1])
            
            processed_engines += 1
        
        # Convert to numpy arrays
        sequences = np.array(sequences)
        targets = np.array(targets)
        engine_ids = np.array(engine_ids)
        cycles = np.array(cycles)
        
        print(f"Created {len(sequences)} sequences from {processed_engines} engines ({skipped_engines} skipped)")
        return sequences, targets, engine_ids, cycles
    
    def get_scaler(self) -> StandardScaler:
        if not self._is_fitted:
            raise ValueError("Scaler has not been fitted yet. Call create_sequences first.")
        return self.scaler


class CMAPSSPreprocessor:
    
    def __init__(self, max_rul: int = 130, variance_threshold: float = 0.01):
        print(f"Initializing CMAPSS preprocessor (max_rul={max_rul}, variance_threshold={variance_threshold})")
        
        self.max_rul = max_rul
        self.variance_threshold = variance_threshold
        
        self.rul_labeler = RULLabeler()
        self.feature_selector = IntelligentFeatureSelector(variance_threshold)
        self.sequence_creator = SequenceCreator()
        
        self.selected_features = None
        
    def preprocess_training_data(self, train_data: pd.DataFrame, 
                               sequence_length: int = 50, 
                               overlap: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
        print(f"Preprocessing training data: {train_data.shape}")
        
        # Step 1: Add RUL labels
        train_data_labeled = self.rul_labeler.add_rul_labels(train_data, self.max_rul)
        
        # Step 2: Feature selection
        self.selected_features = self.feature_selector.select_features(train_data_labeled)
        
        # Step 3: Create sequences
        X, y, engine_ids, cycles = self.sequence_creator.create_sequences(
            train_data_labeled, self.selected_features, sequence_length, overlap
        )
        
        print(f"Training preprocessing complete: {X.shape} sequences, {len(self.selected_features)} features")
        return X, y, engine_ids, cycles, self.selected_features
    
    def preprocess_test_data(self, test_data: pd.DataFrame, 
                     sequence_length: int = 50) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Preprocess test data - FIXED to match training pipeline
        """
        if self.selected_features is None:
            raise ValueError("Must preprocess training data first to fit transformers")
        
        print(f"Preprocessing test data: {test_data.shape}")
        
        # Fill missing feature values
        test_data[self.selected_features] = test_data[self.selected_features].fillna(method='ffill').fillna(method='bfill')
        
        # Add RUL labels
        test_data_labeled = self.rul_labeler.add_rul_labels(test_data, self.max_rul)
        
        # CRITICAL FIX: Scale the ENTIRE dataset BEFORE creating sequences
        test_data_scaled = test_data_labeled.copy()
        test_data_scaled[self.selected_features] = self.sequence_creator.scaler.transform(
            test_data_labeled[self.selected_features]
        )
        
        X_list, y_list, engine_ids_list, cycles_list = [], [], [], []

        for engine_id, engine_df in test_data_scaled.groupby('engine_id'):
            # Now working with SCALED features
            engine_features = engine_df[self.selected_features].values
            engine_rul = engine_df['RUL'].values
            engine_cycles = engine_df['cycle'].values
            
            # Pad sequences if engine has fewer cycles than sequence_length
            if len(engine_df) < sequence_length:
                pad_amount = sequence_length - len(engine_df)
                # Zero padding on SCALED features (matches training)
                engine_features = np.vstack([
                    np.zeros((pad_amount, engine_features.shape[1])), 
                    engine_features
                ])
                engine_rul = np.hstack([np.zeros(pad_amount), engine_rul])
                engine_cycles = np.hstack([np.zeros(pad_amount), engine_cycles])
            
            # Create sequences with overlap=0.0
            for start_idx in range(0, len(engine_features) - sequence_length + 1):
                end_idx = start_idx + sequence_length
                X_list.append(engine_features[start_idx:end_idx])
                y_list.append(engine_rul[end_idx-1])
                engine_ids_list.append(engine_id)
                cycles_list.append(engine_cycles[end_idx-1])
        
        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.float32)
        engine_ids = np.array(engine_ids_list, dtype=np.int32)
        cycles = np.array(cycles_list, dtype=np.int32)
        
        print(f"Test preprocessing complete: {X.shape} sequences")
        return X, y, engine_ids, cycles

    
    def get_preprocessing_artifacts(self) -> Dict:
        print("Saving preprocessing artifacts...")

        artifacts = {
            'scaler': self.sequence_creator.get_scaler(),
            'selected_features': self.selected_features,
            'sensor_stats': self.feature_selector.sensor_stats,
            'max_rul': self.max_rul
        }

        # Ensure artifacts directory exists
        os.makedirs("outputs/artifacts", exist_ok=True)

        # Save each artifact separately for easy loading later
        joblib.dump(artifacts['scaler'], "outputs/artifacts/feature_scaler.pkl")
        joblib.dump(artifacts['selected_features'], "outputs/artifacts/feature_columns.pkl")
        joblib.dump(artifacts['sensor_stats'], "outputs/artifacts/sensor_stats.pkl")
        joblib.dump(artifacts['max_rul'], "outputs/artifacts/max_rul.pkl")

        print("Artifacts saved to outputs/artifacts/")
        return artifacts

    

if __name__ == "__main__":
    from loader import CMAPSSDataLoader

    print("STARTING CMAPSS PREPROCESSING TEST RUN")

    # Path to the folder containing train_FD001.txt, test_FD001.txt, RUL_FD001.txt
    data_path = "../../data/"   # adjust if needed

    # Step 1: Load dataset
    print("\nLoading dataset...")
    loader = CMAPSSDataLoader(data_path)
    train_data, test_data, rul_truth = loader.load_dataset("FD001")
    print(f"Dataset loaded - Train: {train_data.shape}, Test: {test_data.shape}")

    # Step 2: Run preprocessing
    print("\nRunning preprocessing...")
    preprocessor = CMAPSSPreprocessor(max_rul=130)

    X, y, engine_ids, cycles, features = preprocessor.preprocess_training_data(
        train_data, sequence_length=30, overlap=0.5
    )

    print(f"\nPREPROCESSING COMPLETE!")
    print(f"Features: {len(features)}, Sequences: {X.shape}, Targets: {y.shape}")

warnings.filterwarnings("ignore")