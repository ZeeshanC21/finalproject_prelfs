"""
NASA C-MAPSS Data Loader Module

This module handles loading and basic processing of NASA C-MAPSS turbofan engine datasets.
Supports all four variants (FD001, FD002, FD003, FD004) of the dataset.
"""
import warnings
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict


class CMAPSSDataLoader:
    def __init__(self, data_path: str):
        self.data_path = Path(data_path)
        self._validate_data_path()
        
    def _validate_data_path(self) -> None:
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data path {self.data_path} does not exist")
            
    def _get_column_names(self) -> list:
        columns = ['engine_id', 'cycle', 'op_setting1', 'op_setting2', 'op_setting3']
        columns += [f'sensor_{i}' for i in range(1, 24)]
        return columns
    
    def load_dataset(self, dataset: str = 'FD001') -> Tuple[Optional[pd.DataFrame], 
                                                           Optional[pd.DataFrame], 
                                                           Optional[pd.DataFrame]]:
        if dataset not in ['FD001', 'FD002', 'FD003', 'FD004']:
            raise ValueError(f"Invalid dataset: {dataset}. Must be one of FD001, FD002, FD003, FD004")
            
        try:
            columns = self._get_column_names()
            
            # Load training data
            train_file = self.data_path / f'train_{dataset}.txt'
            train_data = self._load_data_file(train_file, columns)
            
            # Load test data
            test_file = self.data_path / f'test_{dataset}.txt'
            test_data = self._load_data_file(test_file, columns)
            
            # Load RUL truth values
            rul_file = self.data_path / f'RUL_{dataset}.txt'
            rul_truth = self._load_rul_file(rul_file)
            
            # Only log essential info
            print(f"Loaded {dataset}: {train_data['engine_id'].nunique()} train engines, {test_data['engine_id'].nunique()} test engines")
            
            return train_data, test_data, rul_truth
            
        except Exception as e:
            print(f"ERROR loading {dataset}: {str(e)}")
            return None, None, None
    
    def _load_data_file(self, file_path: Path, columns: list) -> pd.DataFrame:
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
            
        data = pd.read_csv(file_path, sep=' ', header=None, names=columns)
        # Remove any completely empty columns that might result from extra spaces
        data = data.dropna(axis=1, how='all')
        return data
    
    def _load_rul_file(self, file_path: Path) -> pd.DataFrame:
        if not file_path.exists():
            raise FileNotFoundError(f"RUL file not found: {file_path}")
            
        rul_truth = pd.read_csv(file_path, header=None, names=['true_rul'])
        return rul_truth
    
    def get_dataset_statistics(self, dataset: str = 'FD001') -> Dict:
        train_data, test_data, rul_truth = self.load_dataset(dataset)
        
        if train_data is None:
            return {}
            
        stats = {
            'dataset_name': dataset,
            'train_engines': train_data['engine_id'].nunique(),
            'test_engines': test_data['engine_id'].nunique(),
            'train_cycles_total': len(train_data),
            'test_cycles_total': len(test_data),
            'features_count': len(train_data.columns) - 2,
            'train_cycles_per_engine': {
                'mean': train_data.groupby('engine_id')['cycle'].max().mean(),
                'min': train_data.groupby('engine_id')['cycle'].max().min(),
                'max': train_data.groupby('engine_id')['cycle'].max().max()
            },
            'sensor_columns': [col for col in train_data.columns if col.startswith('sensor_')],
            'operating_conditions': [col for col in train_data.columns if col.startswith('op_setting')]
        }
        
        return stats
    
    def load_all_datasets(self) -> Dict[str, Tuple]:
        datasets = {}
        
        for dataset_name in ['FD001', 'FD002', 'FD003', 'FD004']:
            train, test, rul = self.load_dataset(dataset_name)
            if train is not None:
                datasets[dataset_name] = (train, test, rul)
        
        # Single summary instead of verbose output        
        if datasets:
            print(f"Successfully loaded {len(datasets)} datasets")
        return datasets
    
warnings.filterwarnings("ignore")