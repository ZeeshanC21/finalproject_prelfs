"""
Model Training Module

This module handles model compilation, training, and callback management
for RUL prediction models.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, Callback
from tensorflow.keras.optimizers import Adam, RMSprop, SGD
from tensorflow.keras.models import Model
from typing import List, Dict, Optional, Tuple
from .losses import LossSelector


class CustomCallbacks:
    """Collection of custom callbacks for training"""
    
    class RULProgressCallback(Callback):
        """Custom callback to track RUL-specific metrics during training"""
        
        def __init__(self, validation_data: Optional[Tuple] = None):
            super().__init__()
            self.validation_data = validation_data
            self.epoch_metrics = []
        
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            
            # Calculate NASA scoring if validation data is available
            if self.validation_data:
                X_val, y_val = self.validation_data
                y_pred = self.model.predict(X_val, verbose=0).flatten()
                
                # NASA asymmetric score
                d = y_pred - y_val
                nasa_score = np.mean(np.where(d < 0, np.exp(-d/10) - 1, np.exp(d/13) - 1))
                logs['val_nasa_score'] = nasa_score
                
                # Early/Late prediction percentages
                early_pct = np.sum(y_pred > y_val) / len(y_val) * 100
                late_pct = np.sum(y_pred < y_val) / len(y_val) * 100
                logs['val_early_pct'] = early_pct
                logs['val_late_pct'] = late_pct
            
            self.epoch_metrics.append(logs.copy())
    
    @staticmethod
    def create_early_stopping(monitor: str = 'val_loss', patience: int = 20, 
                             restore_best_weights: bool = True) -> EarlyStopping:
        """Create early stopping callback with optimal settings"""
        return EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=restore_best_weights,
            verbose=1,
            mode='min' if 'loss' in monitor else 'max'
        )
    
    @staticmethod
    def create_model_checkpoint(filepath: str, monitor: str = 'val_loss', 
                               save_best_only: bool = True) -> ModelCheckpoint:
        """Create model checkpoint callback"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        return ModelCheckpoint(
            filepath=filepath,
            monitor=monitor,
            save_best_only=save_best_only,
            save_weights_only=False,
            verbose=1,
            mode='min' if 'loss' in monitor else 'max'
        )
    
    @staticmethod
    def create_lr_scheduler(monitor: str = 'val_loss', factor: float = 0.5, 
                           patience: int = 10, min_lr: float = 1e-7) -> ReduceLROnPlateau:
        """Create learning rate scheduler callback"""
        return ReduceLROnPlateau(
            monitor=monitor,
            factor=factor,
            patience=patience,
            min_lr=min_lr,
            verbose=1,
            mode='min' if 'loss' in monitor else 'max'
        )


class ModelCompiler:
    """Handles model compilation with different optimizers and loss functions"""
    
    AVAILABLE_OPTIMIZERS = {
        'adam': Adam,
        'rmsprop': RMSprop,
        'sgd': SGD
    }
    
    def __init__(self):
        self.loss_selector = LossSelector()
    
    def compile_model(self, model: Model, optimizer: str = 'adam', 
                     learning_rate: float = 0.001, loss_type: str = 'asymmetric',
                     loss_params: Optional[Dict] = None, metrics: Optional[List] = None) -> Model:
        """
        Compile model with specified configuration
        
        Args:
            model: Keras model to compile
            optimizer: Optimizer type ('adam', 'rmsprop', 'sgd')
            learning_rate: Learning rate for optimizer
            loss_type: Type of loss function
            loss_params: Parameters for loss function
            metrics: List of metrics to track
            
        Returns:
            Compiled model
        """
        # Configure optimizer
        if optimizer not in self.AVAILABLE_OPTIMIZERS:
            available = ', '.join(self.AVAILABLE_OPTIMIZERS.keys())
            raise ValueError(f"Optimizer '{optimizer}' not supported. Available: {available}")
        
        if optimizer == 'adam':
            opt = self.AVAILABLE_OPTIMIZERS[optimizer](
                learning_rate=learning_rate, 
                clipnorm=1.0  # Gradient clipping for stability
            )
        else:
            opt = self.AVAILABLE_OPTIMIZERS[optimizer](learning_rate=learning_rate)
        
        # Configure loss function
        loss_params = loss_params or self.loss_selector.get_default_config(loss_type)
        loss_fn = self.loss_selector.get_loss_function(loss_type, **loss_params)
        
        # Default metrics
        if metrics is None:
            metrics = ['mae', 'mse']
        
        # Compile model
        model.compile(
            optimizer=opt,
            loss=loss_fn,
            metrics=metrics
        )
        
        print(f"✅ Model compiled successfully")
        print(f"   Optimizer: {optimizer} (lr={learning_rate})")
        print(f"   Loss: {loss_type}")
        print(f"   Metrics: {metrics}")
        
        return model


class ModelTrainer:
    """Main class for training RUL prediction models"""
    
    def __init__(self, model_dir: str = 'models'):
        """
        Initialize trainer
        
        Args:
            model_dir: Directory to save models and checkpoints
        """
        self.model_dir = model_dir
        self.compiler = ModelCompiler()
        self.callbacks_creator = CustomCallbacks()
        
        # Create model directory
        os.makedirs(model_dir, exist_ok=True)
    
    def train_model(self, model: Model, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray, epochs: int = 100,
                   batch_size: int = 64, callbacks: Optional[List[Callback]] = None,
                   model_name: str = 'rul_model') -> tf.keras.callbacks.History:
        """
        Train the model with comprehensive monitoring
        
        Args:
            model: Compiled Keras model
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            epochs: Maximum number of epochs
            batch_size: Training batch size
            callbacks: Optional list of callbacks
            model_name: Name for saving the model
            
        Returns:
            Training history object
        """
        if callbacks is None:
            callbacks = self._create_default_callbacks(model_name, (X_val, y_val))
        
        print("🚀 Starting model training...")
        print(f"   Training samples: {len(X_train)}")
        print(f"   Validation samples: {len(X_val)}")
        print(f"   Batch size: {batch_size}")
        print(f"   Max epochs: {epochs}")
        print(f"   Model name: {model_name}")
        
        # Set random seeds for reproducibility
        np.random.seed(42)
        tf.random.set_seed(42)
        
        # Train model
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1,
            shuffle=True
        )
        
        print("✅ Training completed successfully")
        return history
    
    def _create_default_callbacks(self, model_name: str, 
                                 validation_data: Tuple) -> List[Callback]:
        """Create default callbacks for training"""
        model_path = os.path.join(self.model_dir, f'{model_name}.h5')
        
        callbacks = [
            self.callbacks_creator.create_early_stopping(
                monitor='val_loss',
                patience=20,
                restore_best_weights=True
            ),
            self.callbacks_creator.create_model_checkpoint(
                filepath=model_path,
                monitor='val_loss',
                save_best_only=True
            ),
            self.callbacks_creator.create_lr_scheduler(
                monitor='val_loss',
                factor=0.5,
                patience=10,
                min_lr=1e-7
            ),
            self.callbacks_creator.RULProgressCallback(validation_data)
        ]
        
        return callbacks
    
    def train_with_cross_validation(self, model_builder_fn, X: np.ndarray, y: np.ndarray,
                                   engine_ids: np.ndarray, n_folds: int = 5,
                                   **train_params) -> Dict:
        """
        Train model with cross-validation by engines
        
        Args:
            model_builder_fn: Function that returns a compiled model
            X: Features array
            y: Targets array
            engine_ids: Engine ID array for grouping
            n_folds: Number of CV folds
            **train_params: Additional training parameters
            
        Returns:
            Dictionary with CV results
        """
        unique_engines = np.unique(engine_ids)
        np.random.shuffle(unique_engines)
        
        fold_size = len(unique_engines) // n_folds
        cv_results = {
            'fold_histories': [],
            'fold_scores': [],
            'mean_score': 0,
            'std_score': 0
        }
        
        for fold in range(n_folds):
            print(f"\n🔄 Cross-validation fold {fold + 1}/{n_folds}")
            
            # Split engines for this fold
            start_idx = fold * fold_size
            end_idx = (fold + 1) * fold_size if fold < n_folds - 1 else len(unique_engines)
            
            val_engines = unique_engines[start_idx:end_idx]
            train_engines = np.setdiff1d(unique_engines, val_engines)
            
            # Create train/val splits
            train_mask = np.isin(engine_ids, train_engines)
            val_mask = np.isin(engine_ids, val_engines)
            
            X_train_fold = X[train_mask]
            y_train_fold = y[train_mask]
            X_val_fold = X[val_mask]
            y_val_fold = y[val_mask]
            
            # Build and train model
            model = model_builder_fn()
            history = self.train_model(
                model, X_train_fold, y_train_fold, X_val_fold, y_val_fold,
                model_name=f'cv_fold_{fold}',
                **train_params
            )
            
            # Evaluate fold
            fold_score = min(history.history['val_loss'])
            cv_results['fold_histories'].append(history)
            cv_results['fold_scores'].append(fold_score)
            
            print(f"   Fold {fold + 1} best val_loss: {fold_score:.4f}")
        
        # Calculate CV statistics
        cv_results['mean_score'] = np.mean(cv_results['fold_scores'])
        cv_results['std_score'] = np.std(cv_results['fold_scores'])
        
        print(f"\n📊 Cross-validation results:")
        print(f"   Mean validation loss: {cv_results['mean_score']:.4f} ± {cv_results['std_score']:.4f}")
        
        return cv_results
    
    def get_training_summary(self, history: tf.keras.callbacks.History) -> Dict:
        """
        Get comprehensive training summary
        
        Args:
            history: Training history object
            
        Returns:
            Dictionary with training summary statistics
        """
        summary = {
            'total_epochs': len(history.history['loss']),
            'best_epoch': np.argmin(history.history.get('val_loss', history.history['loss'])) + 1,
            'final_train_loss': history.history['loss'][-1],
            'best_val_loss': min(history.history.get('val_loss', [float('inf')])),
            'training_time_per_epoch': 'Not tracked',  # Could be added with timing callback
            'early_stopped': len(history.history['loss']) < history.params.get('epochs', len(history.history['loss']))
        }
        
        # Add custom metrics if available
        custom_callbacks = [cb for cb in history.model.history.callbacks 
                          if isinstance(cb, CustomCallbacks.RULProgressCallback)]
        
        if custom_callbacks:
            callback = custom_callbacks[0]
            if callback.epoch_metrics:
                last_metrics = callback.epoch_metrics[-1]
                summary.update({
                    'final_nasa_score': last_metrics.get('val_nasa_score', 'N/A'),
                    'final_early_predictions_pct': last_metrics.get('val_early_pct', 'N/A'),
                    'final_late_predictions_pct': last_metrics.get('val_late_pct', 'N/A')
                })
        
        return summary