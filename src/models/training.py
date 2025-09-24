"""
Enhanced Model Training Module

This module handles model compilation, training, and callback management
for RUL prediction models, with enhanced support for advanced architectures
like Transformers, Attention models, and Ensemble models.
"""
import warnings
import os
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, 
    Callback, LearningRateScheduler, TensorBoard
)
from tensorflow.keras.optimizers import Adam, RMSprop, SGD, AdamW
from tensorflow.keras.optimizers.schedules import CosineDecay, ExponentialDecay
from tensorflow.keras.models import Model
from typing import List, Dict, Optional, Tuple, Union
import matplotlib.pyplot as plt
import json
from .losses import LossSelector


class AdvancedCallbacks:
    """Enhanced callbacks for advanced model training"""
    
    class RULProgressCallback(Callback):
        """Enhanced progress callback with comprehensive metrics tracking"""
        
        def __init__(self, validation_data: Optional[Tuple] = None, 
                     track_gradients: bool = False,
                     save_predictions: bool = True):
            super().__init__()
            self.validation_data = validation_data
            self.track_gradients = track_gradients
            self.save_predictions = save_predictions
            self.epoch_metrics = []
            self.gradient_norms = []
            self.predictions_history = []
            self.start_time = None
        
        def on_train_begin(self, logs=None):
            self.start_time = time.time()
            print("Training started with enhanced progress tracking...")
        
        def on_epoch_begin(self, epoch, logs=None):
            self.epoch_start_time = time.time()
        
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            epoch_time = time.time() - self.epoch_start_time
            logs['epoch_time'] = epoch_time
            
            # Calculate NASA scoring if validation data is available
            if self.validation_data:
                X_val, y_val = self.validation_data
                y_pred = self.model.predict(X_val, verbose=0).flatten()
                
                # NASA asymmetric score
                d = y_pred - y_val
                nasa_score = np.sum(np.where(d < 0, np.exp(-d/10) - 1, np.exp(d/13) - 1))
                logs['val_nasa_score'] = nasa_score
                
                # Prediction statistics
                early_pct = np.sum(y_pred > y_val) / len(y_val) * 100
                late_pct = np.sum(y_pred < y_val) / len(y_val) * 100
                logs['val_early_pct'] = early_pct
                logs['val_late_pct'] = late_pct
                
                # Additional metrics
                logs['val_rmse'] = np.sqrt(np.mean((y_pred - y_val) ** 2))
                logs['val_mape'] = np.mean(np.abs((y_val - y_pred) / y_val)) * 100
                logs['val_r2'] = 1 - np.sum((y_val - y_pred) ** 2) / np.sum((y_val - np.mean(y_val)) ** 2)
                
                if self.save_predictions and epoch % 10 == 0:  # Save every 10 epochs
                    self.predictions_history.append({
                        'epoch': epoch,
                        'y_true': y_val.copy(),
                        'y_pred': y_pred.copy()
                    })
            
            # Track gradient norms for complex models
            if self.track_gradients:
                gradients = []
                with tf.GradientTape() as tape:
                    if self.validation_data:
                        loss = self.model.compiled_loss(y_val, self.model(X_val, training=True))
                        grads = tape.gradient(loss, self.model.trainable_variables)
                        grad_norm = tf.linalg.global_norm(grads)
                        self.gradient_norms.append(float(grad_norm))
                        logs['gradient_norm'] = float(grad_norm)
            
            self.epoch_metrics.append(logs.copy())
            
            # Print progress for complex models
            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch + 1} - Loss: {logs.get('loss', 0):.4f}, "
                      f"Val Loss: {logs.get('val_loss', 0):.4f}, "
                      f"NASA Score: {logs.get('val_nasa_score', 0):.2f}, "
                      f"Time: {epoch_time:.2f}s")
    
    class WarmupCallback(Callback):
        """Learning rate warmup for Transformer models"""
        
        def __init__(self, warmup_steps: int = 1000, d_model: int = 128):
            super().__init__()
            self.warmup_steps = warmup_steps
            self.d_model = d_model
            self.step = 0
        
        def on_batch_begin(self, batch, logs=None):
            self.step += 1
            lr = self._calculate_lr()
            tf.keras.backend.set_value(self.model.optimizer.learning_rate, lr)
        
        def _calculate_lr(self):
            # Transformer learning rate schedule
            arg1 = 1 / np.sqrt(self.step)
            arg2 = self.step / (self.warmup_steps ** 1.5)
            return (1 / np.sqrt(self.d_model)) * min(arg1, arg2)
    
    class AttentionVisualizationCallback(Callback):
        """Callback to visualize attention weights for interpretability"""
        
        def __init__(self, validation_data: Optional[Tuple] = None, 
                     save_dir: str = "attention_plots", frequency: int = 25):
            super().__init__()
            self.validation_data = validation_data
            self.save_dir = save_dir
            self.frequency = frequency
            os.makedirs(save_dir, exist_ok=True)
        
        def on_epoch_end(self, epoch, logs=None):
            if (epoch + 1) % self.frequency == 0 and self.validation_data:
                try:
                    self._save_attention_visualization(epoch)
                except Exception as e:
                    print(f"Could not save attention visualization: {e}")
        
        def _save_attention_visualization(self, epoch):
            # This would need to be customized based on your specific attention layer
            # Implementation depends on model architecture
            pass
    
    @staticmethod
    def create_early_stopping(monitor: str = 'val_loss', patience: int = 20, 
                             restore_best_weights: bool = True,
                             min_delta: float = 1e-4) -> EarlyStopping:
        return EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=restore_best_weights,
            verbose=1,
            mode='min' if 'loss' in monitor else 'max',
            min_delta=min_delta
        )
    
    @staticmethod
    def create_model_checkpoint(filepath: str, monitor: str = 'val_loss', 
                               save_best_only: bool = True,
                               save_freq: str = 'epoch') -> ModelCheckpoint:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        return ModelCheckpoint(
            filepath=filepath,
            monitor=monitor,
            save_best_only=save_best_only,
            save_weights_only=False,
            verbose=1,
            mode='min' if 'loss' in monitor else 'max',
            save_freq=save_freq
        )
    
    @staticmethod
    def create_lr_scheduler(monitor: str = 'val_loss', factor: float = 0.5, 
                           patience: int = 10, min_lr: float = 1e-7,
                           cooldown: int = 0) -> ReduceLROnPlateau:
        return ReduceLROnPlateau(
            monitor=monitor,
            factor=factor,
            patience=patience,
            min_lr=min_lr,
            verbose=1,
            mode='min' if 'loss' in monitor else 'max',
            cooldown=cooldown
        )
    
    @staticmethod
    def create_cosine_decay_scheduler(initial_learning_rate: float = 0.001,
                                    decay_steps: int = 1000) -> LearningRateScheduler:
        schedule = CosineDecay(
            initial_learning_rate=initial_learning_rate,
            decay_steps=decay_steps
        )
        return LearningRateScheduler(lambda epoch: schedule(epoch), verbose=1)
    
    @staticmethod
    def create_tensorboard(log_dir: str = "logs", update_freq: str = 'epoch',
                          profile_batch: Union[int, str] = 0) -> TensorBoard:
        os.makedirs(log_dir, exist_ok=True)
        return TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True,
            update_freq=update_freq,
            profile_batch=profile_batch
        )


class EnhancedModelCompiler:
    """Enhanced model compiler with support for advanced optimizers and strategies"""
    
    AVAILABLE_OPTIMIZERS = {
        'adam': Adam,
        'adamw': AdamW,  # Better for Transformers
        'rmsprop': RMSprop,
        'sgd': SGD
    }
    
    ARCHITECTURE_CONFIGS = {
        'transformer': {
            'optimizer': 'adamw',
            'learning_rate': 1e-4,
            'clipnorm': 1.0,
            'weight_decay': 0.01,
            'beta_1': 0.9,
            'beta_2': 0.999
        },
        'cnn_lstm_attention': {
            'optimizer': 'adam',
            'learning_rate': 1e-3,
            'clipnorm': 1.0
        },
        'lstm_autoencoder': {
            'optimizer': 'adam',
            'learning_rate': 5e-4,
            'clipnorm': 0.5
        },
        'ensemble': {
            'optimizer': 'adam',
            'learning_rate': 5e-4,
            'clipnorm': 1.0
        },
        'resnet_lstm': {
            'optimizer': 'adam',
            'learning_rate': 1e-3,
            'clipnorm': 1.0
        },
        'multi_branch': {
            'optimizer': 'adam',
            'learning_rate': 1e-3,
            'clipnorm': 0.5
        },
        'hierarchical_rnn': {
            'optimizer': 'adam',
            'learning_rate': 1e-3,
            'clipnorm': 0.5
        }
    }
    
    def __init__(self):
        self.loss_selector = LossSelector()
    
    def compile_model(self, model: Model, architecture_type: str = None,
                     optimizer: str = None, learning_rate: float = None, 
                     loss_type: str = 'mse', loss_params: Optional[Dict] = None, 
                     metrics: Optional[List] = None, clipnorm: Optional[float] = None,
                     **optimizer_kwargs) -> Model:
        """
        Compile model with architecture-specific optimizations
        """
        # Use architecture-specific defaults if available
        if architecture_type and architecture_type in self.ARCHITECTURE_CONFIGS:
            config = self.ARCHITECTURE_CONFIGS[architecture_type].copy()
            
            # Override with explicit parameters
            if optimizer is not None:
                config['optimizer'] = optimizer
            if learning_rate is not None:
                config['learning_rate'] = learning_rate
            if clipnorm is not None:
                config['clipnorm'] = clipnorm
            
            config.update(optimizer_kwargs)
        else:
            # Default configuration
            config = {
                'optimizer': optimizer or 'adam',
                'learning_rate': learning_rate or 0.001,
                'clipnorm': clipnorm
            }
            config.update(optimizer_kwargs)
        
        # Configure optimizer
        optimizer_name = config.pop('optimizer')
        if optimizer_name not in self.AVAILABLE_OPTIMIZERS:
            available = ', '.join(self.AVAILABLE_OPTIMIZERS.keys())
            raise ValueError(f"Optimizer '{optimizer_name}' not supported. Available: {available}")
        
        optimizer_class = self.AVAILABLE_OPTIMIZERS[optimizer_name]
        
        # Handle different optimizer parameters
        if optimizer_name == 'adamw':
            opt = optimizer_class(
                learning_rate=config.pop('learning_rate', 1e-4),
                weight_decay=config.pop('weight_decay', 0.01),
                beta_1=config.pop('beta_1', 0.9),
                beta_2=config.pop('beta_2', 0.999),
                clipnorm=config.pop('clipnorm', None)
            )
        elif optimizer_name in ['adam']:
            opt_params = {
                'learning_rate': config.pop('learning_rate', 1e-3),
                'beta_1': config.pop('beta_1', 0.9),
                'beta_2': config.pop('beta_2', 0.999)
            }
            if config.get('clipnorm') is not None:
                opt_params['clipnorm'] = config.pop('clipnorm')
            opt = optimizer_class(**opt_params)
        else:
            opt = optimizer_class(learning_rate=config.pop('learning_rate', 1e-3))
        
        # Configure loss function
        loss_params = loss_params or self.loss_selector.get_default_config(loss_type)
        loss_fn = self.loss_selector.get_loss_function(loss_type, **loss_params)
        
        # Enhanced metrics for advanced models
        if metrics is None:
            metrics = ['mae', 'mse', 'mape'] if architecture_type in ['transformer', 'ensemble'] else ['mae', 'mse']
        
        # Compile model
        model.compile(
            optimizer=opt,
            loss=loss_fn,
            metrics=metrics
        )
        
        print(f"Model compiled for architecture: {architecture_type or 'generic'}")
        print(f"   Optimizer: {optimizer_name} (lr={opt.learning_rate.numpy() if hasattr(opt.learning_rate, 'numpy') else opt.learning_rate})")
        if hasattr(opt, 'clipnorm') and opt.clipnorm is not None:
            print(f"   Gradient clipping: {opt.clipnorm}")
        print(f"   Loss: {loss_type}")
        print(f"   Metrics: {metrics}")
        
        return model


class EnhancedModelTrainer:
    """Enhanced model trainer with support for advanced architectures and training strategies"""
    
    COMPLEX_ARCHITECTURES = {
        'transformer', 'cnn_lstm_attention', 'lstm_autoencoder', 
        'ensemble', 'resnet_lstm', 'multi_branch', 'hierarchical_rnn'
    }
    
    def __init__(self, model_dir: str = 'models', log_dir: str = 'logs'):
        self.model_dir = model_dir
        self.log_dir = log_dir
        self.compiler = EnhancedModelCompiler()
        self.callbacks_creator = AdvancedCallbacks()
        
        # Create directories
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
    
    def train_model(self, model: Model, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray, 
                   architecture_type: str = None, epochs: int = 100,
                   batch_size: int = None, callbacks: Optional[List[Callback]] = None,
                   model_name: str = 'rul_model', use_tensorboard: bool = True,
                   track_gradients: bool = False, warmup_steps: int = None) -> Tuple[tf.keras.callbacks.History, List[Callback]]:
        """
        Enhanced training with architecture-specific optimizations
        """
        is_complex_model = architecture_type in self.COMPLEX_ARCHITECTURES
        
        # Architecture-specific batch size
        if batch_size is None:
            batch_size = self._get_optimal_batch_size(architecture_type, len(X_train))
        
        # Architecture-specific epochs
        if epochs == 100:  # Default value
            epochs = self._get_optimal_epochs(architecture_type)
        
        if callbacks is None:
            callbacks = self._create_architecture_specific_callbacks(
                architecture_type, model_name, (X_val, y_val), 
                use_tensorboard, track_gradients, warmup_steps
            )
        
        print(f"Starting enhanced training for {architecture_type or 'generic'} model...")
        print(f"   Training samples: {len(X_train):,}")
        print(f"   Validation samples: {len(X_val):,}")
        print(f"   Batch size: {batch_size}")
        print(f"   Max epochs: {epochs}")
        print(f"   Complex model optimizations: {is_complex_model}")
        print(f"   Gradient tracking: {track_gradients}")
        
        # Set random seeds for reproducibility
        np.random.seed(42)
        tf.random.set_seed(42)
        
        # Train model with enhanced monitoring
        start_time = time.time()
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1 if not is_complex_model else 0,  # Reduce verbosity for complex models
            shuffle=True
        )
        
        training_time = time.time() - start_time
        print(f"Training completed in {training_time:.2f} seconds")
        print(f"Average time per epoch: {training_time / len(history.history['loss']):.2f} seconds")
        
        return history, callbacks
    
    def _get_optimal_batch_size(self, architecture_type: str, num_samples: int) -> int:
        """Get optimal batch size based on architecture and data size"""
        batch_size_map = {
            'transformer': min(64, num_samples // 50),
            'cnn_lstm_attention': min(128, num_samples // 30),
            'lstm_autoencoder': min(64, num_samples // 40),
            'ensemble': min(32, num_samples // 60),
            'resnet_lstm': min(128, num_samples // 30),
            'multi_branch': min(64, num_samples // 40),
            'hierarchical_rnn': min(64, num_samples // 40)
        }
        
        batch_size = batch_size_map.get(architecture_type, min(64, num_samples // 30))
        return max(16, batch_size)  # Minimum batch size of 16
    
    def _get_optimal_epochs(self, architecture_type: str) -> int:
        """Get optimal epoch count based on architecture complexity"""
        epoch_map = {
            'transformer': 150,
            'cnn_lstm_attention': 120,
            'lstm_autoencoder': 200,  # Autoencoders need more training
            'ensemble': 100,
            'resnet_lstm': 120,
            'multi_branch': 120,
            'hierarchical_rnn': 130
        }
        
        return epoch_map.get(architecture_type, 100)
    
    def _create_architecture_specific_callbacks(self, architecture_type: str, 
                                               model_name: str, validation_data: Tuple,
                                               use_tensorboard: bool = True,
                                               track_gradients: bool = False,
                                               warmup_steps: int = None) -> List[Callback]:
        """Create callbacks optimized for specific architectures"""
        
        model_path = os.path.join(self.model_dir, f'{model_name}.h5')
        is_complex = architecture_type in self.COMPLEX_ARCHITECTURES
        
        # Base callbacks
        callbacks = []
        
        # Early stopping with architecture-specific patience
        patience_map = {
            'transformer': 25,
            'cnn_lstm_attention': 20,
            'lstm_autoencoder': 30,
            'ensemble': 20,
            'resnet_lstm': 25,
            'multi_branch': 25,
            'hierarchical_rnn': 25
        }
        patience = patience_map.get(architecture_type, 20)
        
        callbacks.extend([
            self.callbacks_creator.create_early_stopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                min_delta=1e-5 if is_complex else 1e-4
            ),
            self.callbacks_creator.create_model_checkpoint(
                filepath=model_path,
                monitor='val_loss',
                save_best_only=True
            )
        ])
        
        # Learning rate scheduling
        if architecture_type == 'transformer' and warmup_steps:
            callbacks.append(AdvancedCallbacks.WarmupCallback(
                warmup_steps=warmup_steps, 
                d_model=128  # Should match model's d_model
            ))
        else:
            lr_patience = patience // 2
            callbacks.append(self.callbacks_creator.create_lr_scheduler(
                monitor='val_loss',
                factor=0.7 if is_complex else 0.5,
                patience=lr_patience,
                min_lr=1e-8 if is_complex else 1e-7,
                cooldown=5 if is_complex else 0
            ))
        
        # Enhanced progress tracking
        callbacks.append(self.callbacks_creator.RULProgressCallback(
            validation_data=validation_data,
            track_gradients=track_gradients,
            save_predictions=True
        ))
        
        # TensorBoard for complex models
        if use_tensorboard and is_complex:
            tb_log_dir = os.path.join(self.log_dir, f'{model_name}_{architecture_type}')
            callbacks.append(self.callbacks_creator.create_tensorboard(
                log_dir=tb_log_dir,
                update_freq='epoch'
            ))
        
        # Attention visualization for attention-based models
        if architecture_type == 'cnn_lstm_attention':
            callbacks.append(AdvancedCallbacks.AttentionVisualizationCallback(
                validation_data=validation_data,
                save_dir=os.path.join(self.log_dir, f'{model_name}_attention'),
                frequency=50
            ))
        
        return callbacks
    
    def train_with_cross_validation(self, model_builder_fn, X: np.ndarray, y: np.ndarray,
                                   engine_ids: np.ndarray, architecture_type: str = None,
                                   n_folds: int = 5, **train_params) -> Dict:
        """Enhanced cross-validation with architecture-specific optimizations"""
        
        np.random.seed(42)
        unique_engines = np.unique(engine_ids)
        np.random.shuffle(unique_engines)
        
        fold_size = len(unique_engines) // n_folds
        cv_results = {
            'architecture_type': architecture_type,
            'fold_histories': [],
            'fold_callbacks': [],
            'fold_scores': [],
            'fold_nasa_scores': [],
            'fold_training_times': [],
            'mean_score': 0,
            'std_score': 0,
            'mean_nasa_score': 0,
            'std_nasa_score': 0,
            'total_training_time': 0
        }
        
        total_start_time = time.time()
        
        for fold in range(n_folds):
            print(f"\n{'='*60}")
            print(f"Cross-validation fold {fold + 1}/{n_folds} ({architecture_type or 'generic'})")
            print(f"{'='*60}")
            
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
            
            print(f"   Train engines: {len(train_engines)}, Val engines: {len(val_engines)}")
            print(f"   Train samples: {len(X_train_fold)}, Val samples: {len(X_val_fold)}")
            
            # Build and train model
            fold_start_time = time.time()
            model = model_builder_fn()
            history, callbacks = self.train_model(
                model, X_train_fold, y_train_fold, X_val_fold, y_val_fold,
                architecture_type=architecture_type,
                model_name=f'cv_fold_{fold}_{architecture_type or "generic"}',
                **train_params
            )
            fold_time = time.time() - fold_start_time
            
            # Evaluate fold
            fold_score = min(history.history['val_loss'])
            
            # Get NASA score from callbacks
            nasa_score = None
            progress_callbacks = [cb for cb in callbacks 
                                if isinstance(cb, AdvancedCallbacks.RULProgressCallback)]
            if progress_callbacks and progress_callbacks[0].epoch_metrics:
                last_metrics = progress_callbacks[0].epoch_metrics[-1]
                nasa_score = last_metrics.get('val_nasa_score')
            
            cv_results['fold_histories'].append(history)
            cv_results['fold_callbacks'].append(callbacks)
            cv_results['fold_scores'].append(fold_score)
            cv_results['fold_nasa_scores'].append(nasa_score)
            cv_results['fold_training_times'].append(fold_time)
            
            print(f"   Fold {fold + 1} Results:")
            print(f"     Best val_loss: {fold_score:.6f}")
            if nasa_score:
                print(f"     NASA Score: {nasa_score:.2f}")
            print(f"     Training time: {fold_time:.1f} seconds")
        
        cv_results['total_training_time'] = time.time() - total_start_time
        
        # Calculate CV statistics
        cv_results['mean_score'] = np.mean(cv_results['fold_scores'])
        cv_results['std_score'] = np.std(cv_results['fold_scores'])
        
        valid_nasa_scores = [s for s in cv_results['fold_nasa_scores'] if s is not None]
        if valid_nasa_scores:
            cv_results['mean_nasa_score'] = np.mean(valid_nasa_scores)
            cv_results['std_nasa_score'] = np.std(valid_nasa_scores)
        
        print(f"\n{'='*60}")
        print(f"CROSS-VALIDATION RESULTS ({architecture_type or 'generic'})")
        print(f"{'='*60}")
        print(f"Mean validation loss: {cv_results['mean_score']:.6f} ± {cv_results['std_score']:.6f}")
        if valid_nasa_scores:
            print(f"Mean NASA score: {cv_results['mean_nasa_score']:.2f} ± {cv_results['std_nasa_score']:.2f}")
        print(f"Total training time: {cv_results['total_training_time']:.1f} seconds")
        print(f"Average time per fold: {np.mean(cv_results['fold_training_times']):.1f} seconds")
        
        return cv_results
    
    def get_enhanced_training_summary(self, history: tf.keras.callbacks.History, 
                                    callbacks: List[Callback],
                                    architecture_type: str = None) -> Dict:
        """Get comprehensive training summary with architecture-specific metrics"""
        
        summary = {
            'architecture_type': architecture_type,
            'total_epochs': len(history.history['loss']),
            'best_epoch': np.argmin(history.history.get('val_loss', history.history['loss'])) + 1,
            'final_train_loss': history.history['loss'][-1],
            'best_val_loss': min(history.history.get('val_loss', [float('inf')])),
            'final_val_loss': history.history.get('val_loss', [0])[-1],
            'early_stopped': len(history.history['loss']) < history.params.get('epochs', len(history.history['loss'])),
            'improvement_rate': 0,
            'convergence_epoch': None
        }
        
        # Calculate improvement rate
        if len(history.history['val_loss']) > 10:
            early_loss = np.mean(history.history['val_loss'][:5])
            late_loss = np.mean(history.history['val_loss'][-5:])
            summary['improvement_rate'] = (early_loss - late_loss) / early_loss * 100
        
        # Find convergence point
        val_losses = history.history.get('val_loss', [])
        if val_losses:
            # Find epoch where loss stops improving significantly
            min_loss = min(val_losses)
            for i, loss in enumerate(val_losses):
                if abs(loss - min_loss) / min_loss < 0.01:  # Within 1% of minimum
                    summary['convergence_epoch'] = i + 1
                    break
        
        # Extract metrics from custom callbacks
        progress_callbacks = [cb for cb in callbacks 
                            if isinstance(cb, AdvancedCallbacks.RULProgressCallback)]
        
        if progress_callbacks:
            callback = progress_callbacks[0]
            if callback.epoch_metrics:
                last_metrics = callback.epoch_metrics[-1]
                summary.update({
                    'final_nasa_score': last_metrics.get('val_nasa_score', 'N/A'),
                    'final_early_predictions_pct': last_metrics.get('val_early_pct', 'N/A'),
                    'final_late_predictions_pct': last_metrics.get('val_late_pct', 'N/A'),
                    'final_rmse': last_metrics.get('val_rmse', 'N/A'),
                    'final_mape': last_metrics.get('val_mape', 'N/A'),
                    'final_r2': last_metrics.get('val_r2', 'N/A'),
                    'avg_epoch_time': np.mean([m.get('epoch_time', 0) for m in callback.epoch_metrics]),
                    'total_training_time': sum([m.get('epoch_time', 0) for m in callback.epoch_metrics])
                })
                
                # Gradient norm statistics for complex models
                if callback.gradient_norms:
                    summary.update({
                        'avg_gradient_norm': np.mean(callback.gradient_norms),
                        'max_gradient_norm': np.max(callback.gradient_norms),
                        'gradient_stability': np.std(callback.gradient_norms)
                    })
                
                # Performance trends
                if len(callback.epoch_metrics) >= 10:
                    recent_losses = [m.get('val_loss', float('inf')) for m in callback.epoch_metrics[-10:]]
                    early_losses = [m.get('val_loss', float('inf')) for m in callback.epoch_metrics[:10]]
                    
                    if recent_losses and early_losses:
                        summary['recent_avg_loss'] = np.mean(recent_losses)
                        summary['early_avg_loss'] = np.mean(early_losses)
                        summary['loss_trend'] = 'improving' if np.mean(recent_losses) < np.mean(early_losses) else 'stable'
        
        return summary
    
    def compare_architectures(self, architectures: List[str], model_builder_fns: Dict,
                            X_train: np.ndarray, y_train: np.ndarray,
                            X_val: np.ndarray, y_val: np.ndarray,
                            quick_comparison: bool = False) -> Dict:
        """Compare multiple architectures on the same dataset"""
        
        comparison_results = {}
        epochs = 50 if quick_comparison else 100
        
        print(f"\n{'='*80}")
        print(f"ARCHITECTURE COMPARISON ({'Quick' if quick_comparison else 'Full'} Training)")
        print(f"{'='*80}")
        
        for arch_name in architectures:
            if arch_name not in model_builder_fns:
                print(f"Warning: No builder function provided for {arch_name}")
                continue
            
            print(f"\nTraining {arch_name}...")
            try:
                model = model_builder_fns[arch_name]()
                
                # Compile with architecture-specific settings
                model = self.compiler.compile_model(model, architecture_type=arch_name)
                
                start_time = time.time()
                history, callbacks = self.train_model(
                    model, X_train, y_train, X_val, y_val,
                    architecture_type=arch_name,
                    epochs=epochs,
                    model_name=f'comparison_{arch_name}',
                    use_tensorboard=False,  # Disable for comparison
                    track_gradients=False
                )
                training_time = time.time() - start_time
                
                # Get comprehensive summary
                summary = self.get_enhanced_training_summary(history, callbacks, arch_name)
                summary['training_time'] = training_time
                summary['model_params'] = model.count_params()
                
                comparison_results[arch_name] = summary
                
                print(f"  ✓ {arch_name}: Val Loss = {summary['best_val_loss']:.6f}, "
                      f"NASA Score = {summary.get('final_nasa_score', 'N/A')}, "
                      f"Time = {training_time:.1f}s")
                
            except Exception as e:
                print(f"  ✗ {arch_name}: Failed with error: {e}")
                comparison_results[arch_name] = {'error': str(e)}
        
        # Generate comparison report
        self._generate_comparison_report(comparison_results)
        
        return comparison_results
    
    def _generate_comparison_report(self, results: Dict) -> None:
        """Generate a comprehensive comparison report"""
        
        successful_results = {k: v for k, v in results.items() if 'error' not in v}
        
        if not successful_results:
            print("No successful training runs to compare.")
            return
        
        print(f"\n{'='*80}")
        print("ARCHITECTURE COMPARISON REPORT")
        print(f"{'='*80}")
        
        # Sort by validation loss
        sorted_by_loss = sorted(successful_results.items(), 
                              key=lambda x: x[1]['best_val_loss'])
        
        print(f"\n RANKING BY VALIDATION LOSS:")
        print(f"{'Rank':<4} {'Architecture':<20} {'Val Loss':<12} {'NASA Score':<12} {'Params':<12} {'Time (s)':<10}")
        print("-" * 80)
        
        for rank, (arch, result) in enumerate(sorted_by_loss, 1):
            nasa_score = result.get('final_nasa_score', 'N/A')
            nasa_str = f"{nasa_score:.1f}" if isinstance(nasa_score, (int, float)) else str(nasa_score)
            
            print(f"{rank:<4} {arch:<20} {result['best_val_loss']:<12.6f} "
                  f"{nasa_str:<12} {result['model_params']:<12,} "
                  f"{result.get('training_time', 0):<10.1f}")
        
        # Best performer analysis
        best_arch, best_result = sorted_by_loss[0]
        print(f"\n BEST PERFORMER: {best_arch}")
        print(f"   • Validation Loss: {best_result['best_val_loss']:.6f}")
        print(f"   • NASA Score: {best_result.get('final_nasa_score', 'N/A')}")
        print(f"   • R² Score: {best_result.get('final_r2', 'N/A')}")
        print(f"   • Training Time: {best_result.get('training_time', 0):.1f} seconds")
        print(f"   • Model Parameters: {best_result['model_params']:,}")
        print(f"   • Converged at Epoch: {best_result.get('convergence_epoch', 'N/A')}")
        
        # Speed analysis
        if len(successful_results) > 1:
            fastest_arch = min(successful_results.items(), 
                             key=lambda x: x[1].get('training_time', float('inf')))
            print(f"\n FASTEST TRAINING: {fastest_arch[0]}")
            print(f"   • Training Time: {fastest_arch[1].get('training_time', 0):.1f} seconds")
            
            # Efficiency score (performance/time)
            efficiency_scores = {}
            for arch, result in successful_results.items():
                val_loss = result['best_val_loss']
                time_taken = result.get('training_time', 1)
                efficiency_scores[arch] = 1 / (val_loss * time_taken)  # Higher is better
            
            most_efficient = max(efficiency_scores.items(), key=lambda x: x[1])
            print(f"\n  MOST EFFICIENT: {most_efficient[0]}")
            print(f"   • Efficiency Score: {most_efficient[1]:.6f}")
        
        # Recommendations
        print(f"\n RECOMMENDATIONS:")
        
        if best_result['best_val_loss'] < 0.01:
            print(f"   • {best_arch} shows excellent performance - recommend for production")
        elif best_result['best_val_loss'] < 0.05:
            print(f"   • {best_arch} shows good performance - suitable for most applications")
        else:
            print(f"   • Consider ensemble methods or hyperparameter tuning")
        
        # Architecture-specific recommendations
        complex_models = [arch for arch in successful_results.keys() 
                         if arch in self.COMPLEX_ARCHITECTURES]
        if complex_models:
            best_complex = min([(arch, successful_results[arch]['best_val_loss']) 
                              for arch in complex_models], key=lambda x: x[1])
            print(f"   • Best complex model: {best_complex[0]} (loss: {best_complex[1]:.6f})")
        
        print(f"   • For real-time applications: Consider lightweight or standard models")
        print(f"   • For maximum accuracy: Consider ensemble methods")
        print(f"   • For interpretability: Use attention-based models")
    
    def save_training_artifacts(self, model_name: str, history: tf.keras.callbacks.History,
                               callbacks: List[Callback], summary: Dict) -> None:
        """Save comprehensive training artifacts"""
        
        artifacts_dir = os.path.join(self.model_dir, f"{model_name}_artifacts")
        os.makedirs(artifacts_dir, exist_ok=True)
        
        # Save training history
        history_path = os.path.join(artifacts_dir, "training_history.json")
        history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
        with open(history_path, 'w') as f:
            json.dump(history_dict, f, indent=2)
        
        # Save training summary
        summary_path = os.path.join(artifacts_dir, "training_summary.json")
        serializable_summary = {}
        for k, v in summary.items():
            if isinstance(v, (np.integer, np.floating)):
                serializable_summary[k] = float(v)
            elif isinstance(v, np.ndarray):
                serializable_summary[k] = v.tolist()
            else:
                serializable_summary[k] = v
        
        with open(summary_path, 'w') as f:
            json.dump(serializable_summary, f, indent=2)
        
        # Save training plots
        self._save_training_plots(history, artifacts_dir)
        
        # Save callback-specific data
        progress_callbacks = [cb for cb in callbacks 
                            if isinstance(cb, AdvancedCallbacks.RULProgressCallback)]
        if progress_callbacks:
            callback_data = progress_callbacks[0].epoch_metrics
            callback_path = os.path.join(artifacts_dir, "epoch_metrics.json")
            with open(callback_path, 'w') as f:
                json.dump(callback_data, f, indent=2)
        
        print(f"Training artifacts saved to: {artifacts_dir}")
    
    def _save_training_plots(self, history: tf.keras.callbacks.History, save_dir: str) -> None:
        """Generate and save training visualization plots"""
        
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # Loss plot
            axes[0, 0].plot(history.history['loss'], label='Training Loss')
            if 'val_loss' in history.history:
                axes[0, 0].plot(history.history['val_loss'], label='Validation Loss')
            axes[0, 0].set_title('Model Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # MAE plot
            if 'mae' in history.history:
                axes[0, 1].plot(history.history['mae'], label='Training MAE')
                if 'val_mae' in history.history:
                    axes[0, 1].plot(history.history['val_mae'], label='Validation MAE')
                axes[0, 1].set_title('Mean Absolute Error')
                axes[0, 1].set_xlabel('Epoch')
                axes[0, 1].set_ylabel('MAE')
                axes[0, 1].legend()
                axes[0, 1].grid(True, alpha=0.3)
            
            # Learning rate plot (if available)
            if 'lr' in history.history:
                axes[1, 0].plot(history.history['lr'])
                axes[1, 0].set_title('Learning Rate Schedule')
                axes[1, 0].set_xlabel('Epoch')
                axes[1, 0].set_ylabel('Learning Rate')
                axes[1, 0].set_yscale('log')
                axes[1, 0].grid(True, alpha=0.3)
            
            # NASA Score plot (if available)
            nasa_scores = []
            for key in history.history:
                if 'nasa_score' in key.lower():
                    nasa_scores = history.history[key]
                    break
            
            if nasa_scores:
                axes[1, 1].plot(nasa_scores, color='red')
                axes[1, 1].set_title('NASA Asymmetric Score')
                axes[1, 1].set_xlabel('Epoch')
                axes[1, 1].set_ylabel('NASA Score')
                axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, 'training_plots.png'), 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
        except ImportError:
            print("Matplotlib not available - skipping plot generation")
        except Exception as e:
            print(f"Error generating plots: {e}")


# Enhanced usage example with all new features
class TrainingPipeline:
    """Complete training pipeline for aircraft engine RUL prediction"""
    
    def __init__(self, model_dir: str = 'models', log_dir: str = 'logs'):
        self.trainer = EnhancedModelTrainer(model_dir, log_dir)
    
    def run_comprehensive_training(self, model_builder_fns: Dict, X_train: np.ndarray, 
                                 y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
                                 architectures_to_test: List[str] = None) -> Dict:
        """Run comprehensive training pipeline with multiple architectures"""
        
        if architectures_to_test is None:
            architectures_to_test = ['standard', 'transformer', 'cnn_lstm_attention', 'ensemble']
        
        results = {}
        
        print(f"\n STARTING COMPREHENSIVE TRAINING PIPELINE")
        print(f"Architectures to test: {', '.join(architectures_to_test)}")
        
        # Individual training for each architecture
        for arch in architectures_to_test:
            if arch not in model_builder_fns:
                continue
                
            print(f"\n{'='*60}")
            print(f"Training {arch.upper()} Architecture")
            print(f"{'='*60}")
            
            try:
                model = model_builder_fns[arch]()
                compiled_model = self.trainer.compiler.compile_model(
                    model, architecture_type=arch
                )
                
                history, callbacks = self.trainer.train_model(
                    compiled_model, X_train, y_train, X_val, y_val,
                    architecture_type=arch,
                    model_name=f'production_{arch}',
                    use_tensorboard=True,
                    track_gradients=True if arch in ['transformer', 'ensemble'] else False
                )
                
                summary = self.trainer.get_enhanced_training_summary(
                    history, callbacks, arch
                )
                
                # Save artifacts
                self.trainer.save_training_artifacts(
                    f'production_{arch}', history, callbacks, summary
                )
                
                results[arch] = {
                    'history': history,
                    'callbacks': callbacks,
                    'summary': summary,
                    'model': compiled_model
                }
                
            except Exception as e:
                print(f" Failed to train {arch}: {e}")
                results[arch] = {'error': str(e)}
        
        # Generate final recommendations
        self._generate_final_recommendations(results)
        
        return results
    
    def _generate_final_recommendations(self, results: Dict) -> None:
        """Generate final deployment recommendations"""
        
        successful_results = {k: v for k, v in results.items() if 'error' not in v}
        
        if not successful_results:
            return
        
        print(f"\n{'='*80}")
        print(" FINAL DEPLOYMENT RECOMMENDATIONS")
        print(f"{'='*80}")
        
        # Find best overall model
        best_model = min(successful_results.items(), 
                        key=lambda x: x[1]['summary']['best_val_loss'])
        
        print(f"\n RECOMMENDED FOR PRODUCTION: {best_model[0].upper()}")
        print(f"   • Validation Loss: {best_model[1]['summary']['best_val_loss']:.6f}")
        print(f"   • NASA Score: {best_model[1]['summary'].get('final_nasa_score', 'N/A')}")
        print(f"   • Parameters: {best_model[1]['model'].count_params():,}")
        
        # Deployment considerations
        print(f"\n DEPLOYMENT CONSIDERATIONS:")
        print(f"   • Model size: {best_model[1]['model'].count_params():,} parameters")
        print(f"   • Expected inference time: {'Fast' if best_model[1]['model'].count_params() < 1e6 else 'Moderate'}")
        print(f"   • Memory requirements: {'Low' if best_model[1]['model'].count_params() < 5e5 else 'Moderate'}")
        print(f"   • Suitable for real-time: {'Yes' if best_model[0] in ['lightweight', 'standard'] else 'With optimization'}")
        
        print(f"\n NEXT STEPS:")
        print(f"   1. Fine-tune hyperparameters for {best_model[0]}")
        print(f"   2. Run extended validation on test set")
        print(f"   3. Implement model monitoring and drift detection")
        print(f"   4. Set up automated retraining pipeline")
        print(f"   5. Deploy with A/B testing framework")


# Example usage demonstrating all new features
if __name__ == "__main__":
    # Initialize enhanced training pipeline
    pipeline = TrainingPipeline(model_dir='enhanced_models', log_dir='enhanced_logs')
    
    # Example model builder functions (would be imported from your architectures module)
    model_builders = {
        'transformer': lambda: None,  # ModelArchitectures.build_transformer_model((50, 14)),
        'cnn_lstm_attention': lambda: None,  # ModelArchitectures.build_cnn_lstm_attention((50, 14)),
        'ensemble': lambda: None,  # ModelArchitectures.build_ensemble_model((50, 14))
    }
    
    # Run comprehensive training (example with dummy data)
    print("Enhanced Model Training Module loaded successfully!")
    print("\nNew features include:")
    print("✓ Architecture-specific optimizations")
    print("✓ Advanced callbacks with gradient tracking")
    print("✓ Warmup scheduling for Transformers")
    print("✓ Enhanced cross-validation")
    print("✓ Comprehensive model comparison")
    print("✓ Training artifacts and visualization")
    print("✓ Production deployment recommendations")