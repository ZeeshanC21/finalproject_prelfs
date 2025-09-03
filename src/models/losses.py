"""
Custom Loss Functions for RUL Prediction

This module contains custom loss functions specifically designed for 
Remaining Useful Life (RUL) prediction tasks.
"""

import tensorflow as tf
from typing import Callable


class RULLosses:
    """Collection of custom loss functions for RUL prediction"""
    
    @staticmethod
    def asymmetric_loss(late_penalty: float = 10.0, early_penalty: float = 1.0) -> Callable:
        """
        Create asymmetric loss function that penalizes late predictions more heavily
        
        In predictive maintenance, predicting failure too late is much more dangerous
        than predicting it too early.
        
        Args:
            late_penalty: Penalty multiplier for late predictions (predicted < actual)
            early_penalty: Penalty multiplier for early predictions (predicted > actual)
            
        Returns:
            Loss function compatible with Keras
        """
        def loss_function(y_true, y_pred):
            residual = y_true - y_pred  # positive when prediction is late
            
            return tf.reduce_mean(
                tf.where(
                    residual < 0,  # Late prediction (predicted RUL < actual RUL)
                    late_penalty * tf.square(residual),
                    early_penalty * tf.square(residual)  # Early prediction
                )
            )
        
        loss_function.__name__ = f'asymmetric_loss_{late_penalty}_{early_penalty}'
        return loss_function
    
    @staticmethod
    def huber_asymmetric_loss(delta: float = 1.0, late_penalty: float = 5.0) -> Callable:
        """
        Huber loss with asymmetric penalty for RUL prediction
        
        Combines robustness of Huber loss with asymmetric penalty structure
        
        Args:
            delta: Threshold for switching between quadratic and linear loss
            late_penalty: Penalty multiplier for late predictions
            
        Returns:
            Loss function compatible with Keras
        """
        def loss_function(y_true, y_pred):
            residual = y_true - y_pred
            abs_residual = tf.abs(residual)
            
            # Standard Huber loss
            huber = tf.where(
                abs_residual <= delta,
                0.5 * tf.square(residual),
                delta * abs_residual - 0.5 * tf.square(delta)
            )
            
            # Apply asymmetric penalty
            asymmetric_huber = tf.where(
                residual < 0,  # Late prediction
                late_penalty * huber,
                huber  # Early prediction
            )
            
            return tf.reduce_mean(asymmetric_huber)
        
        loss_function.__name__ = f'huber_asymmetric_{delta}_{late_penalty}'
        return loss_function
    
    @staticmethod
    def nasa_scoring_loss(s1: float = 10.0, s2: float = 13.0) -> Callable:
        """
        Loss function based on NASA's asymmetric scoring function
        
        This mirrors the evaluation metric used in NASA C-MAPSS challenge
        
        Args:
            s1: Parameter for late prediction penalty
            s2: Parameter for early prediction penalty
            
        Returns:
            Loss function compatible with Keras
        """
        def loss_function(y_true, y_pred):
            d = y_pred - y_true  # positive when prediction is early
            
            scores = tf.where(
                d < 0,  # Late prediction
                tf.exp(-d / s1) - 1.0,
                tf.exp(d / s2) - 1.0  # Early prediction
            )
            
            return tf.reduce_mean(scores)
        
        loss_function.__name__ = f'nasa_scoring_{s1}_{s2}'
        return loss_function
    
    @staticmethod
    def quantile_loss(quantile: float = 0.5) -> Callable:
        """
        Quantile loss for probabilistic RUL prediction
        
        Args:
            quantile: Quantile level (0.0 to 1.0)
            
        Returns:
            Loss function compatible with Keras
        """
        def loss_function(y_true, y_pred):
            residual = y_true - y_pred
            
            return tf.reduce_mean(
                tf.maximum(quantile * residual, (quantile - 1.0) * residual)
            )
        
        loss_function.__name__ = f'quantile_loss_{quantile}'
        return loss_function
    
    @staticmethod
    def focal_mse_loss(alpha: float = 2.0, gamma: float = 2.0) -> Callable:
        """
        Focal loss adaptation for regression tasks
        
        Focuses learning on hard examples (high error samples)
        
        Args:
            alpha: Scaling factor
            gamma: Focusing parameter
            
        Returns:
            Loss function compatible with Keras
        """
        def loss_function(y_true, y_pred):
            mse = tf.square(y_true - y_pred)
            
            # Normalize error for focal weight calculation
            max_error = tf.reduce_max(mse)
            normalized_error = mse / (max_error + 1e-8)
            
            # Calculate focal weight
            focal_weight = alpha * tf.pow(normalized_error, gamma)
            
            return tf.reduce_mean(focal_weight * mse)
        
        loss_function.__name__ = f'focal_mse_{alpha}_{gamma}'
        return loss_function


class LossSelector:
    """Helper class for selecting and configuring loss functions"""
    
    AVAILABLE_LOSSES = {
        'mse': 'mse',
        'mae': 'mae',
        'asymmetric': RULLosses.asymmetric_loss,
        'huber_asymmetric': RULLosses.huber_asymmetric_loss,
        'nasa_scoring': RULLosses.nasa_scoring_loss,
        'quantile': RULLosses.quantile_loss,
        'focal_mse': RULLosses.focal_mse_loss
    }
    
    @classmethod
    def get_loss_function(cls, loss_type: str, **kwargs) -> Callable:
        """
        Get configured loss function
        
        Args:
            loss_type: Type of loss function
            **kwargs: Loss function parameters
            
        Returns:
            Configured loss function
            
        Raises:
            ValueError: If loss_type is not supported
        """
        if loss_type not in cls.AVAILABLE_LOSSES:
            available = ', '.join(cls.AVAILABLE_LOSSES.keys())
            raise ValueError(f"Loss type '{loss_type}' not supported. Available: {available}")
        
        loss_fn = cls.AVAILABLE_LOSSES[loss_type]
        
        # Return string losses as-is
        if isinstance(loss_fn, str):
            return loss_fn
        
        # Configure custom losses with parameters
        return loss_fn(**kwargs)
    
    @classmethod
    def get_available_losses(cls) -> list:
        """Get list of available loss function types"""
        return list(cls.AVAILABLE_LOSSES.keys())
    
    @classmethod
    def get_default_config(cls, loss_type: str) -> dict:
        """
        Get default configuration for a loss function
        
        Args:
            loss_type: Type of loss function
            
        Returns:
            Dictionary with default parameters
        """
        defaults = {
            'asymmetric': {'late_penalty': 10.0, 'early_penalty': 1.0},
            'huber_asymmetric': {'delta': 1.0, 'late_penalty': 5.0},
            'nasa_scoring': {'s1': 10.0, 's2': 13.0},
            'quantile': {'quantile': 0.5},
            'focal_mse': {'alpha': 2.0, 'gamma': 2.0}
        }
        
        return defaults.get(loss_type, {})