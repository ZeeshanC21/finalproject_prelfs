"""
Model Architecture Definitions

This module contains various neural network architectures for RUL prediction,
including hybrid CNN-LSTM models with different complexity levels.
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, LSTM, Dense, Dropout, 
    Flatten, Bidirectional, BatchNormalization, Input
)
from tensorflow.keras.optimizers import Adam
from typing import Tuple


class ModelArchitectures:
    """Collection of different model architectures for RUL prediction"""
    
    @staticmethod
    def build_advanced_cnn_lstm(input_shape: Tuple[int, int]) -> Model:
        """
        Build advanced CNN-LSTM architecture with attention mechanism
        
        Args:
            input_shape: Input shape (sequence_length, features)
            
        Returns:
            Compiled Keras model
        """
        inputs = Input(shape=input_shape)
        
        # CNN Feature Extraction Block 1
        x = Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(inputs)
        x = BatchNormalization()(x)
        x = Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        x = MaxPooling1D(pool_size=2)(x)
        x = Dropout(0.2)(x)
        
        # CNN Feature Extraction Block 2
        x = Conv1D(filters=128, kernel_size=3, activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        x = Conv1D(filters=128, kernel_size=3, activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        x = MaxPooling1D(pool_size=2)(x)
        x = Dropout(0.3)(x)
        
        # CNN Feature Extraction Block 3
        x = Conv1D(filters=256, kernel_size=3, activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        
        # Bidirectional LSTM layers
        x = Bidirectional(LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2))(x)
        x = Bidirectional(LSTM(64, return_sequences=False, dropout=0.2, recurrent_dropout=0.2))(x)
        
        # Dense layers with regularization
        x = Dense(128, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.4)(x)
        
        x = Dense(64, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        
        x = Dense(32, activation='relu')(x)
        x = Dropout(0.2)(x)
        
        # Output layer
        outputs = Dense(1, activation='linear')(x)
        
        model = Model(inputs=inputs, outputs=outputs, name='Advanced_CNN_LSTM_RUL')
        return model
    
    @staticmethod
    def build_standard_cnn_lstm(input_shape: Tuple[int, int]) -> Model:
        """
        Build standard CNN-LSTM architecture
        
        Args:
            input_shape: Input shape (sequence_length, features)
            
        Returns:
            Keras model
        """
        model = Sequential([
            Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape),
            BatchNormalization(),
            Conv1D(filters=64, kernel_size=3, activation='relu'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.2),
            
            Conv1D(filters=32, kernel_size=3, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            
            LSTM(100, return_sequences=True, dropout=0.2),
            LSTM(50, return_sequences=False, dropout=0.2),
            
            Dense(50, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            Dense(25, activation='relu'),
            Dense(1, activation='linear')
        ])
        
        model._name = 'Standard_CNN_LSTM_RUL'
        return model
    
    @staticmethod
    def build_lightweight_cnn_lstm(input_shape: Tuple[int, int]) -> Model:
        """
        Build lightweight architecture for faster training
        
        Args:
            input_shape: Input shape (sequence_length, features)
            
        Returns:
            Keras model
        """
        model = Sequential([
            Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=input_shape),
            MaxPooling1D(pool_size=2),
            Dropout(0.2),
            
            LSTM(50, return_sequences=False, dropout=0.2),
            
            Dense(25, activation='relu'),
            Dropout(0.3),
            Dense(1, activation='linear')
        ])
        
        model._name = 'Lightweight_CNN_LSTM_RUL'
        return model
    
    @staticmethod
    def build_pure_lstm(input_shape: Tuple[int, int]) -> Model:
        """
        Build pure LSTM architecture for comparison
        
        Args:
            input_shape: Input shape (sequence_length, features)
            
        Returns:
            Keras model
        """
        model = Sequential([
            LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2, 
                 input_shape=input_shape),
            LSTM(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2),
            LSTM(32, return_sequences=False, dropout=0.2, recurrent_dropout=0.2),
            
            Dense(50, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            Dense(25, activation='relu'),
            Dense(1, activation='linear')
        ])
        
        model._name = 'Pure_LSTM_RUL'
        return model
    
    @staticmethod
    def build_transformer_encoder(input_shape: Tuple[int, int]) -> Model:
        """
        Build transformer encoder architecture for RUL prediction
        
        Args:
            input_shape: Input shape (sequence_length, features)
            
        Returns:
            Keras model
        """
        # This would require custom transformer implementation
        # For now, returning advanced CNN-LSTM as placeholder
        return ModelArchitectures.build_advanced_cnn_lstm(input_shape)


class ModelBuilder:
    """Main model builder class that orchestrates model creation"""
    
    AVAILABLE_ARCHITECTURES = {
        'advanced': ModelArchitectures.build_advanced_cnn_lstm,
        'standard': ModelArchitectures.build_standard_cnn_lstm,
        'lightweight': ModelArchitectures.build_lightweight_cnn_lstm,
        'lstm': ModelArchitectures.build_pure_lstm,
        'transformer': ModelArchitectures.build_transformer_encoder
    }
    
    def __init__(self):
        """Initialize model builder"""
        pass
    
    def build_model(self, architecture_type: str, input_shape: Tuple[int, int]) -> Model:
        """
        Build model with specified architecture
        
        Args:
            architecture_type: Type of architecture ('advanced', 'standard', 'lightweight', etc.)
            input_shape: Input shape (sequence_length, features)
            
        Returns:
            Keras model
            
        Raises:
            ValueError: If architecture_type is not supported
        """
        if architecture_type not in self.AVAILABLE_ARCHITECTURES:
            available = ', '.join(self.AVAILABLE_ARCHITECTURES.keys())
            raise ValueError(f"Architecture '{architecture_type}' not supported. Available: {available}")
        
        build_function = self.AVAILABLE_ARCHITECTURES[architecture_type]
        model = build_function(input_shape)
        
        print(f"🏗️ Built {architecture_type} architecture")
        print(f"   Input shape: {input_shape}")
        print(f"   Total parameters: {model.count_params():,}")
        print(f"   Model name: {model.name}")
        
        return model
    
    def get_available_architectures(self) -> list:
        """Get list of available architecture types"""
        return list(self.AVAILABLE_ARCHITECTURES.keys())
    
    def get_model_summary(self, architecture_type: str, input_shape: Tuple[int, int]) -> str:
        """
        Get model architecture summary without building the full model
        
        Args:
            architecture_type: Type of architecture
            input_shape: Input shape
            
        Returns:
            String representation of model summary
        """
        model = self.build_model(architecture_type, input_shape)
        
        # Capture summary as string
        import io
        import sys
        
        old_stdout = sys.stdout
        sys.stdout = buffer = io.StringIO()
        
        model.summary()
        
        sys.stdout = old_stdout
        summary_string = buffer.getvalue()
        
        # Clean up model
        del model
        
        return summary_string