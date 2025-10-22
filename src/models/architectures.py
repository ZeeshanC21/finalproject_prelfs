"""
Enhanced Model Architecture Definitions

This module contains various neural network architectures for RUL prediction,
including hybrid CNN-LSTM, Transformer-based, Attention-based, and other advanced models
specifically designed for aircraft engine predictive maintenance.
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, LSTM, GRU, Dense, Dropout,
    Flatten, Bidirectional, BatchNormalization, Input,
    MultiHeadAttention, LayerNormalization, GlobalAveragePooling1D,
    Add, Concatenate, Reshape, RepeatVector, TimeDistributed,
    Attention, AdditiveAttention
)
from typing import Tuple, Optional
import numpy as np


class AttentionLayer(tf.keras.layers.Layer):
    """Custom attention layer for CNN-LSTM models"""
    
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        
    def build(self, input_shape):
        self.W = self.add_weight(
            shape=(input_shape[-1], input_shape[-1]),
            initializer='random_normal',
            trainable=True,
            name='attention_weight'
        )
        self.b = self.add_weight(
            shape=(input_shape[-1],),
            initializer='zeros',
            trainable=True,
            name='attention_bias'
        )
        self.u = self.add_weight(
            shape=(input_shape[-1],),
            initializer='random_normal',
            trainable=True,
            name='attention_context'
        )
        super(AttentionLayer, self).build(input_shape)
        
    def call(self, inputs):
        # inputs shape: (batch_size, time_steps, features)
        uit = tf.nn.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        ait = tf.tensordot(uit, self.u, axes=1)
        ait = tf.nn.softmax(ait, axis=1)
        ait = tf.expand_dims(ait, axis=-1)
        weighted_input = inputs * ait
        return tf.reduce_sum(weighted_input, axis=1)


class PositionalEncoding(tf.keras.layers.Layer):
    """Positional encoding for Transformer models"""
    
    def __init__(self, max_len=5000, d_model=128, **kwargs):
        super(PositionalEncoding, self).__init__(**kwargs)
        self.max_len = max_len
        self.d_model = d_model
        
    def build(self, input_shape):
        self.pos_encoding = self.add_weight(
            shape=(self.max_len, self.d_model),
            initializer='zeros',
            trainable=False,
            name='pos_encoding'
        )
        
        # Create positional encoding
        position = np.arange(self.max_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, self.d_model, 2) * -(np.log(10000.0) / self.d_model))
        
        pe = np.zeros((self.max_len, self.d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        
        self.pos_encoding.assign(pe)
        super(PositionalEncoding, self).build(input_shape)
        
    def call(self, inputs):
        seq_len = tf.shape(inputs)[1]
        return inputs + self.pos_encoding[:seq_len, :]


class ModelArchitectures:
    """Collection of different model architectures for RUL prediction"""
    
    ##Advanced_CNN_LSTM
    @staticmethod
    def build_advanced_cnn_lstm(input_shape: Tuple[int, int]) -> Model:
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
    def build_hybrid_cnn_bilstm_gru(input_shape: Tuple[int, int]) -> Model:
        inputs = Input(shape=input_shape)
        
        # 1. CNN Block for Feature Extraction
        x = Conv1D(filters=128, kernel_size=5, activation='relu', padding='same')(inputs)
        x = BatchNormalization()(x)
        x = Conv1D(filters=128, kernel_size=5, activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        x = MaxPooling1D(pool_size=2)(x)
        x = Dropout(0.3)(x)
        
        # 2. Bidirectional LSTM Layer
        x = Bidirectional(LSTM(256, return_sequences=True, dropout=0.3, recurrent_dropout=0.3),
                          name='bi_lstm_layer')(x)
        
        # 3. GRU Layer for final sequence processing
        x = GRU(128, return_sequences=False, dropout=0.3, recurrent_dropout=0.3,
                name='gru_layer')(x)
        
        # 4. Dense Regression Head
        x = Dense(128, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.4)(x)
        
        x = Dense(64, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        
        outputs = Dense(1, activation='linear', name='output_layer')(x)
        
        model = Model(inputs=inputs, outputs=outputs, name='Hybrid_CNN_BiLSTM_GRU_RUL')
        return model
    
    # NEW ADVANCED MODELS
    
    @staticmethod
    def build_transformer_model(input_shape: Tuple[int, int], 
                              d_model: int = 128, 
                              num_heads: int = 8, 
                              num_blocks: int = 4) -> Model:
        """Transformer model for RUL prediction"""
        inputs = Input(shape=input_shape)
        
        # Project input to d_model dimensions
        x = Dense(d_model)(inputs)
        
        # Add positional encoding
        x = PositionalEncoding(max_len=input_shape[0], d_model=d_model)(x)
        
        # Transformer blocks
        for i in range(num_blocks):
            # Multi-head attention
            attention_output = MultiHeadAttention(
                num_heads=num_heads, 
                key_dim=d_model//num_heads,
                name=f'multihead_attention_{i}'
            )(x, x)
            attention_output = Dropout(0.1)(attention_output)
            x = Add()([x, attention_output])
            x = LayerNormalization()(x)
            
            # Feed forward network
            ff_output = Dense(d_model * 4, activation='relu')(x)
            ff_output = Dense(d_model)(ff_output)
            ff_output = Dropout(0.1)(ff_output)
            x = Add()([x, ff_output])
            x = LayerNormalization()(x)
        
        # Global pooling and output
        x = GlobalAveragePooling1D()(x)
        x = Dense(128, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        x = Dense(64, activation='relu')(x)
        x = Dropout(0.2)(x)
        outputs = Dense(1, activation='linear')(x)
        
        model = Model(inputs=inputs, outputs=outputs, name='Transformer_RUL')
        return model
    
    @staticmethod
    def build_cnn_lstm_attention(input_shape: Tuple[int, int]) -> Model:
        """CNN-LSTM with attention mechanism"""
        inputs = Input(shape=input_shape)
        
        # CNN feature extraction
        x = Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(inputs)
        x = BatchNormalization()(x)
        x = Conv1D(filters=128, kernel_size=3, activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        x = MaxPooling1D(pool_size=2)(x)
        x = Dropout(0.2)(x)
        
        # LSTM layers with return_sequences=True for attention
        x = LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)(x)
        x = LSTM(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)(x)
        
        # Custom attention layer
        attention_output = AttentionLayer()(x)
        
        # Dense layers
        x = Dense(128, activation='relu')(attention_output)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        x = Dense(64, activation='relu')(x)
        x = Dropout(0.2)(x)
        outputs = Dense(1, activation='linear')(x)
        
        model = Model(inputs=inputs, outputs=outputs, name='CNN_LSTM_Attention_RUL')
        return model
    
    @staticmethod
    def build_lstm_autoencoder(input_shape: Tuple[int, int], encoding_dim: int = 32) -> Model:
        """LSTM Autoencoder for anomaly detection and RUL prediction"""
        inputs = Input(shape=input_shape)
        
        # Encoder
        encoded = LSTM(128, return_sequences=True, dropout=0.2)(inputs)
        encoded = LSTM(64, return_sequences=True, dropout=0.2)(encoded)
        encoded = LSTM(encoding_dim, return_sequences=False, dropout=0.2, name='bottleneck')(encoded)
        
        # Repeat encoded vector for decoder
        decoded = RepeatVector(input_shape[0])(encoded)
        
        # Decoder
        decoded = LSTM(encoding_dim, return_sequences=True, dropout=0.2)(decoded)
        decoded = LSTM(64, return_sequences=True, dropout=0.2)(decoded)
        decoded = LSTM(128, return_sequences=True, dropout=0.2)(decoded)
        decoded = TimeDistributed(Dense(input_shape[1]))(decoded)
        
        # Autoencoder model
        autoencoder = Model(inputs, decoded, name='LSTM_Autoencoder_Reconstruction')
        
        # RUL prediction branch using encoded features
        rul_output = Dense(64, activation='relu')(encoded)
        rul_output = BatchNormalization()(rul_output)
        rul_output = Dropout(0.3)(rul_output)
        rul_output = Dense(32, activation='relu')(rul_output)
        rul_output = Dropout(0.2)(rul_output)
        rul_output = Dense(1, activation='linear')(rul_output)
        
        # Combined model for RUL prediction
        rul_model = Model(inputs, rul_output, name='LSTM_Autoencoder_RUL')
        
        return rul_model
    
    @staticmethod
    def build_resnet_lstm(input_shape: Tuple[int, int]) -> Model:
        """ResNet-LSTM with residual connections"""
        inputs = Input(shape=input_shape)
        
        # Initial conv layer
        x = Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(inputs)
        x = BatchNormalization()(x)
        
        # Residual blocks
        for i in range(3):
            # Residual block
            residual = x
            x = Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(x)
            x = BatchNormalization()(x)
            x = Conv1D(filters=64, kernel_size=3, padding='same')(x)
            x = BatchNormalization()(x)
            x = Add()([x, residual])
            x = tf.keras.layers.Activation('relu')(x)
            x = Dropout(0.2)(x)
        
        # LSTM layers
        x = LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)(x)
        x = LSTM(64, return_sequences=False, dropout=0.2, recurrent_dropout=0.2)(x)
        
        # Output layers
        x = Dense(128, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        x = Dense(64, activation='relu')(x)
        x = Dropout(0.2)(x)
        outputs = Dense(1, activation='linear')(x)
        
        model = Model(inputs=inputs, outputs=outputs, name='ResNet_LSTM_RUL')
        return model
    
    @staticmethod
    def build_multi_branch_cnn_lstm(input_shape: Tuple[int, int]) -> Model:
        """Multi-branch CNN-LSTM for processing different aspects of sensor data"""
        inputs = Input(shape=input_shape)
        
        # Branch 1: Short-term patterns (small kernel)
        branch1 = Conv1D(filters=32, kernel_size=3, activation='relu', padding='same')(inputs)
        branch1 = BatchNormalization()(branch1)
        branch1 = MaxPooling1D(pool_size=2)(branch1)
        branch1 = LSTM(64, return_sequences=False, dropout=0.2)(branch1)
        
        # Branch 2: Medium-term patterns (medium kernel)
        branch2 = Conv1D(filters=32, kernel_size=5, activation='relu', padding='same')(inputs)
        branch2 = BatchNormalization()(branch2)
        branch2 = MaxPooling1D(pool_size=2)(branch2)
        branch2 = LSTM(64, return_sequences=False, dropout=0.2)(branch2)
        
        # Branch 3: Long-term patterns (large kernel)
        branch3 = Conv1D(filters=32, kernel_size=7, activation='relu', padding='same')(inputs)
        branch3 = BatchNormalization()(branch3)
        branch3 = MaxPooling1D(pool_size=2)(branch3)
        branch3 = LSTM(64, return_sequences=False, dropout=0.2)(branch3)
        
        # Combine branches
        merged = Concatenate()([branch1, branch2, branch3])
        
        # Final processing
        x = Dense(128, activation='relu')(merged)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        x = Dense(64, activation='relu')(x)
        x = Dropout(0.2)(x)
        outputs = Dense(1, activation='linear')(x)
        
        model = Model(inputs=inputs, outputs=outputs, name='MultiBranch_CNN_LSTM_RUL')
        return model
    
    @staticmethod
    def build_hierarchical_rnn(input_shape: Tuple[int, int]) -> Model:
        """Hierarchical RNN for multi-scale temporal modeling"""
        inputs = Input(shape=input_shape)
        
        # Low-level RNN (processes individual time steps)
        x = LSTM(64, return_sequences=True, dropout=0.2, name='low_level_rnn')(inputs)
        
        # Reshape for hierarchical processing (group time steps)
        # This is a simplified version - in practice, you might want more sophisticated grouping
        x = BatchNormalization()(x)
        x = Dropout(0.2)(x)
        
        # High-level RNN (processes groups of time steps)
        x = LSTM(128, return_sequences=True, dropout=0.2, name='high_level_rnn')(x)
        x = LSTM(64, return_sequences=False, dropout=0.2)(x)
        
        # Output layers
        x = Dense(128, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        x = Dense(64, activation='relu')(x)
        x = Dropout(0.2)(x)
        outputs = Dense(1, activation='linear')(x)
        
        model = Model(inputs=inputs, outputs=outputs, name='Hierarchical_RNN_RUL')
        return model
    
    @staticmethod
    def build_ensemble_model(input_shape: Tuple[int, int]) -> Model:
        """Ensemble model combining multiple architectures"""
        inputs = Input(shape=input_shape)
        
        # Model 1: CNN-LSTM branch
        branch1 = Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(inputs)
        branch1 = BatchNormalization()(branch1)
        branch1 = MaxPooling1D(pool_size=2)(branch1)
        branch1 = LSTM(64, return_sequences=False, dropout=0.2)(branch1)
        branch1 = Dense(32, activation='relu')(branch1)
        
        # Model 2: Pure LSTM branch
        branch2 = LSTM(128, return_sequences=True, dropout=0.2)(inputs)
        branch2 = LSTM(64, return_sequences=False, dropout=0.2)(branch2)
        branch2 = Dense(32, activation='relu')(branch2)
        
        # Model 3: GRU branch
        branch3 = GRU(128, return_sequences=True, dropout=0.2)(inputs)
        branch3 = GRU(64, return_sequences=False, dropout=0.2)(branch3)
        branch3 = Dense(32, activation='relu')(branch3)
        
        # Combine all branches
        merged = Concatenate()([branch1, branch2, branch3])
        
        # Final ensemble processing
        x = Dense(96, activation='relu')(merged)  # 32*3 = 96
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        x = Dense(48, activation='relu')(x)
        x = Dropout(0.2)(x)
        outputs = Dense(1, activation='linear')(x)
        
        model = Model(inputs=inputs, outputs=outputs, name='Ensemble_RUL_Model')
        return model


class ModelBuilder:
    """Main model builder class that orchestrates model creation"""
    
    AVAILABLE_ARCHITECTURES = {
        # Original models
        'advanced': ModelArchitectures.build_advanced_cnn_lstm,
        'standard': ModelArchitectures.build_standard_cnn_lstm,
        'lightweight': ModelArchitectures.build_lightweight_cnn_lstm,
        'lstm': ModelArchitectures.build_pure_lstm,
        'hybrid_cnn_bilstm_gru': ModelArchitectures.build_hybrid_cnn_bilstm_gru,
        
        # New advanced models
        'transformer': ModelArchitectures.build_transformer_model,
        'cnn_lstm_attention': ModelArchitectures.build_cnn_lstm_attention,
        'lstm_autoencoder': ModelArchitectures.build_lstm_autoencoder,
        'resnet_lstm': ModelArchitectures.build_resnet_lstm,
        'multi_branch': ModelArchitectures.build_multi_branch_cnn_lstm,
        'hierarchical_rnn': ModelArchitectures.build_hierarchical_rnn,
        'ensemble': ModelArchitectures.build_ensemble_model,
    }
    
    def __init__(self):
        """Initialize model builder"""
        pass
    
    def build_model(self, architecture_type: str, input_shape: Tuple[int, int], **kwargs) -> Model:
        """Build a model with specified architecture type and parameters"""
        if architecture_type not in self.AVAILABLE_ARCHITECTURES:
            available = ', '.join(self.AVAILABLE_ARCHITECTURES.keys())
            raise ValueError(f"Architecture '{architecture_type}' not supported. Available: {available}")
        
        build_function = self.AVAILABLE_ARCHITECTURES[architecture_type]
        
        # Handle models that accept additional parameters
        if architecture_type == 'transformer':
            model = build_function(
                input_shape,
                d_model=kwargs.get('d_model', 128),
                num_heads=kwargs.get('num_heads', 8),
                num_blocks=kwargs.get('num_blocks', 4)
            )
        elif architecture_type == 'lstm_autoencoder':
            model = build_function(
                input_shape,
                encoding_dim=kwargs.get('encoding_dim', 32)
            )
        else:
            model = build_function(input_shape)
        
        print(f"Built {architecture_type} architecture")
        print(f"    Input shape: {input_shape}")
        print(f"    Total parameters: {model.count_params():,}")
        print(f"    Model name: {model.name}")
        
        return model
    
    def get_available_architectures(self) -> list:
        """Get list of available architecture types"""
        return list(self.AVAILABLE_ARCHITECTURES.keys())
    
    def get_model_summary(self, architecture_type: str, input_shape: Tuple[int, int], **kwargs) -> str:
        """Get model summary as string"""
        model = self.build_model(architecture_type, input_shape, **kwargs)
        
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
    
    def get_model_recommendations(self, use_case: str = "aircraft_engine") -> dict:
        """Get model recommendations based on use case"""
        recommendations = {
            "aircraft_engine": {
                "high_accuracy": ["transformer", "ensemble", "cnn_lstm_attention"],
                "anomaly_detection": ["lstm_autoencoder"],
                "real_time": ["lightweight", "resnet_lstm"],
                "interpretable": ["multi_branch", "hierarchical_rnn"],
                "robust": ["ensemble", "hybrid_cnn_bilstm_gru"]
            }
        }
        
        return recommendations.get(use_case, {})


# Usage example and model comparison utility
class ModelComparison:
    """Utility class for comparing different model architectures"""
    
    def __init__(self, input_shape: Tuple[int, int]):
        self.input_shape = input_shape
        self.builder = ModelBuilder()
    
    def compare_model_sizes(self, architectures: list = None) -> dict:
        """Compare parameter counts of different architectures"""
        if architectures is None:
            architectures = self.builder.get_available_architectures()
        
        comparison = {}
        for arch in architectures:
            try:
                model = self.builder.build_model(arch, self.input_shape)
                comparison[arch] = {
                    'total_params': model.count_params(),
                    'trainable_params': sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]),
                    'layers': len(model.layers)
                }
                del model  # Free memory
            except Exception as e:
                comparison[arch] = f"Error: {str(e)}"
        
        return comparison
    
    def get_architecture_recommendations(self) -> str:
        """Get recommendations for different scenarios"""
        return ""

# Example usage:
if __name__ == "__main__":
    # Initialize model builder
    builder = ModelBuilder()
    
    # Example input shape for NASA C-MAPSS dataset
    input_shape = (50, 14)  # 50 time steps, 14 sensor features
    
    # Get available architectures
    print("Available architectures:")
    for arch in builder.get_available_architectures():
        print(f"  - {arch}")
    
    # Get recommendations for aircraft engine use case
    recommendations = builder.get_model_recommendations("aircraft_engine")
    print("\nModel Recommendations for Aircraft Engine RUL Prediction:")
    for category, models in recommendations.items():
        print(f"  {category}: {', '.join(models)}")
    
    # Build and compare models
    comparison = ModelComparison(input_shape)
    print("\nModel Size Comparison:")
    sizes = comparison.compare_model_sizes(['lightweight', 'standard', 'transformer', 'ensemble'])
    for model, info in sizes.items():
        if isinstance(info, dict):
            print(f"  {model}: {info['total_params']:,} parameters")
        else:
            print(f"  {model}: {info}")