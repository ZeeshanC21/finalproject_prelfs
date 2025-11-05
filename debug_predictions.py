import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from pathlib import Path


def debug_prediction_pipeline():
    """
    Test the entire prediction pipeline to find issues
    """
    print("=" * 80)
    print("DEBUGGING PREDICTION PIPELINE")
    print("=" * 80)

    # Paths
    outputs_path = Path("outputs")
    data_path = Path("data")
    dataset = "FD001"
    model_type = "lstm_autoencoder"

    print(f"\n1. CHECKING MODEL FILES")
    print("-" * 80)
    model_path = outputs_path / dataset / model_type / "models" / f"{model_type}_best_model.h5"
    artifacts_path = outputs_path / dataset / model_type / "artifacts"
    print(f"Model path: {model_path}")
    print(f"Model exists: {model_path.exists()}")
    print(f"\nArtifacts path: {artifacts_path}")
    print(f"Artifacts exist: {artifacts_path.exists()}")

    # Check artifacts
    scaler_path = artifacts_path / "feature_scaler.pkl"
    features_path = artifacts_path / "feature_columns.pkl"
    sensor_stats_path = artifacts_path / "sensor_stats.pkl"
    print(f"\nScaler exists: {scaler_path.exists()}")
    print(f"Features exists: {features_path.exists()}")
    print(f"Sensor stats exists: {sensor_stats_path.exists()}")

    # Load artifacts
    print(f"\n2. LOADING ARTIFACTS")
    print("-" * 80)

    if scaler_path.exists():
        scaler = joblib.load(scaler_path)
        print(f"✓ Scaler loaded: {type(scaler)}")
        print(f"  Scaler mean shape: {scaler.mean_.shape if hasattr(scaler, 'mean_') else 'N/A'}")
        print(f"  Scaler scale shape: {scaler.scale_.shape if hasattr(scaler, 'scale_') else 'N/A'}")
    else:
        scaler = None
        print("✗ No scaler found!")

    if features_path.exists():
        feature_columns = joblib.load(features_path)
        print(f"✓ Feature columns loaded: {len(feature_columns)} features")
        print(f"  Features: {feature_columns[:5]}... (showing first 5)")
    else:
        feature_columns = None
        print("✗ No feature columns found!")

    if sensor_stats_path.exists():
        sensor_stats = joblib.load(sensor_stats_path)
        print(f"✓ Sensor stats loaded: {len(sensor_stats)} sensors")
        print(f"  Stats keys: {list(sensor_stats.keys())[:3]}...")
    else:
        sensor_stats = None
        print("✗ No sensor stats found!")

    # Load test data
    print(f"\n3. LOADING TEST DATA")
    print("-" * 80)

    test_file = data_path / f"test_{dataset}.txt"
    rul_file = data_path / f"RUL_{dataset}.txt"

    if not test_file.exists():
        print(f"✗ Test file not found: {test_file}")
        return

    # Load test data
    columns = ['engine_id', 'cycle', 'op_setting1', 'op_setting2', 'op_setting3']
    columns += [f'sensor_{i}' for i in range(1, 22)]
    test_data = pd.read_csv(test_file, sep=r'\s+', header=None, names=columns)
    print(f"✓ Test data loaded: {test_data.shape}")

    # Get first engine
    engine_1_data = test_data[test_data['engine_id'] == 1].copy()
    max_cycle_in_test = engine_1_data['cycle'].max()
    print(f"  Engine 1 data: {len(engine_1_data)} cycles")
    print(f"  Max cycle in test: {max_cycle_in_test}")

    # Load RUL truth
    if rul_file.exists():
        rul_truth = pd.read_csv(rul_file, sep=r'\s+', header=None, names=['rul'])
        true_rul_at_end = rul_truth.iloc[0]['rul']
        print(f"  True RUL at END of test trajectory: {true_rul_at_end} cycles")

        # Calculate RUL for each cycle
        engine_1_data['RUL'] = true_rul_at_end + (max_cycle_in_test - engine_1_data['cycle'])
        print(f"  RUL at START of test: {engine_1_data['RUL'].iloc[0]:.0f}")
        print(f"  RUL at END of test: {engine_1_data['RUL'].iloc[-1]:.0f}")

        # Apply RUL capping at 130
        engine_1_data['RUL'] = engine_1_data['RUL'].clip(upper=130)
        print(f"  RUL after capping at 130: {engine_1_data['RUL'].iloc[0]:.0f} → {engine_1_data['RUL'].iloc[-1]:.0f}")
    else:
        true_rul_at_end = None
        print(f"  ✗ RUL file not found")

    # Test preprocessing
    print(f"\n4. TESTING PREPROCESSING")
    print("-" * 80)
    sequence_length = 50
    print(f"Test sequence shape: {engine_1_data.shape}")
    print(f"Available columns: {engine_1_data.columns.tolist()[:5]}...")

    if feature_columns is not None:
        print(f"\nSelecting features from training:")
        print(f"  Required features: {feature_columns[:5]}...")

        # Check if all features exist
        missing = [f for f in feature_columns if f not in engine_1_data.columns]
        if missing:
            print(f"  ✗ Missing features: {missing}")
        else:
            print(f"  ✓ All features present")

        # Select features
        X = engine_1_data[feature_columns].values
        print(f"\nFeature matrix shape: {X.shape}")
        print(f"Feature range BEFORE scaling: [{X.min():.2f}, {X.max():.2f}]")
        print(f"Feature mean BEFORE scaling: {X.mean():.2f}")

        # Apply scaling
        if scaler is not None:
            X_scaled = scaler.transform(X)
            print(f"\nFeature range AFTER scaling: [{X_scaled.min():.2f}, {X_scaled.max():.2f}]")
            print(f"Feature mean AFTER scaling: {X_scaled.mean():.2f}")
            print(f"Feature std AFTER scaling: {X_scaled.std():.2f}")
        else:
            X_scaled = X
            print("✗ Skipping scaling (no scaler)")
    else:
        print("✗ No feature columns to select!")
        return

    # Padding/trimming - FIXED TO MATCH TRAINING
    print(f"\n🔧 Sequence adjustment:")
    print(f"  Current: {len(X_scaled)} rows")
    print(f"  Required: {sequence_length} rows")

    if len(X_scaled) < sequence_length:
        pad_length = sequence_length - len(X_scaled)
        print(f"  → Padding {pad_length} rows with ZEROS (matches training)")
        
        # CRITICAL FIX: Use zero padding to match training preprocessing
        padding = np.zeros((pad_length, X_scaled.shape[1]))
        X_padded = np.vstack([padding, X_scaled])
        
        print(f"  ✓ Padded shape: {X_padded.shape}")
        print(f"  ✓ Padding stats: mean={padding.mean():.3f}, std={padding.std():.3f}")
        print(f"  ✓ Real data stats: mean={X_scaled.mean():.3f}, std={X_scaled.std():.3f}")
        print(f"  ✓ Combined stats: mean={X_padded.mean():.3f}, std={X_padded.std():.3f}")
        X_final = X_padded.reshape(1, sequence_length, -1)
        
    elif len(X_scaled) > sequence_length:
        print(f"  → Trimming to last {sequence_length} rows")
        X_trimmed = X_scaled[-sequence_length:]
        X_final = X_trimmed.reshape(1, sequence_length, -1)
        
    else:
        print(f"  ✓ Perfect length")
        X_final = X_scaled.reshape(1, sequence_length, -1)

    print(f"\n✓ Final shape: {X_final.shape}")

    # Load model and predict
    print(f"\n5. TESTING MODEL PREDICTION")
    print("-" * 80)

    if model_path.exists():
        try:
            model = tf.keras.models.load_model(str(model_path), compile=False)
            print(f"✓ Model loaded")
            print(f"  Model input shape: {model.input_shape}")
            print(f"  Model output shape: {model.output_shape}")

            if feature_columns is not None and scaler is not None:
                prediction = model.predict(X_final, verbose=0)
                predicted_rul = float(prediction[0][0])
                print(f"\n📊 PREDICTION RESULTS:")
                print(f"  Predicted RUL: {predicted_rul:.2f} cycles")

                if true_rul_at_end is not None:
                    error = predicted_rul - true_rul_at_end
                    print(f"  True RUL (at end): {true_rul_at_end:.2f} cycles")
                    print(f"  Error: {error:.2f} cycles ({abs(error)/true_rul_at_end*100:.1f}%)")

                    rul_at_last_cycle = engine_1_data['RUL'].iloc[-1]
                    error_vs_trajectory = predicted_rul - rul_at_last_cycle
                    print(f"\n  RUL at last observed cycle: {rul_at_last_cycle:.2f}")
                    print(f"  Error vs trajectory RUL: {error_vs_trajectory:.2f} cycles")

                    if abs(error) > 20:
                        print(f"\n  ⚠️  MODERATE ERROR - Expected < 15 cycles for LSTM-AE")
                        print(f"      This may indicate remaining preprocessing issues")
                    elif abs(error) < 15:
                        print(f"\n  ✅ EXCELLENT! Error within expected range for LSTM-AE")
                        print(f"      Model is performing as expected (RMSE ~13.7)")
                    else:
                        print(f"\n  ✓ Acceptable error for deployment")

        except Exception as e:
            print(f"✗ Error loading/predicting: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 80)
    print("DEBUGGING COMPLETE")
    print("=" * 80)


def test_multiple_engines():
    """
    Test prediction on multiple engines to verify consistency
    """
    print("\n" + "=" * 80)
    print("TESTING MULTIPLE ENGINES")
    print("=" * 80)

    # Paths
    outputs_path = Path("outputs")
    data_path = Path("data")
    dataset = "FD001"
    model_type = "lstm_autoencoder"

    # Load artifacts
    artifacts_path = outputs_path / dataset / model_type / "artifacts"
    scaler = joblib.load(artifacts_path / "feature_scaler.pkl")
    feature_columns = joblib.load(artifacts_path / "feature_columns.pkl")
    
    # Load model
    model_path = outputs_path / dataset / model_type / "models" / f"{model_type}_best_model.h5"
    model = tf.keras.models.load_model(str(model_path), compile=False)
    
    # Load test data
    test_file = data_path / f"test_{dataset}.txt"
    rul_file = data_path / f"RUL_{dataset}.txt"
    
    columns = ['engine_id', 'cycle', 'op_setting1', 'op_setting2', 'op_setting3']
    columns += [f'sensor_{i}' for i in range(1, 22)]
    test_data = pd.read_csv(test_file, sep=r'\s+', header=None, names=columns)
    rul_truth = pd.read_csv(rul_file, sep=r'\s+', header=None, names=['rul'])
    
    sequence_length = 50
    errors = []
    
    print(f"\nTesting first 10 engines:")
    print("-" * 80)
    
    for engine_id in range(1, 11):
        engine_data = test_data[test_data['engine_id'] == engine_id].copy()
        true_rul = rul_truth.iloc[engine_id - 1]['rul']
        
        # Preprocess
        X = engine_data[feature_columns].values
        X_scaled = scaler.transform(X)
        
        # Pad if necessary
        if len(X_scaled) < sequence_length:
            pad_length = sequence_length - len(X_scaled)
            padding = np.zeros((pad_length, X_scaled.shape[1]))
            X_scaled = np.vstack([padding, X_scaled])
        
        # Take last sequence
        X_final = X_scaled[-sequence_length:].reshape(1, sequence_length, -1)
        
        # Predict
        prediction = model.predict(X_final, verbose=0)
        predicted_rul = float(prediction[0][0])
        
        error = predicted_rul - true_rul
        errors.append(error)
        
        status = "✓" if abs(error) < 20 else "⚠️"
        print(f"  {status} Engine {engine_id:2d}: Predicted={predicted_rul:6.1f}, True={true_rul:6.1f}, Error={error:6.1f} ({len(engine_data):3d} cycles)")
    
    errors = np.array(errors)
    print(f"\n📊 SUMMARY STATISTICS:")
    print(f"  Mean Absolute Error: {np.abs(errors).mean():.2f} cycles")
    print(f"  RMSE: {np.sqrt((errors**2).mean()):.2f} cycles")
    print(f"  Max Error: {np.abs(errors).max():.2f} cycles")
    print(f"  Within ±10 cycles: {(np.abs(errors) <= 10).sum()}/10")
    print(f"  Within ±20 cycles: {(np.abs(errors) <= 20).sum()}/10")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    # Run single engine debug
    debug_prediction_pipeline()
    
    # Run multiple engine test
    try:
        test_multiple_engines()
    except Exception as e:
        print(f"\nMultiple engine test failed: {e}")
        print("This is optional - single engine debug is sufficient for diagnosis")