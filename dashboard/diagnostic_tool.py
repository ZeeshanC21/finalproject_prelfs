"""
diagnostic_tool.py - Prediction Debugging Tool

Run this to diagnose why predictions are off:
python diagnostic_tool.py
"""

import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path

# Add paths
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def check_training_data(dataset='FD001', data_path='../data'):
    """Check what the training data actually looks like"""
    print(f"\n{'='*70}")
    print(f"📊 CHECKING TRAINING DATA FOR {dataset}")
    print(f"{'='*70}\n")
    
    train_file = Path(data_path) / f'train_{dataset}.txt'
    
    if not train_file.exists():
        print(f"❌ Training file not found: {train_file}")
        return None
    
    # Load training data
    columns = ['engine_id', 'cycle'] + [f'op_setting{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]
    
    df = pd.read_csv(train_file, sep='\s+', header=None, names=columns)
    
    print(f"✓ Loaded {len(df)} rows, {len(df['engine_id'].unique())} engines")
    
    # Sample one engine trajectory
    sample_engine = df[df['engine_id'] == 1]
    
    print(f"\n🔍 Sample Engine #1 Statistics:")
    print(f"  • Cycles: {len(sample_engine)}")
    print(f"  • Op Settings Range:")
    for col in ['op_setting1', 'op_setting2', 'op_setting3']:
        print(f"    - {col}: [{sample_engine[col].min():.4f}, {sample_engine[col].max():.4f}]")
    
    print(f"  • Sensor Ranges (first 5):")
    for col in ['sensor_1', 'sensor_2', 'sensor_3', 'sensor_4', 'sensor_5']:
        print(f"    - {col}: [{sample_engine[col].min():.1f}, {sample_engine[col].max():.1f}]")
    
    return sample_engine

def check_scaler_artifacts(dataset='FD001', model_type='lstm_autoencoder', outputs_path='../outputs'):
    """Check what the scaler was trained on"""
    print(f"\n{'='*70}")
    print(f"🔧 CHECKING SCALER FOR {model_type}")
    print(f"{'='*70}\n")
    
    import joblib
    
    scaler_path = Path(outputs_path) / dataset / model_type / "artifacts" / "feature_scaler.pkl"
    features_path = Path(outputs_path) / dataset / model_type / "artifacts" / "feature_columns.pkl"
    
    if not scaler_path.exists():
        print(f"❌ Scaler not found: {scaler_path}")
        return None
    
    scaler = joblib.load(scaler_path)
    
    print(f"✓ Scaler loaded")
    print(f"  • Type: {type(scaler).__name__}")
    print(f"  • Features: {scaler.n_features_in_}")
    
    if hasattr(scaler, 'mean_'):
        print(f"\n  • Training Mean (first 10 features):")
        for i, mean in enumerate(scaler.mean_[:10]):
            print(f"    Feature {i}: {mean:.2f}")
        
        print(f"\n  • Training Scale (first 10 features):")
        for i, scale in enumerate(scaler.scale_[:10]):
            print(f"    Feature {i}: {scale:.2f}")
    
    # Load feature columns
    if features_path.exists():
        features = joblib.load(features_path)
        print(f"\n  • Feature Columns ({len(features)} total):")
        print(f"    {features[:5]}... {features[-3:]}")
        return scaler, features
    else:
        print(f"\n  ⚠️  Feature columns not found")
        return scaler, None

def compare_real_vs_simulator(dataset='FD001', engine_id=1):
    """Compare real data to what the simulator generates"""
    print(f"\n{'='*70}")
    print(f"⚖️  COMPARING REAL vs SIMULATOR DATA")
    print(f"{'='*70}\n")
    
    from data.real_data_flight_simulator import RealDataFlightSimulator
    
    # Initialize simulator
    simulator = RealDataFlightSimulator(dataset, data_path='../data')
    
    # Create an engine
    engine = simulator.initialize_engine(engine_id, initial_rul=100)
    
    print(f"✓ Initialized Engine {engine_id}")
    print(f"  • Initial RUL: {engine.current_rul}")
    print(f"  • Dataset: {engine.dataset_type}")
    print(f"  • Using Real Data: {simulator.use_real_data}")
    
    # Get sensor data
    sensor_df = simulator.create_sensor_dataframe(engine, sequence_length=50)
    
    print(f"\n📊 Generated Sensor DataFrame:")
    print(f"  • Shape: {sensor_df.shape}")
    print(f"  • Columns: {sensor_df.columns.tolist()[:10]}...")
    
    if 'op_setting1' in sensor_df.columns:
        print(f"\n  • Op Settings:")
        for col in ['op_setting1', 'op_setting2', 'op_setting3']:
            if col in sensor_df.columns:
                print(f"    - {col}: [{sensor_df[col].min():.4f}, {sensor_df[col].max():.4f}]")
    
    if 'sensor_1' in sensor_df.columns:
        print(f"\n  • Sensors (first 5):")
        for col in ['sensor_1', 'sensor_2', 'sensor_3', 'sensor_4', 'sensor_5']:
            if col in sensor_df.columns:
                print(f"    - {col}: [{sensor_df[col].min():.1f}, {sensor_df[col].max():.1f}]")
    
    # Compare to training data
    train_df = check_training_data(dataset, data_path='../data')
    
    if train_df is not None:
        print(f"\n🔄 COMPARISON:")
        
        for col in ['sensor_1', 'sensor_2', 'op_setting1']:
            if col in sensor_df.columns and col in train_df.columns:
                sim_range = [sensor_df[col].min(), sensor_df[col].max()]
                train_range = [train_df[col].min(), train_df[col].max()]
                
                match = "✓" if (abs(sim_range[0] - train_range[0]) < 10 and 
                               abs(sim_range[1] - train_range[1]) < 10) else "✗"
                
                print(f"  {match} {col}:")
                print(f"      Simulator: [{sim_range[0]:.2f}, {sim_range[1]:.2f}]")
                print(f"      Training:  [{train_range[0]:.2f}, {train_range[1]:.2f}]")

def test_preprocessing_pipeline(dataset='FD001', model_type='lstm_autoencoder'):
    """Test the full preprocessing pipeline"""
    print(f"\n{'='*70}")
    print(f"🧪 TESTING PREPROCESSING PIPELINE")
    print(f"{'='*70}\n")
    
    from data.real_data_flight_simulator import RealDataFlightSimulator
    from core.model_manager import ModelManager
    
    # Create simulator and engine
    simulator = RealDataFlightSimulator(dataset, data_path='../data')
    engine = simulator.initialize_engine(1, initial_rul=100)
    
    # Run some cycles to get data
    print("Running 30 flight cycles...")
    from data.real_data_flight_simulator import FlightMode
    for _ in range(30):
        engine = simulator.simulate_flight_cycle(engine, FlightMode.NORMAL)
    
    # Get sensor data
    sensor_df = simulator.create_sensor_dataframe(engine, sequence_length=50)
    
    print(f"✓ Generated {len(sensor_df)} cycles of data")
    
    # Load model and preprocess
    manager = ModelManager(outputs_path='../outputs', debug_mode=True)
    
    print(f"\nLoading {model_type}...")
    success = manager.load_models(dataset)
    
    if not success:
        print(f"❌ Failed to load models")
        return
    
    # Test preprocessing
    print(f"\n{'='*70}")
    print(f"🔧 TESTING PREPROCESSING:")
    print(f"{'='*70}")
    
    try:
        X, stats = manager.preprocess_data(sensor_df, dataset, model_type, sequence_length=50)
        print(f"\n✅ Preprocessing succeeded!")
        print(f"   Final shape: {X.shape}")
        print(f"   Data quality: {stats}")
        
        # Try prediction
        print(f"\n{'='*70}")
        print(f"🎯 TESTING PREDICTION:")
        print(f"{'='*70}")
        
        prediction = manager.predict_single_model(sensor_df, dataset, model_type, sequence_length=50)
        
        if prediction:
            print(f"\n✅ Prediction succeeded!")
            print(f"   Predicted RUL: {prediction.predicted_rul:.2f}")
            print(f"   Confidence: {prediction.confidence:.1%}")
            print(f"   Actual RUL: {engine.current_rul:.2f}")
            print(f"   Error: {abs(prediction.predicted_rul - engine.current_rul):.2f}")
        
    except Exception as e:
        print(f"\n❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()

def run_full_diagnostic():
    """Run all diagnostics"""
    print(f"\n{'#'*70}")
    print(f"# FULL PREDICTION DIAGNOSTIC - FD001")
    print(f"{'#'*70}\n")
    
    # 1. Check training data
    check_training_data('FD001')
    
    # 2. Check scaler
    check_scaler_artifacts('FD001', 'lstm_autoencoder')
    
    # 3. Compare simulator vs real
    compare_real_vs_simulator('FD001')
    
    # 4. Test full pipeline
    test_preprocessing_pipeline('FD001', 'lstm_autoencoder')
    
    print(f"\n{'#'*70}")
    print(f"# DIAGNOSTIC COMPLETE")
    print(f"{'#'*70}\n")

if __name__ == "__main__":
    run_full_diagnostic()