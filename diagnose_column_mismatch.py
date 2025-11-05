"""
Diagnose Column Mismatch Issue
Find out why op_settings are missing
"""

import pandas as pd
import joblib
from pathlib import Path

print("=" * 80)
print("COLUMN MISMATCH DIAGNOSIS")
print("=" * 80)

# Paths
data_path = Path("data")
outputs_path = Path("outputs")
dataset = "FD001"
model_type = "lstm_autoencoder"

# 1. Check what the SCALER expects
print("\n1. SCALER EXPECTATIONS:")
print("-" * 80)
artifacts_path = outputs_path / dataset / model_type / "artifacts"
feature_columns = joblib.load(artifacts_path / "feature_columns.pkl")
scaler = joblib.load(artifacts_path / "feature_scaler.pkl")

print(f"Number of features expected: {len(feature_columns)}")
print(f"Feature list:")
for i, col in enumerate(feature_columns):
    print(f"  {i+1:2d}. {col}")

print(f"\nScaler expects {scaler.n_features_in_} features")
print(f"Scaler feature names: {scaler.feature_names_in_[:5]}..." if hasattr(scaler, 'feature_names_in_') else "  (no names stored)")

# 2. Check what TEST DATA provides
print("\n2. TEST DATA PROVIDES:")
print("-" * 80)
test_file = data_path / f"test_{dataset}.txt"
columns = ['engine_id', 'cycle', 'op_setting1', 'op_setting2', 'op_setting3']
columns += [f'sensor_{i}' for i in range(1, 22)]
test_data = pd.read_csv(test_file, sep=r'\s+', header=None, names=columns)

print(f"Test data columns ({len(test_data.columns)}):")
for i, col in enumerate(test_data.columns):
    print(f"  {i+1:2d}. {col}")

# 3. Check REAL_DATA_FILE output
print("\n3. REAL_DATA_FILE.PY OUTPUT:")
print("-" * 80)

# Simulate what real_data_file.py does
from dashboard.data.real_data_flight_simulator  import RealDataFlightSimulator

simulator = RealDataFlightSimulator("FD001", data_path="data")
engine = simulator.initialize_engine(1)
sensor_df = simulator.create_sensor_dataframe(engine, sequence_length=50)

print(f"Sensor dataframe shape: {sensor_df.shape}")
print(f"Sensor dataframe columns ({len(sensor_df.columns)}):")
for i, col in enumerate(sensor_df.columns):
    print(f"  {i+1:2d}. {col}")

# 4. Check for missing columns
print("\n4. MISSING COLUMNS CHECK:")
print("-" * 80)
missing = [col for col in feature_columns if col not in sensor_df.columns]
extra = [col for col in sensor_df.columns if col not in feature_columns and col not in ['engine_id', 'cycle', 'RUL']]

if missing:
    print(f"❌ MISSING from sensor_df: {missing}")
else:
    print(f"✓ All required columns present")

if extra:
    print(f"ℹ️  Extra columns in sensor_df: {extra}")

# 5. Test actual scaling
print("\n5. SCALING TEST:")
print("-" * 80)

# Try to extract features as model_manager does
try:
    X = sensor_df[feature_columns].values
    print(f"✓ Extracted features: {X.shape}")
    print(f"  Raw data range: [{X.min():.2f}, {X.max():.2f}]")
    print(f"  Raw data mean: {X.mean():.2f}")
    
    X_scaled = scaler.transform(X)
    print(f"\n✓ Scaled successfully: {X_scaled.shape}")
    print(f"  Scaled range: [{X_scaled.min():.2f}, {X_scaled.max():.2f}]")
    print(f"  Scaled mean: {X_scaled.mean():.3f}")
    print(f"  Scaled std: {X_scaled.std():.3f}")
    
    if abs(X_scaled.mean()) < 0.5 and 0.5 < X_scaled.std() < 1.5:
        print(f"\n✅ SCALING WORKS CORRECTLY!")
    else:
        print(f"\n❌ SCALING IS BROKEN!")
        print(f"   Expected: mean ≈ 0, std ≈ 1")
        print(f"   Got: mean = {X_scaled.mean():.3f}, std = {X_scaled.std():.3f}")
        
except KeyError as e:
    print(f"❌ KeyError when extracting features: {e}")
    print(f"\n   This means sensor_df is missing: {missing}")
except Exception as e:
    print(f"❌ Error during scaling: {e}")

# 6. Show first row comparison
print("\n6. FIRST ROW DATA SAMPLE:")
print("-" * 80)
print("Sensor dataframe first row:")
print(sensor_df.iloc[0][['cycle', 'sensor_1', 'sensor_2', 'sensor_3']].to_dict())
print("\nTest data first row (Engine 1):")
engine_1 = test_data[test_data['engine_id'] == 1].iloc[0]
print(engine_1[['cycle', 'op_setting1', 'op_setting2', 'sensor_1', 'sensor_2', 'sensor_3']].to_dict())

print("\n" + "=" * 80)
print("DIAGNOSIS COMPLETE")
print("=" * 80)