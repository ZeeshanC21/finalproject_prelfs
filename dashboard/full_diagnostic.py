"""
Complete Diagnostic - Find where real data is lost
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.real_data_flight_simulator import RealDataFlightSimulator, FlightMode
import pandas as pd

print("=" * 80)
print("COMPLETE SYSTEM DIAGNOSTIC")
print("=" * 80)

# Step 1: Check data files
print("\n1️⃣ CHECKING DATA FILES")
print("-" * 80)

from pathlib import Path
data_path = Path("data")
print(data_path)
test_file = data_path / "test_FD001.txt"
rul_file = data_path / "RUL_FD001.txt"

print(f"Data directory exists: {data_path.exists()}")
print(f"Test file exists: {test_file.exists()}")
print(f"RUL file exists: {rul_file.exists()}")

if test_file.exists():
    # Load and inspect
    columns = ['engine_id', 'cycle', 'op_setting1', 'op_setting2', 'op_setting3']
    columns += [f'sensor_{i}' for i in range(1, 22)]
    test_data = pd.read_csv(test_file, sep=r'\s+', header=None, names=columns)
    
    print(f"\nTest data shape: {test_data.shape}")
    print(f"Test data columns: {test_data.columns.tolist()[:10]}")
    
    # Check Engine 1 data
    engine_1 = test_data[test_data['engine_id'] == 1]
    print(f"\nEngine 1 data: {len(engine_1)} rows")
    print(f"Engine 1 first row:")
    print(engine_1.iloc[0][['cycle', 'op_setting1', 'sensor_1', 'sensor_2', 'sensor_3']])
    print(f"\nEngine 1 sensor ranges:")
    print(f"  sensor_1: [{engine_1['sensor_1'].min():.1f}, {engine_1['sensor_1'].max():.1f}]")
    print(f"  sensor_2: [{engine_1['sensor_2'].min():.1f}, {engine_1['sensor_2'].max():.1f}]")
    print(f"  sensor_3: [{engine_1['sensor_3'].min():.1f}, {engine_1['sensor_3'].max():.1f}]")

# Step 2: Initialize Simulator
print("\n\n2️⃣ INITIALIZING SIMULATOR")
print("-" * 80)

simulator = RealDataFlightSimulator("FD001", data_path="../data")

print(f"Simulator created")
print(f"Using real data: {simulator.use_real_data}")
if simulator.test_data is not None:
    print(f"Test data loaded: {simulator.test_data.shape}")
else:
    print("❌ Test data is None!")

# Step 3: Initialize Engine
print("\n\n3️⃣ INITIALIZING ENGINE")
print("-" * 80)

engine = simulator.initialize_engine(1)

print(f"Engine ID: {engine.engine_id}")
print(f"Current cycle: {engine.current_cycle}")
print(f"Current RUL: {engine.current_rul}")
print(f"Has trajectory: {engine.trajectory_data is not None}")

if engine.trajectory_data is not None:
    print(f"Trajectory shape: {engine.trajectory_data.shape}")
    print(f"Trajectory columns: {engine.trajectory_data.columns.tolist()[:10]}")
    print(f"\nTrajectory first row:")
    print(engine.trajectory_data.iloc[0][['cycle', 'op_setting1', 'sensor_1', 'sensor_2', 'sensor_3']])
else:
    print("❌ Engine has NO trajectory data!")

print(f"\nEngine sensor_readings dict:")
for key, val in list(engine.sensor_readings.items())[:5]:
    print(f"  {key}: {val}")

# Step 4: Create Sensor DataFrame
print("\n\n4️⃣ CREATING SENSOR DATAFRAME")
print("-" * 80)

sensor_df = simulator.create_sensor_dataframe(engine, sequence_length=50)

print(f"Sensor DataFrame shape: {sensor_df.shape}")
print(f"Sensor DataFrame columns: {sensor_df.columns.tolist()[:10]}")

if 'op_setting1' in sensor_df.columns:
    print(f"\nop_setting1 range: [{sensor_df['op_setting1'].min():.6f}, {sensor_df['op_setting1'].max():.6f}]")
if 'sensor_1' in sensor_df.columns:
    print(f"sensor_1 range: [{sensor_df['sensor_1'].min():.1f}, {sensor_df['sensor_1'].max():.1f}]")
if 'sensor_2' in sensor_df.columns:
    print(f"sensor_2 range: [{sensor_df['sensor_2'].min():.1f}, {sensor_df['sensor_2'].max():.1f}]")

print(f"\nFirst 3 rows:")
print(sensor_df[['cycle', 'op_setting1', 'sensor_1', 'sensor_2', 'sensor_3']].head(3))

# Step 5: Simulate a few cycles
print("\n\n5️⃣ SIMULATING FLIGHT CYCLES")
print("-" * 80)

for i in range(3):
    old_rul = engine.current_rul
    old_idx = engine.current_index
    
    engine = simulator.simulate_flight_cycle(engine, FlightMode.NORMAL)
    
    print(f"\nCycle {i+1}:")
    print(f"  Index: {old_idx} → {engine.current_index}")
    print(f"  RUL: {old_rul:.1f} → {engine.current_rul:.1f}")
    print(f"  Has trajectory: {engine.trajectory_data is not None}")
    
    if engine.trajectory_data is not None:
        print(f"  Trajectory shape: {engine.trajectory_data.shape}")
        
        # Check sensor values
        if 'sensor_1' in engine.sensor_readings:
            print(f"  sensor_1 in readings: {engine.sensor_readings['sensor_1']:.1f}")

# Step 6: Create sensor dataframe after cycles
print("\n\n6️⃣ SENSOR DATAFRAME AFTER CYCLES")
print("-" * 80)

sensor_df_after = simulator.create_sensor_dataframe(engine, sequence_length=50)

print(f"Shape: {sensor_df_after.shape}")
if 'sensor_1' in sensor_df_after.columns:
    print(f"sensor_1 range: [{sensor_df_after['sensor_1'].min():.1f}, {sensor_df_after['sensor_1'].max():.1f}]")
if 'sensor_2' in sensor_df_after.columns:
    print(f"sensor_2 range: [{sensor_df_after['sensor_2'].min():.1f}, {sensor_df_after['sensor_2'].max():.1f}]")

print(f"\nLast 3 rows:")
print(sensor_df_after[['cycle', 'op_setting1', 'sensor_1', 'sensor_2', 'sensor_3']].tail(3))

print("\n" + "=" * 80)
print("DIAGNOSTIC COMPLETE")
print("=" * 80)

# Summary
print("\n📊 SUMMARY:")
if simulator.use_real_data:
    if engine.trajectory_data is not None:
        if sensor_df['sensor_1'].max() > 100:
            print("✅ Everything working correctly - Real data is being used!")
        else:
            print("❌ Trajectory exists but sensor values are wrong (all 500)")
            print("   This means _create_simulated_dataframe is being called incorrectly")
    else:
        print("❌ Engine has no trajectory data")
        print("   Problem in initialize_engine method")
else:
    print("❌ Simulator not using real data")
    print("   Problem loading data files")