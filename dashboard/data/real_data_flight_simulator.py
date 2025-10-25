"""
Real Data Flight Simulator
Uses actual NASA C-MAPSS test data instead of synthetic generation
This ensures predictions match trained model expectations
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

class FlightMode(Enum):
    """Flight operation modes"""
    NORMAL = "Normal Operations"
    HIGH_STRESS = "High-Stress Flight"
    EMERGENCY = "Emergency Conditions"
    IDLE = "Ground Idle"
    MAINTENANCE = "Post-Maintenance"

@dataclass
class EngineState:
    """Current state of an aircraft engine"""
    engine_id: int
    current_cycle: int
    current_rul: float
    dataset_type: str
    operating_condition: int
    health_status: str
    total_flights: int
    sensor_readings: Dict[str, float]
    degradation_rate: float
    anomaly_detected: bool
    last_maintenance_cycle: int
    trajectory_data: pd.DataFrame  # NEW: Store actual trajectory
    current_index: int  # NEW: Track position in trajectory

class RealDataFlightSimulator:
    """
    Flight simulator using REAL C-MAPSS data
    Replays actual test trajectories with controllable progression
    """
    
    def __init__(self, dataset_type: str = "FD001", data_path: str = "../data"):
        self.dataset_type = dataset_type
        self.data_path = Path(data_path)
        
        # Load actual test data
        self.test_data = self._load_test_data()
        self.rul_truth = self._load_rul_truth()
        
        if self.test_data is None:
            print(f"⚠️ Warning: Could not load real data for {dataset_type}")
            print("   Falling back to simulation mode")
            self.use_real_data = False
        else:
            self.use_real_data = True
            print(f"✓ Loaded real C-MAPSS data for {dataset_type}")
            print(f"  Available engines: {len(self.test_data['engine_id'].unique())}")
    
    def _load_test_data(self) -> Optional[pd.DataFrame]:
        """Load actual C-MAPSS test data"""
        try:
            test_file = self.data_path / f"test_{self.dataset_type}.txt"
            
            if not test_file.exists():
                return None
            
            # C-MAPSS column names
            columns = ['engine_id', 'cycle', 'op_setting1', 'op_setting2', 'op_setting3']
            columns += [f'sensor_{i}' for i in range(1, 22)]
            
            # Load data
            data = pd.read_csv(test_file, sep=r'\s+', header=None, names=columns)
            
            return data
            
        except Exception as e:
            print(f"Error loading test data: {e}")
            return None
    
    def _load_rul_truth(self) -> Optional[pd.DataFrame]:
        """Load RUL ground truth for test data"""
        try:
            rul_file = self.data_path / f"RUL_{self.dataset_type}.txt"
            
            if not rul_file.exists():
                return None
            
            rul_data = pd.read_csv(rul_file, sep=r'\s+', header=None, names=['rul'])
            rul_data['engine_id'] = rul_data.index + 1
            
            return rul_data
            
        except Exception as e:
            print(f"Error loading RUL truth: {e}")
            return None
    
    def initialize_engine(self, engine_id: int, initial_rul: float = None) -> EngineState:
        """
        Initialize engine using REAL test data trajectory
        """
        if not self.use_real_data:
            return self._initialize_simulated_engine(engine_id, initial_rul)
        
        # Get actual trajectory for this engine
        trajectory = self.test_data[self.test_data['engine_id'] == engine_id].copy()
        
        if len(trajectory) == 0:
            # Engine ID not in test set, use a random one
            available_engines = self.test_data['engine_id'].unique()
            engine_id = np.random.choice(available_engines)
            trajectory = self.test_data[self.test_data['engine_id'] == engine_id].copy()
        
        trajectory = trajectory.sort_values('cycle').reset_index(drop=True)
        
        # Get true RUL for this engine (at last cycle)
        if self.rul_truth is not None:
            true_final_rul = self.rul_truth[self.rul_truth['engine_id'] == engine_id]['rul'].values
            if len(true_final_rul) > 0:
                true_final_rul = float(true_final_rul[0])
            else:
                true_final_rul = 130
        else:
            true_final_rul = 130
        
        # Calculate RUL for each cycle in trajectory
        max_cycle = trajectory['cycle'].max()
        trajectory['RUL'] = true_final_rul + (max_cycle - trajectory['cycle'])
        
        # Start at beginning of trajectory
        current_idx = 0
        current_row = trajectory.iloc[current_idx]
        
        # Extract sensor readings
        sensor_cols = [f'sensor_{i}' for i in range(1, 22)] + ['op_setting1', 'op_setting2', 'op_setting3']
        sensor_readings = {col: float(current_row[col]) for col in sensor_cols if col in current_row}
        
        # Determine operating condition
        op_condition = 1
        if self.dataset_type in ["FD002", "FD004"]:
            # Multiple conditions - use op_settings to determine
            op_condition = int(abs(current_row['op_setting1']) * 100) % 6 + 1
        
        # Create engine state
        engine = EngineState(
            engine_id=engine_id,
            current_cycle=int(current_row['cycle']),
            current_rul=float(current_row['RUL']),
            dataset_type=self.dataset_type,
            operating_condition=op_condition,
            health_status=self._determine_health_status(current_row['RUL']),
            total_flights=0,
            sensor_readings=sensor_readings,
            degradation_rate=0.5,
            anomaly_detected=False,
            last_maintenance_cycle=0,
            trajectory_data=trajectory,
            current_index=current_idx
        )
        
        return engine
    
    def simulate_flight_cycle(self, engine: EngineState, 
                             flight_mode: FlightMode = FlightMode.NORMAL) -> EngineState:
        """
        Advance to next cycle using REAL data from trajectory
        """
        if not self.use_real_data or engine.trajectory_data is None:
            return self._simulate_cycle_synthetic(engine, flight_mode)
        
        # Move to next cycle in trajectory
        next_idx = engine.current_index + 1
        
        # Check if we've reached end of trajectory
        if next_idx >= len(engine.trajectory_data):
            # Wrap around or stop
            print(f"⚠️ Engine {engine.engine_id} reached end of test trajectory")
            next_idx = len(engine.trajectory_data) - 1
        
        current_row = engine.trajectory_data.iloc[next_idx]
        
        # Update sensor readings from real data
        sensor_cols = [f'sensor_{i}' for i in range(1, 22)] + ['op_setting1', 'op_setting2', 'op_setting3']
        sensor_readings = {col: float(current_row[col]) for col in sensor_cols if col in current_row}
        
        # Calculate degradation rate
        old_rul = engine.current_rul
        new_rul = float(current_row['RUL'])
        degradation_rate = old_rul - new_rul
        
        # Update engine state
        engine.current_index = next_idx
        engine.current_cycle = int(current_row['cycle'])
        engine.current_rul = new_rul
        engine.sensor_readings = sensor_readings
        engine.degradation_rate = degradation_rate
        engine.total_flights += 1
        engine.health_status = self._determine_health_status(new_rul)
        
        # Anomaly detection (rare in real data)
        if degradation_rate > 3.0:
            engine.anomaly_detected = True
        else:
            engine.anomaly_detected = False
        
        return engine
    
    def create_sensor_dataframe(self, engine: EngineState, 
                               sequence_length: int = 50) -> pd.DataFrame:
        """
        Create DataFrame with historical REAL sensor data for predictions
        """
        if not self.use_real_data or engine.trajectory_data is None:
            return self._create_simulated_dataframe(engine, sequence_length)
        
        # Get actual historical data up to current point
        end_idx = engine.current_index + 1
        start_idx = max(0, end_idx - sequence_length)
        
        historical_data = engine.trajectory_data.iloc[start_idx:end_idx].copy()
        
        # Pad if needed
        if len(historical_data) < sequence_length:
            # Repeat first row to pad
            pad_length = sequence_length - len(historical_data)
            first_row = historical_data.iloc[0:1]
            padding = pd.concat([first_row] * pad_length, ignore_index=True)
            historical_data = pd.concat([padding, historical_data], ignore_index=True)
        
        return historical_data
    
    def apply_maintenance(self, engine: EngineState, 
                         recovery_amount: float = 30) -> EngineState:
        """
        Apply maintenance - increases RUL but doesn't reset to 130
        Simulates partial restoration based on current condition
        """
        # Calculate maximum recoverable RUL based on current state
        if engine.current_rul < 20:
            # Critical - major overhaul needed, higher recovery
            max_recovery = 50
        elif engine.current_rul < 50:
            # Warning - significant maintenance
            max_recovery = 40
        else:
            # Healthy - preventive maintenance
            max_recovery = 30
        
        # Apply recovery but cap at reasonable maximum (not full 130)
        actual_recovery = min(recovery_amount, max_recovery)
        
        # Never exceed 110 cycles after maintenance (engines don't become brand new)
        engine.current_rul = min(110, engine.current_rul + actual_recovery)
        
        engine.last_maintenance_cycle = engine.current_cycle
        engine.health_status = self._determine_health_status(engine.current_rul)
        engine.anomaly_detected = False
        
        return engine
    
    def _determine_health_status(self, rul: float) -> str:
        """Determine health status based on RUL"""
        if rul > 80:
            return "Healthy"
        elif rul > 30:
            return "Warning"
        else:
            return "Critical"
    
    def get_engine_summary(self, engine: EngineState) -> Dict:
        """Get summary of engine state"""
        return {
            'engine_id': engine.engine_id,
            'current_cycle': engine.current_cycle,
            'current_rul': round(engine.current_rul, 2),
            'health_status': engine.health_status,
            'dataset_type': engine.dataset_type,
            'operating_condition': engine.operating_condition,
            'total_flights': engine.total_flights,
            'degradation_rate': round(engine.degradation_rate, 3),
            'anomaly_detected': engine.anomaly_detected,
            'cycles_since_maintenance': engine.current_cycle - engine.last_maintenance_cycle,
            'using_real_data': self.use_real_data
        }
    
    # Fallback methods for when real data isn't available
    def _initialize_simulated_engine(self, engine_id: int, initial_rul: float) -> EngineState:
        """Fallback to simulated data"""
        # Simple simulation as fallback
        return EngineState(
            engine_id=engine_id,
            current_cycle=0,
            current_rul=initial_rul or 100,
            dataset_type=self.dataset_type,
            operating_condition=1,
            health_status="Healthy",
            total_flights=0,
            sensor_readings={f'sensor_{i}': 500.0 for i in range(1, 22)},
            degradation_rate=0.5,
            anomaly_detected=False,
            last_maintenance_cycle=0,
            trajectory_data=None,
            current_index=0
        )
    
    def _simulate_cycle_synthetic(self, engine: EngineState, mode: FlightMode) -> EngineState:
        """Fallback synthetic simulation"""
        engine.current_cycle += 1
        engine.current_rul = max(0, engine.current_rul - 0.5)
        engine.total_flights += 1
        engine.health_status = self._determine_health_status(engine.current_rul)
        return engine
    
    def _create_simulated_dataframe(self, engine: EngineState, sequence_length: int) -> pd.DataFrame:
        """Fallback simulated dataframe"""
        data = []
        for i in range(sequence_length):
            row = {'engine_id': engine.engine_id, 'cycle': engine.current_cycle - sequence_length + i + 1}
            row.update(engine.sensor_readings)
            data.append(row)
        return pd.DataFrame(data)


# Test
if __name__ == "__main__":
    print("=== Real Data Flight Simulator Test ===\n")
    
    simulator = RealDataFlightSimulator("FD001")
    
    if simulator.use_real_data:
        engine = simulator.initialize_engine(1)
        print(f"\nInitial state: {simulator.get_engine_summary(engine)}")
        
        # Run 10 cycles
        for i in range(10):
            engine = simulator.simulate_flight_cycle(engine)
        
        print(f"\nAfter 10 cycles: {simulator.get_engine_summary(engine)}")
        print(f"RUL decreased by: {100 - engine.current_rul:.2f} cycles")
    else:
        print("Real data not available - check data path")