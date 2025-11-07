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
    trajectory_data: pd.DataFrame
    current_index: int

class RealDataFlightSimulator:
    """
    Flight simulator using REAL C-MAPSS data
    Replays actual test trajectories with controllable progression
    """
    
    def __init__(self, dataset_type: str = "FD001", data_path: str = "data"):
        self.dataset_type = dataset_type
        self.data_path = Path(data_path)
        
        # Load actual test data
        self.test_data = self._load_test_data()
        self.rul_truth = self._load_rul_truth()
        
        if self.test_data is None:
            print(f"⚠️ Warning: Could not load real data for {dataset_type}")
            print(f"   Tried path: {self.data_path / f'test_{dataset_type}.txt'}")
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
                print(f"❌ File not found: {test_file}")
                return None
            
            # C-MAPSS column names
            columns = ['engine_id', 'cycle', 'op_setting1', 'op_setting2', 'op_setting3']
            columns += [f'sensor_{i}' for i in range(1, 22)]
            
            # Load data
            data = pd.read_csv(test_file, sep=r'\s+', header=None, names=columns)
            print(f"✓ Loaded {len(data)} rows from {test_file}")
            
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
            print(f"⚠️ Using simulated engine for {engine_id}")
            return self._initialize_simulated_engine(engine_id, initial_rul)
        
        # Get actual trajectory for this engine
        trajectory = self.test_data[self.test_data['engine_id'] == engine_id].copy()
        
        if len(trajectory) == 0:
            # Engine ID not in test set, use a random one
            available_engines = self.test_data['engine_id'].unique()
            engine_id = np.random.choice(available_engines)
            trajectory = self.test_data[self.test_data['engine_id'] == engine_id].copy()
            print(f"  Engine {engine_id} not found, using engine {engine_id} instead")
        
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
        
        # Extract sensor readings INCLUDING op_settings
        sensor_cols = ['op_setting1', 'op_setting2', 'op_setting3']
        sensor_cols += [f'sensor_{i}' for i in range(1, 22)]
        sensor_readings = {col: float(current_row[col]) for col in sensor_cols if col in current_row}
        
        # Determine operating condition
        op_condition = 1
        if self.dataset_type in ["FD002", "FD004"]:
            op_condition = int(abs(current_row['op_setting1']) * 100) % 6 + 1
        
        print(f"  ✓ Initialized engine {engine_id}: {len(trajectory)} cycles, RUL={trajectory['RUL'].iloc[0]:.1f}")
        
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
        # CRITICAL: Check if we have real data
        if not self.use_real_data or engine.trajectory_data is None:
            print(f"⚠️ Engine {engine.engine_id}: No trajectory data, using simulation")
            return self._simulate_cycle_synthetic(engine, flight_mode)
        
        if len(engine.trajectory_data) == 0:
            print(f"⚠️ Engine {engine.engine_id}: Empty trajectory")
            return self._simulate_cycle_synthetic(engine, flight_mode)
        
        # Flight mode affects degradation rate
        degradation_multiplier = {
            FlightMode.NORMAL: 1.0,
            FlightMode.HIGH_STRESS: 2.0,
            FlightMode.EMERGENCY: 3.5,
            FlightMode.IDLE: 0.3
        }
        
        multiplier = degradation_multiplier.get(flight_mode, 1.0)
        
        # Get current position
        old_index = engine.current_index
        old_rul = engine.current_rul
        
        # Move to next data point
        next_idx = old_index + 1
        
        # Handle end of trajectory - LOOP BACK (but keep decreasing RUL!)
        if next_idx >= len(engine.trajectory_data):
            # Loop back to start for sensor readings
            next_idx = 1
            
            # CRITICAL: Continue decreasing RUL (don't reset!)
            base_decrease = 1.0
            expected_decrease = base_decrease * multiplier
            new_rul = max(0, old_rul - expected_decrease)
            
            # Get sensor readings from looped position
            current_row = engine.trajectory_data.iloc[next_idx]
            sensor_cols = ['op_setting1', 'op_setting2', 'op_setting3']
            sensor_cols += [f'sensor_{i}' for i in range(1, 22)]
            sensor_readings = {col: float(current_row[col]) for col in sensor_cols if col in current_row}
            
            # Update state - RUL keeps decreasing!
            engine.current_index = next_idx
            engine.current_cycle += 1  # Keep incrementing
            engine.current_rul = new_rul  # Keep decreasing
            engine.sensor_readings = sensor_readings
            engine.degradation_rate = expected_decrease
            engine.total_flights += 1
            engine.health_status = self._determine_health_status(new_rul)
            
            print(f"  ↻ Engine {engine.engine_id} looped trajectory: RUL {old_rul:.1f} → {new_rul:.1f}")
            
        else:
            # Normal progression through trajectory
            current_row = engine.trajectory_data.iloc[next_idx]
            
            # CRITICAL: Always calculate RUL decrease from CURRENT RUL, not trajectory RUL!
            # The trajectory RUL is just for reference
            base_decrease = 1.0
            adjusted_decrease = base_decrease * multiplier
            new_rul = max(0, old_rul - adjusted_decrease)
            
            # Get sensor readings
            sensor_cols = ['op_setting1', 'op_setting2', 'op_setting3']
            sensor_cols += [f'sensor_{i}' for i in range(1, 22)]
            sensor_readings = {col: float(current_row[col]) for col in sensor_cols if col in current_row}
            
            # Update state
            engine.current_index = next_idx
            engine.current_cycle +=1
            engine.current_rul = new_rul  # Use our calculated RUL, not trajectory RUL!
            engine.sensor_readings = sensor_readings
            engine.degradation_rate = adjusted_decrease
            engine.total_flights += 1
            engine.health_status = self._determine_health_status(new_rul)
        
        # Anomaly detection
        if flight_mode == FlightMode.EMERGENCY and np.random.random() < 0.3:
            engine.anomaly_detected = True
        elif flight_mode == FlightMode.HIGH_STRESS and np.random.random() < 0.15:
            engine.anomaly_detected = True
        elif engine.degradation_rate > 5.0:
            engine.anomaly_detected = True
        else:
            engine.anomaly_detected = False
        
        return engine
    
    def create_sensor_dataframe(self, engine: EngineState, sequence_length: int = 50) -> pd.DataFrame:
        """
        Create sensor dataframe with ONLY features in the exact training order
        
        CRITICAL CHANGES:
        1. Returns ONLY the 24 feature columns (no engine_id, cycle, RUL)
        2. Features are in the SCRAMBLED order from training
        3. No metadata columns that confuse the model
        """
        if not self.use_real_data or engine.trajectory_data is None:
            print("⚠️  WARNING: Using simulated data - predictions will be inaccurate!")
            return self._create_simulated_dataframe(engine, sequence_length)
        
        # Get historical data up to current point
        end_idx = engine.current_index + 1
        start_idx = max(0, end_idx - sequence_length)
        
        historical_data = engine.trajectory_data.iloc[start_idx:end_idx].copy()
        
        if len(historical_data) > sequence_length:
            historical_data = historical_data.tail(sequence_length)
        
        if len(historical_data) == 0:
            print("⚠️  No trajectory data available, using simulated fallback")
            return self._create_simulated_dataframe(engine, sequence_length)
        
        # CRITICAL: Use the exact scrambled order from training
        # This is what your models expect (from fix_feature_order.py diagnostic)
        SCRAMBLED_ORDER = [
            'op_setting1', 'op_setting2', 'op_setting3',
            'sensor_13', 'sensor_3', 'sensor_18', 'sensor_15', 'sensor_17',
            'sensor_8', 'sensor_14', 'sensor_2', 'sensor_10', 'sensor_4',
            'sensor_21', 'sensor_11', 'sensor_5', 'sensor_12', 'sensor_6',
            'sensor_9', 'sensor_16', 'sensor_7', 'sensor_1', 'sensor_20', 'sensor_19'
        ]
        
        # Verify all features exist
        missing = [col for col in SCRAMBLED_ORDER if col not in historical_data.columns]
        if missing:
            print(f"❌ Missing features: {missing}")
            raise ValueError(f"Trajectory missing required features: {missing}")
        
        # Return ONLY the 24 features in scrambled order (NO metadata columns!)
        result = historical_data[SCRAMBLED_ORDER].copy()
        
        print(f"✓ Returning {len(result)} rows × {len(result.columns)} features")
        print(f"  First 5 features: {list(result.columns[:5])}")
        print(f"  Shape: {result.shape}")

        # Right before: return result
        print(f"📋 DEBUG - Column order being returned:")
        print(f"   {list(result.columns)}")
        print(f"   Expected: {SCRAMBLED_ORDER[:5]}...")
        
        return result
    
    def apply_maintenance(self, engine: EngineState, 
                         recovery_amount: float = 30) -> EngineState:
        """Apply maintenance"""
        if engine.current_rul < 20:
            max_possible_recovery = 50
            actual_recovery = min(recovery_amount, max_possible_recovery)
        elif engine.current_rul < 50:
            max_possible_recovery = 40
            actual_recovery = min(recovery_amount, max_possible_recovery)
        else:
            actual_recovery = recovery_amount
        
        new_rul = engine.current_rul + actual_recovery
        if new_rul > 110:
            new_rul = 110
        
        engine.current_rul = new_rul
        engine.last_maintenance_cycle = engine.current_cycle
        engine.health_status = self._determine_health_status(engine.current_rul)
        engine.anomaly_detected = False
        
        return engine
    
    def _determine_health_status(self, rul: float) -> str:
        """Determine health status"""
        if rul > 80:
            return "Healthy"
        elif rul > 30:
            return "Warning"
        else:
            return "Critical"
    
    def get_engine_summary(self, engine: EngineState) -> Dict:
        """Get engine summary"""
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
    
    def _initialize_simulated_engine(self, engine_id: int, initial_rul: float) -> EngineState:
        """Fallback simulation"""
        return EngineState(
            engine_id=engine_id,
            current_cycle=0,
            current_rul=initial_rul or 100,
            dataset_type=self.dataset_type,
            operating_condition=1,
            health_status="Healthy",
            total_flights=0,
            sensor_readings={
                'op_setting1': 0.0025,
                'op_setting2': 0.0003,
                'op_setting3': 100.0,
                **{f'sensor_{i}': 500.0 for i in range(1, 22)}
            },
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
        """
        Fallback for simulated data - returns ONLY 24 features in scrambled order
        """
        # Generate realistic C-MAPSS sensor ranges
        np.random.seed(engine.engine_id)  # Reproducible per engine
        
        sensor_ranges = {
            1: (518, 520), 2: (641, 644), 3: (1585, 1595), 4: (1400, 1410),
            5: (14, 15), 6: (21, 22), 7: (550, 555), 8: (2380, 2390),
            9: (9050, 9080), 10: (1.2, 1.4), 11: (47, 48), 12: (520, 523),
            13: (2385, 2390), 14: (8130, 8160), 15: (8.4, 8.5), 16: (0.02, 0.04),
            17: (390, 395), 18: (2385, 2390), 19: (100, 100), 20: (38, 39), 21: (23, 24)
        }
        
        # Generate data for all features
        all_data = {}
        
        # Operating settings
        all_data['op_setting1'] = np.random.uniform(-0.01, 0.01, sequence_length)
        all_data['op_setting2'] = np.random.uniform(-0.01, 0.01, sequence_length)
        all_data['op_setting3'] = np.full(sequence_length, 100.0)
        
        # Sensors
        for i in range(1, 22):
            low, high = sensor_ranges[i]
            all_data[f'sensor_{i}'] = np.random.uniform(low, high, sequence_length)
        
        df = pd.DataFrame(all_data)
        
        # Return in SCRAMBLED order (same as above)
        SCRAMBLED_ORDER = [
            'op_setting1', 'op_setting2', 'op_setting3',
            'sensor_13', 'sensor_3', 'sensor_18', 'sensor_15', 'sensor_17',
            'sensor_8', 'sensor_14', 'sensor_2', 'sensor_10', 'sensor_4',
            'sensor_21', 'sensor_11', 'sensor_5', 'sensor_12', 'sensor_6',
            'sensor_9', 'sensor_16', 'sensor_7', 'sensor_1', 'sensor_20', 'sensor_19'
        ]
        
        print(f"✓ Generated simulated data: {df.shape}")
        
        return df[SCRAMBLED_ORDER]