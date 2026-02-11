"""
Real Data Flight Simulator
Uses actual NASA C-MAPSS test data for realistic engine degradation simulation.
Sensor readings come directly from test trajectories so model predictions
see real degradation patterns matching the training data physics.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, Optional, List
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


logger = logging.getLogger(__name__)


class FlightMode(Enum):
    """Flight operation modes."""
    NORMAL = "Normal Operations"
    HIGH_STRESS = "High-Stress Flight"
    EMERGENCY = "Emergency Conditions"
    IDLE = "Ground Idle"
    MAINTENANCE = "Post-Maintenance"


# How many trajectory steps per flight cycle for each mode.
# Higher stress = faster progression through the degradation trajectory.
ADVANCEMENT_RATES = {
    FlightMode.NORMAL: 1,
    FlightMode.HIGH_STRESS: 2,
    FlightMode.EMERGENCY: 3,
    FlightMode.IDLE: 0,  # 30% chance of advancing 1 step
}

# Feature column order matching the trained models (from training pipeline)
SCRAMBLED_ORDER = [
    'op_setting1', 'op_setting2', 'op_setting3',
    'sensor_13', 'sensor_3', 'sensor_18', 'sensor_15', 'sensor_17',
    'sensor_8', 'sensor_14', 'sensor_2', 'sensor_10', 'sensor_4',
    'sensor_21', 'sensor_11', 'sensor_5', 'sensor_12', 'sensor_6',
    'sensor_9', 'sensor_16', 'sensor_7', 'sensor_1', 'sensor_20', 'sensor_19'
]

# Sensors that show clear degradation trends (informative for anomaly detection)
DEGRADATION_SENSORS = [
    'sensor_2', 'sensor_3', 'sensor_4', 'sensor_7', 'sensor_8',
    'sensor_9', 'sensor_11', 'sensor_12', 'sensor_13', 'sensor_14',
    'sensor_15', 'sensor_17', 'sensor_20', 'sensor_21'
]


@dataclass
class EngineState:
    """Current state of an aircraft engine."""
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
    sensor_history: List[Dict[str, float]] = field(default_factory=list)


class RealDataFlightSimulator:
    """
    Flight simulator using REAL C-MAPSS test data.

    Each engine replays an actual test trajectory. Flight modes control how
    fast the engine advances through its trajectory:
      - NORMAL:      1 step/cycle  (baseline wear)
      - HIGH_STRESS: 2 steps/cycle (2x wear rate)
      - EMERGENCY:   3 steps/cycle (severe stress)
      - IDLE:        ~0.3 steps    (30% chance of advancing)

    Sensor readings are always the real recorded values from the trajectory,
    so model predictions see the same physics as training data.
    """

    def __init__(self, dataset_type: str = "FD001", data_path: str = "data"):
        self.dataset_type = dataset_type
        self.data_path = Path(data_path)

        self.test_data = self._load_test_data()
        self.rul_truth = self._load_rul_truth()

        if self.test_data is None:
            logger.warning("Could not load data for %s - simulation fallback", dataset_type)
            self.use_real_data = False
        else:
            self.use_real_data = True
            n_engines = len(self.test_data['engine_id'].unique())
            logger.info("Loaded C-MAPSS %s: %d engines", dataset_type, n_engines)

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _load_test_data(self) -> Optional[pd.DataFrame]:
        test_file = self.data_path / f"test_{self.dataset_type}.txt"
        if not test_file.exists():
            logger.error("File not found: %s", test_file)
            return None
        try:
            columns = (['engine_id', 'cycle', 'op_setting1', 'op_setting2', 'op_setting3']
                       + [f'sensor_{i}' for i in range(1, 22)])
            return pd.read_csv(test_file, sep=r'\s+', header=None, names=columns)
        except Exception as e:
            logger.error("Error loading test data: %s", e)
            return None

    def _load_rul_truth(self) -> Optional[pd.DataFrame]:
        rul_file = self.data_path / f"RUL_{self.dataset_type}.txt"
        if not rul_file.exists():
            return None
        try:
            rul_data = pd.read_csv(rul_file, sep=r'\s+', header=None, names=['rul'])
            rul_data['engine_id'] = rul_data.index + 1
            return rul_data
        except Exception as e:
            logger.error("Error loading RUL truth: %s", e)
            return None

    # ------------------------------------------------------------------
    # Engine initialisation
    # ------------------------------------------------------------------

    def _build_trajectory(self, engine_id: int):
        """Build trajectory DataFrame with RUL column for a given engine ID."""
        trajectory = self.test_data[self.test_data['engine_id'] == engine_id].copy()
        trajectory = trajectory.sort_values('cycle').reset_index(drop=True)

        true_final_rul = 130.0
        if self.rul_truth is not None:
            vals = self.rul_truth[self.rul_truth['engine_id'] == engine_id]['rul'].values
            if len(vals) > 0:
                true_final_rul = float(vals[0])

        max_cycle = trajectory['cycle'].max()
        trajectory['RUL'] = true_final_rul + (max_cycle - trajectory['cycle'])
        return trajectory, true_final_rul

    def initialize_engine(self, engine_id: int, initial_rul: float = None) -> EngineState:
        """
        Initialize engine from a real test trajectory.

        If *initial_rul* is provided, picks a trajectory whose RUL range
        actually covers that value so the engine starts with realistic sensor
        data matching the requested degradation level.
        """
        if not self.use_real_data:
            return self._initialize_simulated_engine(engine_id, initial_rul)

        available_ids = sorted(self.test_data['engine_id'].unique())

        # First try the requested engine_id
        traj_id = engine_id if engine_id in available_ids else int(available_ids[(engine_id - 1) % len(available_ids)])
        trajectory, true_final_rul = self._build_trajectory(traj_id)

        # If initial_rul is below this trajectory's minimum RUL, find a
        # trajectory that actually reaches that low.
        if initial_rul is not None:
            min_rul_in_traj = float(trajectory['RUL'].min())
            if initial_rul < min_rul_in_traj - 5:
                # Search for a trajectory whose final RUL is <= initial_rul
                best_id = None
                best_gap = float('inf')
                for cid in available_ids:
                    if self.rul_truth is not None:
                        v = self.rul_truth[self.rul_truth['engine_id'] == cid]['rul'].values
                        if len(v) > 0 and float(v[0]) <= initial_rul + 10:
                            gap = abs(float(v[0]) - initial_rul)
                            if gap < best_gap:
                                best_gap = gap
                                best_id = cid
                if best_id is not None:
                    traj_id = best_id
                    trajectory, true_final_rul = self._build_trajectory(traj_id)

        # Choose starting position
        if initial_rul is not None and len(trajectory) > 10:
            closest_idx = int((trajectory['RUL'] - initial_rul).abs().idxmin())
            start_idx = max(0, min(closest_idx, len(trajectory) - 10))
        else:
            start_idx = 0

        current_row = trajectory.iloc[start_idx]
        sensor_cols = (['op_setting1', 'op_setting2', 'op_setting3']
                       + [f'sensor_{i}' for i in range(1, 22)])
        sensor_readings = {col: float(current_row[col])
                           for col in sensor_cols if col in current_row}

        # Operating condition (relevant for FD002/FD004)
        op_condition = 1
        if self.dataset_type in ("FD002", "FD004"):
            op_condition = int(abs(current_row['op_setting1']) * 100) % 6 + 1

        start_rul = float(trajectory['RUL'].iloc[start_idx])

        return EngineState(
            engine_id=engine_id,
            current_cycle=int(current_row['cycle']),
            current_rul=start_rul,
            dataset_type=self.dataset_type,
            operating_condition=op_condition,
            health_status=self._determine_health_status(start_rul),
            total_flights=0,
            sensor_readings=sensor_readings,
            degradation_rate=0.0,
            anomaly_detected=False,
            last_maintenance_cycle=0,
            trajectory_data=trajectory,
            current_index=start_idx,
            sensor_history=[],
        )

    # ------------------------------------------------------------------
    # Flight cycle simulation
    # ------------------------------------------------------------------

    def simulate_flight_cycle(self, engine: EngineState,
                              flight_mode: FlightMode = FlightMode.NORMAL) -> EngineState:
        """
        Advance engine through its trajectory based on flight mode.

        The flight mode controls how many trajectory steps the engine
        advances per cycle.  Sensor values always come from the real
        trajectory so model predictions see authentic degradation patterns.
        """
        if (not self.use_real_data
                or engine.trajectory_data is None
                or len(engine.trajectory_data) == 0):
            return self._simulate_cycle_synthetic(engine, flight_mode)

        old_rul = engine.current_rul
        trajectory = engine.trajectory_data
        trajectory_len = len(trajectory)

        # Steps to advance based on flight mode
        if flight_mode == FlightMode.IDLE:
            steps = 1 if np.random.random() < 0.3 else 0
        else:
            steps = ADVANCEMENT_RATES.get(flight_mode, 1)

        if steps == 0:
            engine.current_cycle += 1
            engine.total_flights += 1
            engine.degradation_rate = 0.0
            return engine

        new_index = engine.current_index + steps

        if new_index < trajectory_len:
            # Still within recorded trajectory
            current_row = trajectory.iloc[new_index]
            new_rul = float(current_row['RUL'])
        else:
            # Past the trajectory end: hold last sensor values,
            # continue degrading from the ENGINE's current RUL (not trajectory's).
            new_index = trajectory_len - 1
            current_row = trajectory.iloc[-1]
            new_rul = max(0.0, engine.current_rul - steps)

        # Extract real sensor readings
        sensor_cols = (['op_setting1', 'op_setting2', 'op_setting3']
                       + [f'sensor_{i}' for i in range(1, 22)])
        sensor_readings = {col: float(current_row[col])
                           for col in sensor_cols if col in current_row}

        # Update engine state
        engine.degradation_rate = max(0.0, old_rul - new_rul)
        engine.current_index = new_index
        engine.current_cycle += 1
        engine.current_rul = max(0.0, new_rul)
        engine.sensor_readings = sensor_readings
        engine.total_flights += 1
        engine.health_status = self._determine_health_status(engine.current_rul)

        # Maintain rolling sensor history (last 20 readings)
        if not hasattr(engine, 'sensor_history') or engine.sensor_history is None:
            engine.sensor_history = []
        engine.sensor_history.append(sensor_readings.copy())
        if len(engine.sensor_history) > 20:
            engine.sensor_history = engine.sensor_history[-20:]

        # Sensor-based anomaly detection
        engine.anomaly_detected = self._detect_anomaly(engine)

        return engine

    # ------------------------------------------------------------------
    # Anomaly detection (z-score on degradation sensors)
    # ------------------------------------------------------------------

    def _detect_anomaly(self, engine: EngineState) -> bool:
        """
        Flag anomaly when >= 3 degradation sensors show z-score > 2.5
        relative to recent history.  This replaces the previous random-based
        detection with a physics-informed approach.
        """
        history = getattr(engine, 'sensor_history', [])
        if len(history) < 5:
            return False

        current = history[-1]
        anomaly_count = 0

        for sensor in DEGRADATION_SENSORS:
            if sensor not in current:
                continue
            values = [h.get(sensor, 0.0) for h in history[:-1]]
            if len(values) < 3:
                continue
            mean_val = np.mean(values)
            std_val = np.std(values)
            if std_val < 1e-6:
                continue
            z_score = abs(current[sensor] - mean_val) / std_val
            if z_score > 2.5:
                anomaly_count += 1

        return anomaly_count >= 3

    # ------------------------------------------------------------------
    # Sensor dataframe for model inference
    # ------------------------------------------------------------------

    def create_sensor_dataframe(self, engine: EngineState,
                                sequence_length: int = 50) -> pd.DataFrame:
        """
        Return the last *sequence_length* rows of sensor data in the exact
        scrambled feature order expected by the trained models.
        Only the 24 feature columns are returned (no metadata).
        """
        if not self.use_real_data or engine.trajectory_data is None:
            return self._create_simulated_dataframe(engine, sequence_length)

        end_idx = engine.current_index + 1
        start_idx = max(0, end_idx - sequence_length)
        historical = engine.trajectory_data.iloc[start_idx:end_idx].copy()

        if len(historical) == 0:
            return self._create_simulated_dataframe(engine, sequence_length)

        missing = [col for col in SCRAMBLED_ORDER if col not in historical.columns]
        if missing:
            raise ValueError(f"Trajectory missing required features: {missing}")

        return historical[SCRAMBLED_ORDER].copy()

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def apply_maintenance(self, engine: EngineState,
                          recovery_amount: float = 30) -> EngineState:
        """Apply maintenance: recover RUL, clear anomaly flags."""
        if engine.current_rul < 20:
            actual_recovery = min(recovery_amount, 50)
        elif engine.current_rul < 50:
            actual_recovery = min(recovery_amount, 40)
        else:
            actual_recovery = recovery_amount

        # Cap at 130 (max RUL), but never DECREASE the RUL
        new_rul = min(engine.current_rul + actual_recovery, 130)
        engine.current_rul = max(engine.current_rul, new_rul)
        engine.last_maintenance_cycle = engine.current_cycle
        engine.health_status = self._determine_health_status(engine.current_rul)
        engine.anomaly_detected = False
        if hasattr(engine, 'sensor_history'):
            engine.sensor_history = []
        return engine

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _determine_health_status(self, rul: float) -> str:
        if rul > 80:
            return "Healthy"
        elif rul > 30:
            return "Warning"
        else:
            return "Critical"

    def get_engine_summary(self, engine: EngineState) -> Dict:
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
            'using_real_data': self.use_real_data,
        }

    # ------------------------------------------------------------------
    # Fallback (synthetic) simulation
    # ------------------------------------------------------------------

    def _initialize_simulated_engine(self, engine_id: int,
                                     initial_rul: float) -> EngineState:
        return EngineState(
            engine_id=engine_id,
            current_cycle=0,
            current_rul=initial_rul or 100,
            dataset_type=self.dataset_type,
            operating_condition=1,
            health_status="Healthy",
            total_flights=0,
            sensor_readings={
                'op_setting1': 0.0025, 'op_setting2': 0.0003, 'op_setting3': 100.0,
                **{f'sensor_{i}': 500.0 for i in range(1, 22)}
            },
            degradation_rate=0.5,
            anomaly_detected=False,
            last_maintenance_cycle=0,
            trajectory_data=None,
            current_index=0,
            sensor_history=[],
        )

    def _simulate_cycle_synthetic(self, engine: EngineState,
                                  mode: FlightMode) -> EngineState:
        engine.current_cycle += 1
        engine.current_rul = max(0, engine.current_rul - 0.5)
        engine.total_flights += 1
        engine.health_status = self._determine_health_status(engine.current_rul)
        return engine

    def _create_simulated_dataframe(self, engine: EngineState,
                                    sequence_length: int) -> pd.DataFrame:
        """Fallback: generate synthetic sensor data in scrambled order."""
        np.random.seed(engine.engine_id)
        sensor_ranges = {
            1: (518, 520), 2: (641, 644), 3: (1585, 1595), 4: (1400, 1410),
            5: (14, 15), 6: (21, 22), 7: (550, 555), 8: (2380, 2390),
            9: (9050, 9080), 10: (1.2, 1.4), 11: (47, 48), 12: (520, 523),
            13: (2385, 2390), 14: (8130, 8160), 15: (8.4, 8.5), 16: (0.02, 0.04),
            17: (390, 395), 18: (2385, 2390), 19: (100, 100), 20: (38, 39),
            21: (23, 24)
        }
        all_data = {
            'op_setting1': np.random.uniform(-0.01, 0.01, sequence_length),
            'op_setting2': np.random.uniform(-0.01, 0.01, sequence_length),
            'op_setting3': np.full(sequence_length, 100.0),
        }
        for i in range(1, 22):
            low, high = sensor_ranges[i]
            all_data[f'sensor_{i}'] = np.random.uniform(low, high, sequence_length)
        return pd.DataFrame(all_data)[SCRAMBLED_ORDER]
