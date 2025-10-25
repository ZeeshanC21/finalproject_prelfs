"""
Fleet State Manager - Maintains current state of all engines in the fleet
Handles state persistence, history tracking, and fleet-wide analytics
"""

import json
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime
from dataclasses import asdict
from dashboard.data.real_data_flight_simulator import EngineState

class FleetStateManager:
    """
    Manages the current state of all engines in the fleet
    Tracks historical data and provides fleet-wide analytics
    """
    
    def __init__(self):
        self.fleet: Dict[str, Dict[int, EngineState]] = {}  # dataset -> engine_id -> state
        self.history: List[Dict] = []
        self.alerts: List[Dict] = []
        self.maintenance_schedule: List[Dict] = []
        
    def initialize_fleet(self, dataset: str, num_engines: int, 
                        simulator) -> Dict[int, EngineState]:
        """Initialize a fleet of engines"""
        self.fleet[dataset] = {}
        
        for i in range(1, num_engines + 1):
            # Random initial RUL between 80-130
            initial_rul = np.random.randint(80, 130)
            engine = simulator.initialize_engine(i, initial_rul)
            self.fleet[dataset][i] = engine
            
            # Log initialization
            self._log_event({
                'timestamp': datetime.now().isoformat(),
                'event_type': 'engine_initialized',
                'engine_id': i,
                'dataset': dataset,
                'initial_rul': initial_rul
            })
        
        return self.fleet[dataset]
    
    def update_engine_state(self, dataset: str, engine_id: int, 
                           new_state: EngineState):
        """Update an engine's state and log to history"""
        if dataset not in self.fleet or engine_id not in self.fleet[dataset]:
            raise ValueError(f"Engine {engine_id} not found in dataset {dataset}")
        
        old_state = self.fleet[dataset][engine_id]
        self.fleet[dataset][engine_id] = new_state
        
        # Log state change
        self._log_state_change(dataset, engine_id, old_state, new_state)
        
        # Check for alerts
        self._check_and_generate_alerts(dataset, engine_id, new_state)
    
    def _log_state_change(self, dataset: str, engine_id: int,
                         old_state: EngineState, new_state: EngineState):
        """Log engine state changes to history"""
        history_entry = {
            'timestamp': datetime.now().isoformat(),
            'dataset': dataset,
            'engine_id': engine_id,
            'cycle': new_state.current_cycle,
            'rul': new_state.current_rul,
            'rul_change': new_state.current_rul - old_state.current_rul,
            'health_status': new_state.health_status,
            'degradation_rate': new_state.degradation_rate,
            'anomaly_detected': new_state.anomaly_detected
        }
        
        self.history.append(history_entry)
        
        # Keep only last 1000 entries
        if len(self.history) > 1000:
            self.history = self.history[-1000:]
    
    def _check_and_generate_alerts(self, dataset: str, engine_id: int,
                                   state: EngineState):
        """Check engine state and generate alerts if necessary"""
        alerts = []
        
        # Critical RUL alert
        if state.current_rul < 30 and state.health_status == "Critical":
            alerts.append({
                'timestamp': datetime.now().isoformat(),
                'engine_id': engine_id,
                'dataset': dataset,
                'alert_type': 'CRITICAL_RUL',
                'severity': 'HIGH',
                'message': f"Engine {engine_id} RUL critically low: {state.current_rul:.1f} cycles",
                'recommended_action': 'Schedule immediate maintenance'
            })
        
        # Warning threshold alert
        elif state.current_rul < 80 and state.health_status == "Warning":
            alerts.append({
                'timestamp': datetime.now().isoformat(),
                'engine_id': engine_id,
                'dataset': dataset,
                'alert_type': 'WARNING_RUL',
                'severity': 'MEDIUM',
                'message': f"Engine {engine_id} approaching maintenance threshold: {state.current_rul:.1f} cycles",
                'recommended_action': 'Schedule maintenance within next 30 cycles'
            })
        
        # Anomaly alert
        if state.anomaly_detected:
            alerts.append({
                'timestamp': datetime.now().isoformat(),
                'engine_id': engine_id,
                'dataset': dataset,
                'alert_type': 'ANOMALY_DETECTED',
                'severity': 'HIGH',
                'message': f"Operational anomaly detected in Engine {engine_id}",
                'recommended_action': 'Investigate sensor readings and conduct inspection'
            })
        
        # Rapid degradation alert
        if state.degradation_rate > 2.0:
            alerts.append({
                'timestamp': datetime.now().isoformat(),
                'engine_id': engine_id,
                'dataset': dataset,
                'alert_type': 'RAPID_DEGRADATION',
                'severity': 'HIGH',
                'message': f"Engine {engine_id} showing rapid degradation: {state.degradation_rate:.2f} cycles/flight",
                'recommended_action': 'Reduce flight stress and schedule early maintenance'
            })
        
        # Add all alerts
        for alert in alerts:
            self.alerts.append(alert)
            self._log_event({**alert, 'event_type': 'alert_generated'})
        
        # Keep only last 100 alerts
        if len(self.alerts) > 100:
            self.alerts = self.alerts[-100:]
    
    def _log_event(self, event: Dict):
        """Log general events"""
        # This could be extended to write to file or database
        pass
    
    def get_fleet_summary(self, dataset: str) -> Dict:
        """Get comprehensive fleet summary"""
        if dataset not in self.fleet:
            return {}
        
        engines = self.fleet[dataset].values()
        
        summary = {
            'total_engines': len(engines),
            'healthy_count': sum(1 for e in engines if e.health_status == "Healthy"),
            'warning_count': sum(1 for e in engines if e.health_status == "Warning"),
            'critical_count': sum(1 for e in engines if e.health_status == "Critical"),
            'average_rul': np.mean([e.current_rul for e in engines]),
            'min_rul': min(e.current_rul for e in engines),
            'max_rul': max(e.current_rul for e in engines),
            'total_cycles': sum(e.current_cycle for e in engines),
            'total_flights': sum(e.total_flights for e in engines),
            'avg_degradation_rate': np.mean([e.degradation_rate for e in engines]),
            'active_alerts': len([a for a in self.alerts if a['dataset'] == dataset])
        }
        
        return summary
    
    def get_engine_history(self, dataset: str, engine_id: int, 
                          last_n: int = 50) -> pd.DataFrame:
        """Get historical data for a specific engine"""
        engine_history = [
            entry for entry in self.history 
            if entry['dataset'] == dataset and entry['engine_id'] == engine_id
        ]
        
        if not engine_history:
            return pd.DataFrame()
        
        # Get last N entries
        recent_history = engine_history[-last_n:]
        df = pd.DataFrame(recent_history)
        
        return df
    
    def get_active_alerts(self, dataset: Optional[str] = None, 
                         severity: Optional[str] = None) -> List[Dict]:
        """Get active alerts, optionally filtered by dataset and severity"""
        alerts = self.alerts
        
        if dataset:
            alerts = [a for a in alerts if a['dataset'] == dataset]
        
        if severity:
            alerts = [a for a in alerts if a['severity'] == severity]
        
        return alerts
    
    def schedule_maintenance(self, dataset: str, engine_id: int, 
                           scheduled_date: str, priority: str = "MEDIUM"):
        """Schedule maintenance for an engine"""
        maintenance_entry = {
            'timestamp': datetime.now().isoformat(),
            'scheduled_date': scheduled_date,
            'dataset': dataset,
            'engine_id': engine_id,
            'priority': priority,
            'status': 'SCHEDULED',
            'current_rul': self.fleet[dataset][engine_id].current_rul
        }
        
        self.maintenance_schedule.append(maintenance_entry)
        
        self._log_event({
            **maintenance_entry,
            'event_type': 'maintenance_scheduled'
        })
    
    def get_maintenance_schedule(self, dataset: Optional[str] = None) -> List[Dict]:
        """Get scheduled maintenance"""
        schedule = self.maintenance_schedule
        
        if dataset:
            schedule = [m for m in schedule if m['dataset'] == dataset]
        
        return schedule
    
    def export_fleet_state(self, dataset: str) -> str:
        """Export current fleet state as JSON"""
        if dataset not in self.fleet:
            return "{}"
        
        export_data = {
            'dataset': dataset,
            'timestamp': datetime.now().isoformat(),
            'engines': {}
        }
        
        for engine_id, engine in self.fleet[dataset].items():
            export_data['engines'][engine_id] = {
                'engine_id': engine.engine_id,
                'current_cycle': engine.current_cycle,
                'current_rul': engine.current_rul,
                'health_status': engine.health_status,
                'total_flights': engine.total_flights,
                'degradation_rate': engine.degradation_rate
            }
        
        return json.dumps(export_data, indent=2)
    
    def get_fleet_performance_metrics(self, dataset: str) -> Dict:
        """Calculate fleet performance metrics"""
        if dataset not in self.fleet:
            return {}
        
        engines = list(self.fleet[dataset].values())
        
        # Calculate metrics
        rul_values = [e.current_rul for e in engines]
        degradation_rates = [e.degradation_rate for e in engines]
        
        metrics = {
            'fleet_efficiency': self._calculate_fleet_efficiency(engines),
            'maintenance_urgency_score': self._calculate_maintenance_urgency(engines),
            'fleet_health_index': self._calculate_health_index(engines),
            'predicted_downtime_hours': self._estimate_downtime(engines),
            'cost_risk_score': self._calculate_cost_risk(engines)
        }
        
        return metrics
    
    def _calculate_fleet_efficiency(self, engines: List[EngineState]) -> float:
        """Calculate overall fleet efficiency score (0-100)"""
        avg_rul = np.mean([e.current_rul for e in engines])
        efficiency = (avg_rul / 130) * 100
        return round(efficiency, 2)
    
    def _calculate_maintenance_urgency(self, engines: List[EngineState]) -> float:
        """Calculate maintenance urgency score (0-100, higher = more urgent)"""
        critical_count = sum(1 for e in engines if e.health_status == "Critical")
        warning_count = sum(1 for e in engines if e.health_status == "Warning")
        
        urgency = (critical_count * 10 + warning_count * 5) / len(engines) * 10
        return min(round(urgency, 2), 100)
    
    def _calculate_health_index(self, engines: List[EngineState]) -> float:
        """Calculate overall fleet health index (0-100)"""
        health_scores = {
            "Healthy": 100,
            "Warning": 60,
            "Critical": 20
        }
        
        avg_health = np.mean([health_scores[e.health_status] for e in engines])
        return round(avg_health, 2)
    
    def _estimate_downtime(self, engines: List[EngineState]) -> float:
        """Estimate total maintenance downtime in hours"""
        # Assume: Critical = 48h, Warning = 24h maintenance
        critical = sum(1 for e in engines if e.health_status == "Critical")
        warning = sum(1 for e in engines if e.health_status == "Warning")
        
        downtime = critical * 48 + warning * 24
        return downtime
    
    def _calculate_cost_risk(self, engines: List[EngineState]) -> float:
        """Calculate cost risk score (0-100)"""
        # Based on RUL and health status
        risk_scores = []
        for e in engines:
            if e.current_rul < 30:
                risk_scores.append(90)
            elif e.current_rul < 80:
                risk_scores.append(50)
            else:
                risk_scores.append(10)
        
        avg_risk = np.mean(risk_scores)
        return round(avg_risk, 2)


# Example usage
if __name__ == "__main__":
    from dashboard.data.real_data_flight_simulator import FlightSimulator, FlightMode
    
    print("=== Fleet State Manager Test ===\n")
    
    # Initialize
    manager = FleetStateManager()
    simulator = FlightSimulator("FD001")
    
    # Initialize fleet
    fleet = manager.initialize_fleet("FD001", 5, simulator)
    print(f"Initialized fleet with {len(fleet)} engines")
    
    # Simulate some cycles
    for engine_id in [1, 2]:
        engine = fleet[engine_id]
        for _ in range(10):
            engine = simulator.simulate_flight_cycle(engine, FlightMode.NORMAL)
        manager.update_engine_state("FD001", engine_id, engine)
    
    # Get fleet summary
    summary = manager.get_fleet_summary("FD001")
    print(f"\nFleet Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    
    # Get alerts
    alerts = manager.get_active_alerts("FD001")
    print(f"\nActive Alerts: {len(alerts)}")
    
    # Get performance metrics
    metrics = manager.get_fleet_performance_metrics("FD001")
    print(f"\nPerformance Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")