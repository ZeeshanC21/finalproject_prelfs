"""
Fleet Management System

This module handles fleet-wide RUL predictions, health monitoring,
and aircraft assignment optimization.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.preprocessing import StandardScaler


class HealthStatusManager:
    """Manages health status classification and monitoring"""
    
    HEALTH_THRESHOLDS = {
        'Critical': 30,
        'Warning': 80,
        'Healthy': float('inf')
    }
    
    STATUS_COLORS = {
        'Critical': '🔴',
        'Warning': '🟡', 
        'Healthy': '🟢',
        'New': '🔵'
    }
    
    @classmethod
    def get_health_status(cls, rul: float) -> str:
        """
        Determine health status based on RUL value
        
        Args:
            rul: Remaining Useful Life in cycles
            
        Returns:
            Health status string
        """
        for status, threshold in cls.HEALTH_THRESHOLDS.items():
            if rul <= threshold:
                return status
        return 'New'
    
    @classmethod
    def get_status_emoji(cls, status: str) -> str:
        """Get emoji representation for status"""
        return cls.STATUS_COLORS.get(status, '⚪')
    
    @classmethod
    def get_fleet_health_summary(cls, fleet_predictions: Dict) -> Dict:
        """
        Generate fleet-wide health summary
        
        Args:
            fleet_predictions: Dictionary of aircraft predictions
            
        Returns:
            Dictionary with health statistics
        """
        if not fleet_predictions:
            return {}
        
        status_counts = {}
        total_aircraft = len(fleet_predictions)
        
        for prediction in fleet_predictions.values():
            status = prediction['health_status']
            status_counts[status] = status_counts.get(status, 0) + 1
        
        # Calculate percentages
        health_summary = {
            'total_aircraft': total_aircraft,
            'status_counts': status_counts,
            'status_percentages': {
                status: (count / total_aircraft) * 100 
                for status, count in status_counts.items()
            },
            'critical_aircraft': status_counts.get('Critical', 0),
            'avg_rul': np.mean([p['predicted_rul'] for p in fleet_predictions.values()]),
            'min_rul': min([p['predicted_rul'] for p in fleet_predictions.values()]),
            'max_rul': max([p['predicted_rul'] for p in fleet_predictions.values()])
        }
        
        return health_summary


class PredictionConfidenceEstimator:
    """Estimates prediction confidence using various methods"""
    
    @staticmethod
    def monte_carlo_dropout(model, X: np.ndarray, n_samples: int = 10) -> Tuple[float, float]:
        """
        Calculate prediction confidence using Monte Carlo Dropout
        
        Args:
            model: Trained model with dropout layers
            X: Input data for prediction
            n_samples: Number of MC samples
            
        Returns:
            Tuple of (mean_prediction, confidence_score)
        """
        predictions = []
        
        for _ in range(n_samples):
            # Enable dropout during inference
            pred = model(X, training=True).numpy().flatten()[0]
            predictions.append(pred)
        
        mean_pred = np.mean(predictions)
        std_pred = np.std(predictions)
        
        # Confidence score: higher values indicate more confidence
        confidence = 1.0 / (1.0 + std_pred)
        confidence = min(confidence, 1.0)
        
        return mean_pred, confidence
    
    @staticmethod
    def ensemble_confidence(models: List, X: np.ndarray) -> Tuple[float, float]:
        """
        Calculate confidence using ensemble of models
        
        Args:
            models: List of trained models
            X: Input data
            
        Returns:
            Tuple of (mean_prediction, confidence_score)
        """
        if not models:
            raise ValueError("Models list cannot be empty")
        
        predictions = []
        for model in models:
            pred = model.predict(X, verbose=0).flatten()[0]
            predictions.append(pred)
        
        mean_pred = np.mean(predictions)
        std_pred = np.std(predictions)
        
        # Confidence based on ensemble agreement
        confidence = 1.0 / (1.0 + std_pred)
        confidence = min(confidence, 1.0)
        
        return mean_pred, confidence


class FleetRULPredictor:
    """Handles fleet-wide RUL predictions"""
    
    def __init__(self, model, scaler: StandardScaler, feature_columns: List[str]):
        """
        Initialize fleet RUL predictor
        
        Args:
            model: Trained RUL prediction model
            scaler: Fitted feature scaler
            feature_columns: List of feature column names
        """
        self.model = model
        self.scaler = scaler
        self.feature_columns = feature_columns
        self.health_manager = HealthStatusManager()
        self.confidence_estimator = PredictionConfidenceEstimator()
    
    def predict_single_aircraft(self, sensor_data: pd.DataFrame, 
                               aircraft_id: str, sequence_length: int = 50,
                               confidence_method: str = 'monte_carlo') -> Dict:
        """
        Predict RUL for a single aircraft
        
        Args:
            sensor_data: DataFrame with sensor readings
            aircraft_id: Unique aircraft identifier
            sequence_length: Length of input sequences
            confidence_method: Method for confidence estimation
            
        Returns:
            Dictionary with prediction results
        """
        if len(sensor_data) < sequence_length:
            return {
                'aircraft_id': aircraft_id,
                'predicted_rul': None,
                'confidence': 0.0,
                'health_status': 'Insufficient Data',
                'error': f'Need at least {sequence_length} data points, got {len(sensor_data)}',
                'last_updated': pd.Timestamp.now()
            }
        
        try:
            # Get latest sequence
            latest_sequence = sensor_data[self.feature_columns].tail(sequence_length)
            
            # Scale features
            sequence_scaled = self.scaler.transform(latest_sequence)
            X = sequence_scaled.reshape(1, sequence_length, -1)
            
            # Predict RUL with confidence
            if confidence_method == 'monte_carlo':
                rul_pred, confidence = self.confidence_estimator.monte_carlo_dropout(self.model, X)
            else:
                rul_pred = self.model.predict(X, verbose=0)[0][0]
                confidence = 0.8  # Default confidence
            
            # Ensure non-negative RUL
            rul_pred = max(0, rul_pred)
            
            # Get health status
            health_status = self.health_manager.get_health_status(rul_pred)
            
            return {
                'aircraft_id': aircraft_id,
                'predicted_rul': rul_pred,
                'confidence': confidence,
                'health_status': health_status,
                'last_updated': pd.Timestamp.now(),
                'data_points_used': sequence_length,
                'latest_cycle': sensor_data.get('cycle', [0]).iloc[-1] if 'cycle' in sensor_data.columns else None
            }
            
        except Exception as e:
            return {
                'aircraft_id': aircraft_id,
                'predicted_rul': None,
                'confidence': 0.0,
                'health_status': 'Error',
                'error': str(e),
                'last_updated': pd.Timestamp.now()
            }
    
    def predict_fleet_rul(self, fleet_sensor_data: Dict[str, pd.DataFrame], 
                         sequence_length: int = 50) -> Dict[str, Dict]:
        """
        Predict RUL for entire fleet
        
        Args:
            fleet_sensor_data: Dictionary mapping aircraft_id to sensor data
            sequence_length: Length of input sequences
            
        Returns:
            Dictionary mapping aircraft_id to prediction results
        """
        fleet_predictions = {}
        
        print(f"🔮 Predicting RUL for {len(fleet_sensor_data)} aircraft...")
        
        for aircraft_id, sensor_data in fleet_sensor_data.items():
            prediction = self.predict_single_aircraft(
                sensor_data, aircraft_id, sequence_length
            )
            fleet_predictions[aircraft_id] = prediction
        
        # Generate fleet summary
        health_summary = self.health_manager.get_fleet_health_summary(fleet_predictions)
        
        print(f"✅ Fleet RUL prediction completed")
        print(f"   Total aircraft: {health_summary.get('total_aircraft', 0)}")
        print(f"   Critical: {health_summary.get('critical_aircraft', 0)}")
        print(f"   Average RUL: {health_summary.get('avg_rul', 0):.1f} cycles")
        
        return fleet_predictions
    
    def get_priority_aircraft(self, fleet_predictions: Dict[str, Dict], 
                             top_n: int = 5) -> List[Dict]:
        """
        Get aircraft prioritized by maintenance urgency
        
        Args:
            fleet_predictions: Fleet prediction results
            top_n: Number of top priority aircraft to return
            
        Returns:
            List of aircraft sorted by maintenance priority
        """
        # Filter valid predictions
        valid_predictions = [
            pred for pred in fleet_predictions.values()
            if pred['predicted_rul'] is not None
        ]
        
        # Sort by RUL (ascending) and confidence (descending)
        priority_list = sorted(
            valid_predictions,
            key=lambda x: (x['predicted_rul'], -x['confidence'])
        )
        
        return priority_list[:top_n]


class MaintenanceScheduler:
    """Handles maintenance scheduling based on RUL predictions"""
    
    def __init__(self, maintenance_threshold: int = 50, 
                 maintenance_duration_days: int = 3):
        """
        Initialize maintenance scheduler
        
        Args:
            maintenance_threshold: RUL threshold for scheduling maintenance
            maintenance_duration_days: Expected maintenance duration
        """
        self.maintenance_threshold = maintenance_threshold
        self.maintenance_duration_days = maintenance_duration_days
    
    def generate_maintenance_schedule(self, fleet_predictions: Dict[str, Dict],
                                    current_date: pd.Timestamp = None) -> pd.DataFrame:
        """
        Generate maintenance schedule based on RUL predictions
        
        Args:
            fleet_predictions: Fleet prediction results
            current_date: Current date for scheduling
            
        Returns:
            DataFrame with maintenance schedule
        """
        if current_date is None:
            current_date = pd.Timestamp.now()
        
        maintenance_schedule = []
        
        for aircraft_id, prediction in fleet_predictions.items():
            rul = prediction.get('predicted_rul')
            
            if rul is not None and rul <= self.maintenance_threshold:
                # Calculate maintenance priority and suggested date
                priority = 'High' if rul <= 20 else 'Medium' if rul <= 40 else 'Low'
                
                # Estimate when maintenance should be scheduled
                days_until_maintenance = max(1, int(rul * 0.8))  # 80% of RUL
                suggested_date = current_date + pd.Timedelta(days=days_until_maintenance)
                
                maintenance_schedule.append({
                    'aircraft_id': aircraft_id,
                    'current_rul': rul,
                    'priority': priority,
                    'suggested_start_date': suggested_date,
                    'suggested_end_date': suggested_date + pd.Timedelta(days=self.maintenance_duration_days),
                    'confidence': prediction.get('confidence', 0.0),
                    'health_status': prediction.get('health_status', 'Unknown')
                })
        
        # Convert to DataFrame and sort by priority and RUL
        if maintenance_schedule:
            schedule_df = pd.DataFrame(maintenance_schedule)
            priority_order = {'High': 1, 'Medium': 2, 'Low': 3}
            schedule_df['priority_order'] = schedule_df['priority'].map(priority_order)
            schedule_df = schedule_df.sort_values(['priority_order', 'current_rul'])
            schedule_df = schedule_df.drop('priority_order', axis=1)
            return schedule_df
        else:
            return pd.DataFrame()
    
    def estimate_maintenance_costs(self, maintenance_schedule: pd.DataFrame,
                                 cost_per_day: float = 50000) -> Dict:
        """
        Estimate maintenance costs based on schedule
        
        Args:
            maintenance_schedule: Maintenance schedule DataFrame
            cost_per_day: Cost per day of maintenance
            
        Returns:
            Dictionary with cost estimates
        """
        if maintenance_schedule.empty:
            return {'total_cost': 0, 'aircraft_count': 0, 'avg_cost_per_aircraft': 0}
        
        total_aircraft = len(maintenance_schedule)
        total_cost = total_aircraft * self.maintenance_duration_days * cost_per_day
        
        cost_by_priority = maintenance_schedule.groupby('priority').size() * self.maintenance_duration_days * cost_per_day
        
        return {
            'total_cost': total_cost,
            'aircraft_count': total_aircraft,
            'avg_cost_per_aircraft': total_cost / total_aircraft if total_aircraft > 0 else 0,
            'cost_by_priority': cost_by_priority.to_dict(),
            'maintenance_days_total': total_aircraft * self.maintenance_duration_days
        }


class FleetOptimizationSystem:
    """Main fleet optimization system combining all components"""
    
    def __init__(self, rul_model, scaler: StandardScaler, feature_columns: List[str]):
        """
        Initialize fleet optimization system
        
        Args:
            rul_model: Trained RUL prediction model
            scaler: Fitted feature scaler
            feature_columns: List of feature column names
        """
        self.rul_predictor = FleetRULPredictor(rul_model, scaler, feature_columns)
        self.maintenance_scheduler = MaintenanceScheduler()
        self.health_manager = HealthStatusManager()
    
    def run_fleet_analysis(self, fleet_sensor_data: Dict[str, pd.DataFrame],
                          sequence_length: int = 50) -> Dict:
        """
        Run comprehensive fleet analysis
        
        Args:
            fleet_sensor_data: Dictionary of sensor data by aircraft
            sequence_length: Sequence length for predictions
            
        Returns:
            Dictionary with complete analysis results
        """
        print("🏭 Starting comprehensive fleet analysis...")
        
        # Step 1: Predict fleet RUL
        fleet_predictions = self.rul_predictor.predict_fleet_rul(
            fleet_sensor_data, sequence_length
        )
        
        # Step 2: Generate maintenance schedule
        maintenance_schedule = self.maintenance_scheduler.generate_maintenance_schedule(
            fleet_predictions
        )
        
        # Step 3: Calculate costs
        maintenance_costs = self.maintenance_scheduler.estimate_maintenance_costs(
            maintenance_schedule
        )
        
        # Step 4: Get priority aircraft
        priority_aircraft = self.rul_predictor.get_priority_aircraft(fleet_predictions)
        
        # Step 5: Generate health summary
        health_summary = self.health_manager.get_fleet_health_summary(fleet_predictions)
        
        results = {
            'fleet_predictions': fleet_predictions,
            'maintenance_schedule': maintenance_schedule,
            'maintenance_costs': maintenance_costs,
            'priority_aircraft': priority_aircraft,
            'health_summary': health_summary,
            'analysis_timestamp': pd.Timestamp.now()
        }
        
        print("✅ Fleet analysis completed successfully")
        return results
    
    def generate_fleet_report(self, analysis_results: Dict) -> str:
        """
        Generate comprehensive fleet report
        
        Args:
            analysis_results: Results from run_fleet_analysis
            
        Returns:
            Formatted string report
        """
        health_summary = analysis_results['health_summary']
        maintenance_costs = analysis_results['maintenance_costs']
        priority_aircraft = analysis_results['priority_aircraft']
        
        report = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                            FLEET HEALTH REPORT                              ║
║                        Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}                         ║
╠══════════════════════════════════════════════════════════════════════════════╣

📊 FLEET OVERVIEW
   • Total Aircraft: {health_summary.get('total_aircraft', 0)}
   • Average RUL: {health_summary.get('avg_rul', 0):.1f} cycles
   • RUL Range: {health_summary.get('min_rul', 0):.1f} - {health_summary.get('max_rul', 0):.1f} cycles

🏥 HEALTH STATUS DISTRIBUTION
        """
        
        for status, count in health_summary.get('status_counts', {}).items():
            percentage = health_summary.get('status_percentages', {}).get(status, 0)
            emoji = self.health_manager.get_status_emoji(status)
            report += f"   {emoji} {status}: {count} aircraft ({percentage:.1f}%)\n"
        
        report += f"""
💰 MAINTENANCE COSTS
   • Aircraft requiring maintenance: {maintenance_costs.get('aircraft_count', 0)}
   • Estimated total cost: ₹{maintenance_costs.get('total_cost', 0):,.0f}
   • Average cost per aircraft: ₹{maintenance_costs.get('avg_cost_per_aircraft', 0):,.0f}
   • Total maintenance days: {maintenance_costs.get('maintenance_days_total', 0)}

🚨 TOP PRIORITY AIRCRAFT
        """
        
        for i, aircraft in enumerate(priority_aircraft[:3], 1):
            status_emoji = self.health_manager.get_status_emoji(aircraft['health_status'])
            report += f"   {i}. {aircraft['aircraft_id']}: RUL={aircraft['predicted_rul']:.1f} {status_emoji}\n"
        
        report += """
╚══════════════════════════════════════════════════════════════════════════════╝
        """
        
        return report