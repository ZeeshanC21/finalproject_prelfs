"""
Algorithm 4: Advanced Real-Time Dashboard System and Intelligent Alert Management
Implementation of real-time monitoring and alert systems
"""

import asyncio
import json
import logging
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set, Callable
from dataclasses import dataclass, asdict
from enum import Enum
import threading
from collections import defaultdict, deque
import numpy as np

class AlertLevel(Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"
    EMERGENCY = "emergency"

class AlertType(Enum):
    RUL_BASED = "rul_based"
    TREND_BASED = "trend_based"
    ANOMALY_BASED = "anomaly_based"
    SENSOR_HEALTH = "sensor_health"
    PERFORMANCE_BASED = "performance_based"
    FLEET_LEVEL = "fleet_level"

class DeliveryMethod(Enum):
    EMAIL = "email"
    SMS = "sms"
    DASHBOARD = "dashboard"
    MOBILE_PUSH = "mobile_push"
    SLACK = "slack"

@dataclass
class Alert:
    id: str
    engine_id: str
    alert_type: AlertType
    level: AlertLevel
    message: str
    timestamp: datetime
    priority: float
    recommended_actions: List[str]
    escalation_path: List[str]
    requires_follow_up: bool = False
    follow_up_interval: int = 60  # minutes
    context_data: Dict = None
    acknowledged: bool = False
    resolved: bool = False

@dataclass
class DashboardMetrics:
    timestamp: datetime
    fleet_overview: Dict
    live_engine_data: Dict
    rul_predictions: Dict
    maintenance_status: Dict
    performance_kpis: Dict
    cost_metrics: Dict
    alerts_summary: Dict

class RealTimeDashboard:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.dashboard_active = True
        self.connected_clients = {}
        self.dashboard_refresh_interval = 5  # seconds
        self.performance_threshold = 2.0  # seconds
        self.user_roles = {}
        self.dashboard_data_cache = {}
        
    def start_dashboard(self):
        """Start the real-time dashboard system"""
        self.dashboard_thread = threading.Thread(target=self.update_realtime_dashboard)
        self.dashboard_thread.daemon = True
        self.dashboard_thread.start()
        self.logger.info("Real-time dashboard started")
    
    def stop_dashboard(self):
        """Stop the real-time dashboard system"""
        self.dashboard_active = False
        if hasattr(self, 'dashboard_thread'):
            self.dashboard_thread.join()
        self.logger.info("Real-time dashboard stopped")
    
    def update_realtime_dashboard(self):
        """
        Algorithm 4.1: Advanced Real-Time Dashboard System
        Main dashboard update loop
        """
        while self.dashboard_active:
            start_time = time.time()
            
            try:
                # Collect real-time data from all sources
                real_time_metrics = self._collect_realtime_metrics()
                
                # Process data for different dashboard views
                dashboard_views = self._generate_dashboard_views(real_time_metrics)
                
                # Update dashboard components with role-based access
                self._update_connected_clients(dashboard_views)
                
                # Performance monitoring
                self._monitor_dashboard_performance(start_time)
                
            except Exception as e:
                self.logger.error(f"Dashboard update error: {str(e)}")
            
            time.sleep(self.dashboard_refresh_interval)
    
    def _collect_realtime_metrics(self) -> DashboardMetrics:
        """Collect real-time metrics from all system components"""
        return DashboardMetrics(
            timestamp=datetime.now(),
            fleet_overview=self._get_comprehensive_fleet_overview(),
            live_engine_data=self._collect_live_sensor_streams(),
            rul_predictions=self._get_latest_rul_predictions(),
            maintenance_status=self._get_current_maintenance_activities(),
            performance_kpis=self._calculate_realtime_kpis(),
            cost_metrics=self._get_current_cost_metrics(),
            alerts_summary=self._get_active_alerts_summary()
        )
    
    def _get_comprehensive_fleet_overview(self) -> Dict:
        """Get comprehensive fleet overview data"""
        return {
            'total_engines': 150,
            'active_engines': 142,
            'maintenance_engines': 8,
            'health_distribution': {
                'healthy': 120,
                'warning': 18,
                'critical': 4,
                'emergency': 0
            },
            'average_rul': 78.5,
            'fleet_efficiency': 0.94,
            'operational_readiness': 0.89
        }
    
    def _collect_live_sensor_streams(self) -> Dict:
        """Collect live sensor data streams"""
        # Simulated real-time sensor data
        engines_data = {}
        for engine_id in range(1, 151):  # 150 engines
            engines_data[f"engine_{engine_id}"] = {
                'temperature': np.random.normal(750, 50),
                'pressure': np.random.normal(45, 5),
                'vibration': np.random.normal(2.5, 0.5),
                'fuel_flow': np.random.normal(1200, 100),
                'rpm': np.random.normal(12000, 500),
                'timestamp': datetime.now()
            }
        return engines_data
    
    def _get_latest_rul_predictions(self) -> Dict:
        """Get latest RUL predictions for all engines"""
        predictions = {}
        for engine_id in range(1, 151):
            predictions[f"engine_{engine_id}"] = {
                'predicted_rul': np.random.uniform(10, 100),
                'confidence': np.random.uniform(0.7, 0.98),
                'trend': np.random.choice(['improving', 'stable', 'degrading']),
                'last_updated': datetime.now()
            }
        return predictions
    
    def _get_current_maintenance_activities(self) -> Dict:
        """Get current maintenance activities status"""
        return {
            'scheduled_today': 3,
            'in_progress': 2,
            'completed_today': 1,
            'overdue': 0,
            'emergency_maintenance': 0,
            'resource_utilization': {
                'bays': 0.75,
                'technicians': 0.68,
                'equipment': 0.82
            }
        }
    
    def _calculate_realtime_kpis(self) -> Dict:
        """Calculate real-time KPIs"""
        return {
            'fleet_availability': 0.947,
            'maintenance_efficiency': 0.923,
            'cost_per_flight_hour': 245.50,
            'prediction_accuracy': 0.912,
            'alert_response_time': 4.2,  # minutes
            'system_uptime': 0.999,
            'fuel_efficiency': 0.895
        }
    
    def _get_current_cost_metrics(self) -> Dict:
        """Get current cost metrics"""
        return {
            'daily_maintenance_cost': 45230.00,
            'projected_monthly_savings': 125000.00,
            'cost_per_engine_per_day': 301.53,
            'emergency_maintenance_cost': 0.00,
            'parts_inventory_value': 2450000.00,
            'roi_current_month': 0.18
        }
    
    def _get_active_alerts_summary(self) -> Dict:
        """Get summary of active alerts"""
        return {
            'total_active': 7,
            'by_level': {
                'info': 3,
                'warning': 3,
                'critical': 1,
                'emergency': 0
            },
            'by_type': {
                'rul_based': 2,
                'trend_based': 2,
                'anomaly_based': 1,
                'sensor_health': 1,
                'performance_based': 1
            },
            'unacknowledged': 3,
            'avg_response_time': 6.8  # minutes
        }
    
    def _generate_dashboard_views(self, metrics: DashboardMetrics) -> Dict:
        """Process data for different dashboard views"""
        return {
            'executive_summary': self._generate_executive_dashboard(metrics),
            'technical_details': self._generate_technical_dashboard(metrics),
            'maintenance_focus': self._generate_maintenance_dashboard(metrics),
            'fleet_map': self._generate_geographic_fleet_view(metrics)
        }
    
    def _generate_executive_dashboard(self, metrics: DashboardMetrics) -> Dict:
        """Generate executive summary dashboard"""
        return {
            'kpi_summary': {
                'fleet_availability': metrics.performance_kpis['fleet_availability'],
                'cost_efficiency': metrics.cost_metrics['roi_current_month'],
                'system_reliability': metrics.performance_kpis['system_uptime'],
                'maintenance_effectiveness': metrics.performance_kpis['maintenance_efficiency']
            },
            'trend_indicators': {
                'availability_trend': 'improving',
                'cost_trend': 'decreasing',
                'reliability_trend': 'stable'
            },
            'critical_alerts': [alert for alert in self._get_current_alerts() 
                              if alert.level in [AlertLevel.CRITICAL, AlertLevel.EMERGENCY]],
            'financial_summary': {
                'daily_savings': 3450.00,
                'monthly_projection': metrics.cost_metrics['projected_monthly_savings'],
                'maintenance_budget_utilization': 0.72
            }
        }
    
    def _generate_technical_dashboard(self, metrics: DashboardMetrics) -> Dict:
        """Generate technical details dashboard"""
        return {
            'engine_details': metrics.live_engine_data,
            'prediction_details': metrics.rul_predictions,
            'sensor_health': self._analyze_sensor_health(metrics.live_engine_data),
            'model_performance': {
                'accuracy': metrics.performance_kpis['prediction_accuracy'],
                'confidence_distribution': self._calculate_confidence_distribution(metrics.rul_predictions),
                'model_agreement': 0.89
            },
            'system_diagnostics': self._get_system_diagnostics()
        }
    
    def _generate_maintenance_dashboard(self, metrics: DashboardMetrics) -> Dict:
        """Generate maintenance-focused dashboard"""
        return {
            'maintenance_schedule': metrics.maintenance_status,
            'priority_queue': self._get_maintenance_priority_queue(),
            'resource_allocation': metrics.maintenance_status['resource_utilization'],
            'completion_metrics': {
                'on_time_completion': 0.94,
                'quality_score': 0.97,
                'rework_rate': 0.03
            },
            'upcoming_maintenance': self._get_upcoming_maintenance()
        }
    
    def _generate_geographic_fleet_view(self, metrics: DashboardMetrics) -> Dict:
        """Generate geographic fleet view"""
        return {
            'fleet_locations': self._get_fleet_geographic_data(),
            'regional_health': self._calculate_regional_health_metrics(),
            'weather_impact': self._assess_weather_impact(),
            'route_optimization': self._get_route_optimization_data()
        }
    
    def _update_connected_clients(self, dashboard_views: Dict):
        """Update all connected clients with authorized data"""
        for client_id, client_info in self.connected_clients.items():
            try:
                user_role = self.get_user_role(client_id)
                authorized_views = self._get_authorized_views(user_role)
                
                client_updates = self._filter_updates_by_authorization(
                    dashboard_views, authorized_views
                )
                
                # Push updates to client (would be implemented with WebSocket/Server-Sent Events)
                self._push_updates_to_client(client_id, client_updates)
                
            except Exception as e:
                self.logger.error(f"Error updating client {client_id}: {str(e)}")
    
    def get_user_role(self, client_id: str) -> str:
        """Get user role for authorization"""
        return self.user_roles.get(client_id, 'viewer')
    
    def _get_authorized_views(self, user_role: str) -> List[str]:
        """Get authorized views for user role"""
        role_permissions = {
            'executive': ['executive_summary', 'fleet_map'],
            'maintenance_manager': ['maintenance_focus', 'technical_details', 'fleet_map'],
            'technician': ['technical_details', 'maintenance_focus'],
            'operations': ['fleet_map', 'executive_summary', 'technical_details'],
            'viewer': ['executive_summary']
        }
        return role_permissions.get(user_role, ['executive_summary'])
    
    def _filter_updates_by_authorization(self, dashboard_views: Dict, authorized_views: List[str]) -> Dict:
        """Filter dashboard updates based on user authorization"""
        return {view: data for view, data in dashboard_views.items() 
                if view in authorized_views}
    
    def _push_updates_to_client(self, client_id: str, updates: Dict):
        """Push updates to specific client (placeholder for actual implementation)"""
        # This would be implemented with actual WebSocket or Server-Sent Events
        self.dashboard_data_cache[client_id] = {
            'last_update': datetime.now(),
            'data': updates
        }
    
    def _monitor_dashboard_performance(self, start_time: float):
        """Monitor dashboard performance"""
        processing_time = time.time() - start_time
        
        if processing_time > self.performance_threshold:
            self.logger.warning(f"Dashboard processing time exceeded threshold: {processing_time:.2f}s")
            self._optimize_dashboard_rendering()
    
    def _optimize_dashboard_rendering(self):
        """Optimize dashboard rendering performance"""
        # Implement performance optimizations
        self.dashboard_refresh_interval = min(10, self.dashboard_refresh_interval + 1)
        self.logger.info(f"Dashboard refresh interval increased to {self.dashboard_refresh_interval}s")
    
    def _analyze_sensor_health(self, sensor_data: Dict) -> Dict:
        """Analyze sensor health from live data"""
        sensor_health = {}
        for engine_id, data in sensor_data.items():
            health_score = 1.0
            issues = []
            
            # Check for sensor anomalies
            if data.get('temperature', 0) > 900 or data.get('temperature', 0) < 500:
                health_score -= 0.3
                issues.append('temperature_anomaly')
            
            if data.get('vibration', 0) > 5.0:
                health_score -= 0.2
                issues.append('excessive_vibration')
                
            sensor_health[engine_id] = {
                'health_score': max(0, health_score),
                'issues': issues,
                'status': 'healthy' if health_score > 0.8 else 'degraded'
            }
        
        return sensor_health
    
    def _calculate_confidence_distribution(self, predictions: Dict) -> Dict:
        """Calculate confidence distribution of predictions"""
        confidences = [pred['confidence'] for pred in predictions.values()]
        return {
            'mean_confidence': np.mean(confidences),
            'std_confidence': np.std(confidences),
            'low_confidence_count': sum(1 for c in confidences if c < 0.8),
            'high_confidence_count': sum(1 for c in confidences if c > 0.95)
        }
    
    def _get_system_diagnostics(self) -> Dict:
        """Get system diagnostics information"""
        return {
            'cpu_usage': 45.2,
            'memory_usage': 68.7,
            'disk_usage': 23.1,
            'network_latency': 12.3,
            'active_connections': len(self.connected_clients),
            'last_model_update': datetime.now() - timedelta(hours=2),
            'data_processing_rate': 1245.6  # records per second
        }

class IntelligentAlertSystem:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.alert_system_active = True
        self.alert_check_interval = 10  # seconds
        self.alert_rules = self._load_alert_configuration()
        self.alert_history = deque(maxlen=1000)
        self.active_alerts = {}
        self.notification_queues = defaultdict(list)
        
    def start_alert_system(self):
        """Start the intelligent alert system"""
        self.alert_thread = threading.Thread(target=self.manage_intelligent_alerts)
        self.alert_thread.daemon = True
        self.alert_thread.start()
        self.logger.info("Intelligent alert system started")
    
    def stop_alert_system(self):
        """Stop the alert system"""
        self.alert_system_active = False
        if hasattr(self, 'alert_thread'):
            self.alert_thread.join()
        self.logger.info("Alert system stopped")
    
    def manage_intelligent_alerts(self):
        """
        Algorithm 4.2: Intelligent Alert and Notification System
        Main alert management loop
        """
        while self.alert_system_active:
            try:
                current_alerts = self._process_fleet_alerts()
                
                for alert in current_alerts:
                    if not self._is_duplicate_alert(alert):
                        self._process_new_alert(alert)
                
                self._process_notification_queues()
                self._update_alert_effectiveness()
                
            except Exception as e:
                self.logger.error(f"Alert processing error: {str(e)}")
            
            time.sleep(self.alert_check_interval)
    
    def _load_alert_configuration(self) -> Dict:
        """Load alert configuration rules"""
        return {
            'rul_thresholds': {
                'critical': 10,
                'warning': 30,
                'info': 50
            },
            'trend_thresholds': {
                'degradation_rate': 0.1,
                'acceleration_threshold': 0.05
            },
            'anomaly_thresholds': {
                'temperature_deviation': 100,
                'pressure_deviation': 10,
                'vibration_threshold': 4.0
            },
            'sensor_thresholds': {
                'sensor_failure_probability': 0.8,
                'data_quality_threshold': 0.7
            },
            'performance_thresholds': {
                'efficiency_drop': 0.1,
                'fuel_consumption_increase': 0.15
            },
            'fleet_thresholds': {
                'fleet_availability': 0.85,
                'maintenance_overdue_rate': 0.05
            }
        }
    
    def _process_fleet_alerts(self) -> List[Alert]:
        """Process alerts for entire fleet"""
        current_alerts = []
        
        # Get current fleet data (would be from actual data sources)
        fleet_data = self._get_current_fleet_data()
        
        for engine_id, engine_data in fleet_data.items():
            engine_alerts = self._assess_engine_alerts(engine_id, engine_data)
            current_alerts.extend(engine_alerts)
        
        # Fleet-level alerts
        fleet_alerts = self._assess_fleet_level_alerts(fleet_data)
        current_alerts.extend(fleet_alerts)
        
        return current_alerts
    
    def _get_current_fleet_data(self) -> Dict:
        """Get current fleet data for alert processing"""
        # This would interface with actual data sources
        fleet_data = {}
        for engine_id in range(1, 151):
            fleet_data[f"engine_{engine_id}"] = {
                'rul_prediction': {
                    'predicted_rul': np.random.uniform(10, 100),
                    'confidence': np.random.uniform(0.7, 0.98)
                },
                'sensor_data': {
                    'temperature': np.random.normal(750, 50),
                    'pressure': np.random.normal(45, 5),
                    'vibration': np.random.normal(2.5, 0.5)
                },
                'performance_metrics': {
                    'efficiency': np.random.uniform(0.85, 0.98),
                    'fuel_consumption': np.random.uniform(1100, 1300)
                },
                'health_status': np.random.choice(['NORMAL', 'WARNING', 'CRITICAL'], p=[0.8, 0.15, 0.05])
            }
        return fleet_data
    
    def _assess_engine_alerts(self, engine_id: str, engine_data: Dict) -> List[Alert]:
        """Assess alerts for a specific engine"""
        alerts = []
        
        # RUL-based alerts
        rul_alerts = self._assess_rul_based_alerts(engine_id, engine_data)
        alerts.extend(rul_alerts)
        
        # Trend-based alerts
        trend_alerts = self._assess_trend_based_alerts(engine_id, engine_data)
        alerts.extend(trend_alerts)
        
        # Anomaly alerts
        anomaly_alerts = self._assess_anomaly_alerts(engine_id, engine_data)
        alerts.extend(anomaly_alerts)
        
        # Sensor health alerts
        sensor_alerts = self._assess_sensor_health_alerts(engine_id, engine_data)
        alerts.extend(sensor_alerts)
        
        # Performance alerts
        performance_alerts = self._assess_performance_alerts(engine_id, engine_data)
        alerts.extend(performance_alerts)
        
        return alerts
    
    def _assess_rul_based_alerts(self, engine_id: str, engine_data: Dict) -> List[Alert]:
        """Assess RUL-based alerts"""
        alerts = []
        rul_prediction = engine_data.get('rul_prediction', {})
        predicted_rul = rul_prediction.get('predicted_rul', 100)
        confidence = rul_prediction.get('confidence', 0.8)
        
        thresholds = self.alert_rules['rul_thresholds']
        
        if predicted_rul <= thresholds['critical']:
            alert = Alert(
                id=f"rul_critical_{engine_id}_{int(time.time())}",
                engine_id=engine_id,
                alert_type=AlertType.RUL_BASED,
                level=AlertLevel.CRITICAL,
                message=f"Engine {engine_id} has critically low RUL: {predicted_rul:.1f} cycles",
                timestamp=datetime.now(),
                priority=self._calculate_dynamic_priority('critical', confidence),
                recommended_actions=[
                    "Schedule immediate maintenance inspection",
                    "Consider flight restrictions",
                    "Prepare replacement engine"
                ],
                escalation_path=["maintenance_manager", "operations_manager", "fleet_director"],
                requires_follow_up=True,
                follow_up_interval=30,
                context_data={'rul': predicted_rul, 'confidence': confidence}
            )
            alerts.append(alert)
            
        elif predicted_rul <= thresholds['warning']:
            alert = Alert(
                id=f"rul_warning_{engine_id}_{int(time.time())}",
                engine_id=engine_id,
                alert_type=AlertType.RUL_BASED,
                level=AlertLevel.WARNING,
                message=f"Engine {engine_id} approaching maintenance threshold: {predicted_rul:.1f} cycles",
                timestamp=datetime.now(),
                priority=self._calculate_dynamic_priority('warning', confidence),
                recommended_actions=[
                    "Schedule maintenance within 2 weeks",
                    "Monitor closely for changes",
                    "Verify spare parts availability"
                ],
                escalation_path=["maintenance_technician", "maintenance_manager"],
                requires_follow_up=True,
                follow_up_interval=60,
                context_data={'rul': predicted_rul, 'confidence': confidence}
            )
            alerts.append(alert)
        
        return alerts
    
    def _assess_trend_based_alerts(self, engine_id: str, engine_data: Dict) -> List[Alert]:
        """Assess trend-based alerts"""
        alerts = []
        # Implementation would analyze degradation trends
        # Placeholder for trend analysis logic
        return alerts
    
    def _assess_anomaly_alerts(self, engine_id: str, engine_data: Dict) -> List[Alert]:
        """Assess anomaly alerts"""
        alerts = []
        sensor_data = engine_data.get('sensor_data', {})
        
        # Temperature anomaly
        temperature = sensor_data.get('temperature', 750)
        if abs(temperature - 750) > self.alert_rules['anomaly_thresholds']['temperature_deviation']:
            alert = Alert(
                id=f"temp_anomaly_{engine_id}_{int(time.time())}",
                engine_id=engine_id,
                alert_type=AlertType.ANOMALY_BASED,
                level=AlertLevel.WARNING,
                message=f"Engine {engine_id} temperature anomaly detected: {temperature:.1f}°C",
                timestamp=datetime.now(),
                priority=0.7,
                recommended_actions=[
                    "Check temperature sensors",
                    "Inspect cooling system",
                    "Monitor for trend continuation"
                ],
                escalation_path=["maintenance_technician"],
                context_data={'temperature': temperature, 'normal_range': '700-800°C'}
            )
            alerts.append(alert)
        
        # Vibration anomaly
        vibration = sensor_data.get('vibration', 2.5)
        if vibration > self.alert_rules['anomaly_thresholds']['vibration_threshold']:
            alert = Alert(
                id=f"vib_anomaly_{engine_id}_{int(time.time())}",
                engine_id=engine_id,
                alert_type=AlertType.ANOMALY_BASED,
                level=AlertLevel.CRITICAL,
                message=f"Engine {engine_id} excessive vibration: {vibration:.2f}",
                timestamp=datetime.now(),
                priority=0.9,
                recommended_actions=[
                    "Ground aircraft immediately",
                    "Inspect for loose components",
                    "Check balance and alignment"
                ],
                escalation_path=["maintenance_manager", "safety_officer"],
                requires_follow_up=True,
                follow_up_interval=15,
                context_data={'vibration': vibration, 'threshold': 4.0}
            )
            alerts.append(alert)
        
        return alerts
    
    def _assess_sensor_health_alerts(self, engine_id: str, engine_data: Dict) -> List[Alert]:
        """Assess sensor health alerts"""
        alerts = []
        # Implementation would check sensor reliability and data quality
        return alerts
    
    def _assess_performance_alerts(self, engine_id: str, engine_data: Dict) -> List[Alert]:
        """Assess performance-based alerts"""
        alerts = []
        performance = engine_data.get('performance_metrics', {})
        efficiency = performance.get('efficiency', 0.9)
        
        if efficiency < (0.9 - self.alert_rules['performance_thresholds']['efficiency_drop']):
            alert = Alert(
                id=f"perf_efficiency_{engine_id}_{int(time.time())}",
                engine_id=engine_id,
                alert_type=AlertType.PERFORMANCE_BASED,
                level=AlertLevel.WARNING,
                message=f"Engine {engine_id} efficiency below threshold: {efficiency:.1%}",
                timestamp=datetime.now(),
                priority=0.6,
                recommended_actions=[
                    "Analyze performance data",
                    "Check fuel system",
                    "Consider engine tuning"
                ],
                escalation_path=["performance_engineer"],
                context_data={'efficiency': efficiency, 'threshold': 0.8}
            )
            alerts.append(alert)
        
        return alerts
    
    def _assess_fleet_level_alerts(self, fleet_data: Dict) -> List[Alert]:
        """Assess fleet-level alerts"""
        alerts = []
        
        # Calculate fleet availability
        total_engines = len(fleet_data)
        critical_engines = sum(1 for data in fleet_data.values() 
                              if data.get('health_status') == 'CRITICAL')
        
        fleet_availability = (total_engines - critical_engines) / total_engines
        
        if fleet_availability < self.alert_rules['fleet_thresholds']['fleet_availability']:
            alert = Alert(
                id=f"fleet_availability_{int(time.time())}",
                engine_id="FLEET",
                alert_type=AlertType.FLEET_LEVEL,
                level=AlertLevel.CRITICAL,
                message=f"Fleet availability below threshold: {fleet_availability:.1%}",
                timestamp=datetime.now(),
                priority=0.95,
                recommended_actions=[
                    "Expedite maintenance on critical engines",
                    "Consider operational restrictions",
                    "Review maintenance scheduling"
                ],
                escalation_path=["fleet_director", "operations_director"],
                requires_follow_up=True,
                follow_up_interval=30,
                context_data={'availability': fleet_availability, 'critical_engines': critical_engines}
            )
            alerts.append(alert)
        
        return alerts
    
    def _is_duplicate_alert(self, alert: Alert) -> bool:
        """Check if alert is duplicate of recent alerts"""
        recent_alerts = [a for a in self.alert_history 
                        if (datetime.now() - a.timestamp).seconds < 300]  # 5 minutes
        
        for recent_alert in recent_alerts:
            if (alert.engine_id == recent_alert.engine_id and 
                alert.alert_type == recent_alert.alert_type and
                alert.level == recent_alert.level):
                return True
        
        return False
    
    def _process_new_alert(self, alert: Alert):
        """Process a new alert"""
        alert.priority = self._calculate_dynamic_priority(alert.level.value, 
                                                         alert.context_data.get('confidence', 0.8))
        alert.recommended_actions = self._generate_recommended_actions(alert)
        alert.escalation_path = self._determine_escalation_path(alert)
        
        self.active_alerts[alert.id] = alert
        self.alert_history.append(alert)
        
        # Route alert for delivery
        self._route_alert_for_delivery(alert)
        
        self.logger.info(f"New alert processed: {alert.id} - {alert.message}")
    
    def _calculate_dynamic_priority(self, level: str, confidence: float) -> float:
        """Calculate dynamic priority based on level and confidence"""
        base_priorities = {
            'info': 0.2,
            'warning': 0.5,
            'critical': 0.8,
            'emergency': 1.0
        }
        
        base_priority = base_priorities.get(level, 0.5)
        confidence_factor = 0.8 + (confidence * 0.2)  # Scale confidence 0.8-1.0
        
        return min(1.0, base_priority * confidence_factor)
    
    def _generate_recommended_actions(self, alert: Alert) -> List[str]:
        """Generate recommended actions for alert"""
        # Actions would be generated based on alert type and context
        return alert.recommended_actions  # Using pre-defined actions for now
    
    def _determine_escalation_path(self, alert: Alert) -> List[str]:
        """Determine escalation path for alert"""
        return alert.escalation_path  # Using pre-defined paths for now
    
    def _route_alert_for_delivery(self, alert: Alert):
        """Route alert for delivery to appropriate recipients"""
        recipients = self._get_alert_recipients(alert)
        delivery_method = self._choose_delivery_method(alert.priority, recipients)
        
        for recipient in recipients:
            self.notification_queues[delivery_method].append({
                'alert': alert,
                'recipient': recipient,
                'timestamp': datetime.now()
            })
    
    def _get_alert_recipients(self, alert: Alert) -> List[str]:
        """Get recipients for alert based on escalation path"""
        recipients = []
        
        # Map roles to actual recipients
        role_mapping = {
            'maintenance_technician': ['tech_team@company.com'],
            'maintenance_manager': ['maint_mgr@company.com'],
            'operations_manager': ['ops_mgr@company.com'],
            'fleet_director': ['fleet_dir@company.com'],
            'safety_officer': ['safety@company.com'],
            'performance_engineer': ['perf_eng@company.com']
        }
        
        for role in alert.escalation_path:
            recipients.extend(role_mapping.get(role, []))
        
        return list(set(recipients))  # Remove duplicates
    
    def _choose_delivery_method(self, priority: float, recipients: List[str]) -> DeliveryMethod:
        """Choose delivery method based on priority and recipient preferences"""
        if priority >= 0.9:
            return DeliveryMethod.SMS  # Urgent alerts via SMS
        elif priority >= 0.7:
            return DeliveryMethod.SLACK  # High priority via Slack
        else:
            return DeliveryMethod.EMAIL  # Standard alerts via email
    
    def _process_notification_queues(self):
        """Process notification queues for different delivery methods"""
        for method, notifications in self.notification_queues.items():
            if notifications:
                self._send_notifications(method, notifications)
                self.notification_queues[method] = []  # Clear processed notifications
    
    def _send_notifications(self, method: DeliveryMethod, notifications: List[Dict]):
        """Send notifications via specified method"""
        for notification in notifications:
            alert = notification['alert']
            recipient = notification['recipient']
            
            try:
                if method == DeliveryMethod.EMAIL:
                    self._send_email_notification(alert, recipient)
                elif method == DeliveryMethod.SMS:
                    self._send_sms_notification(alert, recipient)
                elif method == DeliveryMethod.SLACK:
                    self._send_slack_notification(alert, recipient)
                elif method == DeliveryMethod.DASHBOARD:
                    self._send_dashboard_notification(alert, recipient)
                
                self.logger.info(f"Notification sent via {method.value} to {recipient}")
                
            except Exception as e:
                self.logger.error(f"Failed to send notification: {str(e)}")
    
    def _send_email_notification(self, alert: Alert, recipient: str):
        """Send email notification (placeholder)"""
        # Implementation would use actual email service
        pass
    
    def _send_sms_notification(self, alert: Alert, recipient: str):
        """Send SMS notification (placeholder)"""
        # Implementation would use actual SMS service
        pass
    
    def _send_slack_notification(self, alert: Alert, recipient: str):
        """Send Slack notification (placeholder)"""
        # Implementation would use Slack API
        pass
    
    def _send_dashboard_notification(self, alert: Alert, recipient: str):
        """Send dashboard notification"""
        # Push notification to dashboard
        pass
    
    def _update_alert_effectiveness(self):
        """Update alert effectiveness metrics and learning"""
        # Analyze alert response times and effectiveness
        # Update alert rules based on feedback
        pass
    
    def acknowledge_alert(self, alert_id: str, user_id: str) -> bool:
        """Acknowledge an alert"""
        if alert_id in self.active_alerts:
            self.active_alerts[alert_id].acknowledged = True
            self.logger.info(f"Alert {alert_id} acknowledged by {user_id}")
            return True
        return False
    
    def resolve_alert(self, alert_id: str, user_id: str, resolution_notes: str = "") -> bool:
        """Resolve an alert"""
        if alert_id in self.active_alerts:
            self.active_alerts[alert_id].resolved = True
            self.active_alerts[alert_id].resolution_notes = resolution_notes
            self.logger.info(f"Alert {alert_id} resolved by {user_id}")
            return True
        return False
    
    def get_active_alerts(self) -> List[Alert]:
        """Get all active alerts"""
        return [alert for alert in self.active_alerts.values() if not alert.resolved]
    
    def get_alert_statistics(self) -> Dict:
        """Get alert system statistics"""
        active_alerts = self.get_active_alerts()
        
        return {
            'total_active': len(active_alerts),
            'by_level': self._count_by_attribute(active_alerts, 'level'),
            'by_type': self._count_by_attribute(active_alerts, 'alert_type'),
            'by_engine': self._count_by_attribute(active_alerts, 'engine_id'),
            'unacknowledged': len([a for a in active_alerts if not a.acknowledged]),
            'average_priority': np.mean([a.priority for a in active_alerts]) if active_alerts else 0,
            'alert_rate_last_hour': len([a for a in self.alert_history 
                                       if (datetime.now() - a.timestamp).seconds < 3600])
        }
    
    def _count_by_attribute(self, alerts: List[Alert], attribute: str) -> Dict:
        """Count alerts by specified attribute"""
        counts = defaultdict(int)
        for alert in alerts:
            value = getattr(alert, attribute)
            if hasattr(value, 'value'):  # For Enum types
                value = value.value
            counts[str(value)] += 1
        return dict(counts)
    
    # Helper methods for dashboard integration
    def _get_maintenance_priority_queue(self) -> List[Dict]:
        """Get maintenance priority queue"""
        return [
            {'engine_id': 'engine_42', 'priority': 'high', 'rul': 25, 'type': 'predictive'},
            {'engine_id': 'engine_18', 'priority': 'medium', 'rul': 35, 'type': 'preventive'},
            {'engine_id': 'engine_91', 'priority': 'low', 'rul': 65, 'type': 'routine'}
        ]
    
    def _get_upcoming_maintenance(self) -> List[Dict]:
        """Get upcoming maintenance activities"""
        return [
            {'engine_id': 'engine_15', 'scheduled': '2024-01-15', 'type': 'inspection'},
            {'engine_id': 'engine_33', 'scheduled': '2024-01-16', 'type': 'component_replacement'},
            {'engine_id': 'engine_27', 'scheduled': '2024-01-17', 'type': 'overhaul'}
        ]
    
    def _get_fleet_geographic_data(self) -> Dict:
        """Get fleet geographic distribution"""
        return {
            'regions': {
                'north_america': {'engines': 65, 'avg_health': 0.92},
                'europe': {'engines': 45, 'avg_health': 0.89},
                'asia_pacific': {'engines': 25, 'avg_health': 0.95},
                'middle_east': {'engines': 15, 'avg_health': 0.87}
            },
            'airports': {
                'JFK': {'engines': 12, 'status': 'operational'},
                'LAX': {'engines': 8, 'status': 'operational'},
                'LHR': {'engines': 15, 'status': 'operational'},
                'NRT': {'engines': 6, 'status': 'maintenance'}
            }
        }
    
    def _calculate_regional_health_metrics(self) -> Dict:
        """Calculate health metrics by region"""
        return {
            'north_america': {'availability': 0.94, 'utilization': 0.87},
            'europe': {'availability': 0.91, 'utilization': 0.83},
            'asia_pacific': {'availability': 0.96, 'utilization': 0.89},
            'middle_east': {'availability': 0.88, 'utilization': 0.79}
        }
    
    def _assess_weather_impact(self) -> Dict:
        """Assess weather impact on operations"""
        return {
            'affected_regions': ['north_america'],
            'impact_level': 'moderate',
            'affected_engines': 12,
            'operational_restrictions': ['reduced_altitude', 'extended_taxi']
        }
    
    def _get_route_optimization_data(self) -> Dict:
        """Get route optimization data"""
        return {
            'optimized_routes': 23,
            'fuel_savings': 2.3,  # percentage
            'time_savings': 45,   # minutes per day
            'cost_reduction': 1250  # dollars per day
        }
    
    def _get_current_alerts(self) -> List[Alert]:
        """Get current alerts (helper method)"""
        return self.get_active_alerts()


# Integrated Dashboard and Alert Manager
class DashboardAlertManager:
    def __init__(self):
        self.dashboard = RealTimeDashboard()
        self.alert_system = IntelligentAlertSystem()
        self.logger = logging.getLogger(__name__)
    
    def start_systems(self):
        """Start both dashboard and alert systems"""
        self.dashboard.start_dashboard()
        self.alert_system.start_alert_system()
        self.logger.info("Dashboard and Alert systems started")
    
    def stop_systems(self):
        """Stop both systems"""
        self.dashboard.stop_dashboard()
        self.alert_system.stop_alert_system()
        self.logger.info("Dashboard and Alert systems stopped")
    
    def get_system_status(self) -> Dict:
        """Get combined system status"""
        return {
            'dashboard': {
                'active': self.dashboard.dashboard_active,
                'connected_clients': len(self.dashboard.connected_clients),
                'refresh_interval': self.dashboard.dashboard_refresh_interval
            },
            'alerts': {
                'active': self.alert_system.alert_system_active,
                'active_alerts_count': len(self.alert_system.get_active_alerts()),
                'alert_statistics': self.alert_system.get_alert_statistics()
            }
        }