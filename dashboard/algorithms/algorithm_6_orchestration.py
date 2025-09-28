"""
Algorithm 6: Holistic System Orchestration and Integration
Implementation of comprehensive system coordination and management
"""

import asyncio
import threading
import time
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, asdict
from enum import Enum
import queue
import signal
import sys

class SystemStatus(Enum):
    INITIALIZING = "initializing"
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    CRITICAL = "critical"
    FAILED = "failed"
    SHUTTING_DOWN = "shutting_down"

class ComponentType(Enum):
    PREDICTION_ENGINE = "prediction_engine"
    FLEET_MONITOR = "fleet_monitor"
    MAINTENANCE_SCHEDULER = "maintenance_scheduler"
    ALERT_SYSTEM = "alert_system"
    DASHBOARD_SERVER = "dashboard_server"
    FLIGHT_OPTIMIZER = "flight_optimizer"

@dataclass
class SystemSnapshot:
    timestamp: datetime
    fleet_data: Dict
    operational_context: Dict
    external_factors: Dict
    system_metrics: Dict

@dataclass
class ComponentStatus:
    component_type: ComponentType
    status: SystemStatus
    last_heartbeat: datetime
    performance_metrics: Dict
    error_count: int
    uptime_seconds: float

@dataclass
class SystemEvent:
    event_id: str
    event_type: str
    component: ComponentType
    timestamp: datetime
    severity: str
    message: str
    data: Dict = None

class SystemOrchestrator:
    def __init__(self, coordination_interval: int = 30):
        self.logger = logging.getLogger(__name__)
        self.system_active = False
        self.coordination_interval = coordination_interval
        self.components = {}
        self.component_status = {}
        self.system_events = queue.Queue()
        self.event_handlers = {}
        self.coordination_thread = None
        self.monitoring_thread = None
        self.recovery_procedures = {}
        
        # System state
        self.current_system_snapshot = None
        self.system_health_history = []
        self.performance_metrics = {}
        
        # Initialize components
        self._initialize_components()
        self._setup_event_handlers()
        self._setup_recovery_procedures()
        
        # Setup graceful shutdown
        signal.signal(signal.SIGINT, self._handle_shutdown_signal)
        signal.signal(signal.SIGTERM, self._handle_shutdown_signal)
    
    def _initialize_components(self):
        """Initialize all system components"""
        try:
            # Import component managers (would be actual implementations)
            from .algorithm_1_rul_prediction import MultiModelRULPredictor
            from .algorithm_2_fleet_health import assess_fleet_health, generate_fleet_analytics, FleetHealthMonitor, FleetAnalytics
            from .algorithm_3_maintenance import MaintenanceScheduler
            from .algorithm_4_monitoring import DashboardAlertManager
            from .algorithm_5_flight_ops import FlightOptimizationManager
            
            # Initialize components
            self.components = {
                ComponentType.PREDICTION_ENGINE: MultiModelRULPredictor(),
                ComponentType.FLEET_MONITOR: (assess_fleet_health(),generate_fleet_analytics(),FleetHealthMonitor,FleetAnalytics),
                ComponentType.MAINTENANCE_SCHEDULER: MaintenanceScheduler(),
                ComponentType.ALERT_SYSTEM: DashboardAlertManager(),
                ComponentType.FLIGHT_OPTIMIZER: FlightOptimizationManager()
            }
            
            # Initialize component status tracking
            for component_type in self.components:
                self.component_status[component_type] = ComponentStatus(
                    component_type=component_type,
                    status=SystemStatus.INITIALIZING,
                    last_heartbeat=datetime.now(),
                    performance_metrics={},
                    error_count=0,
                    uptime_seconds=0.0
                )
            
            self.logger.info("System components initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize components: {str(e)}")
            raise
    
    def _setup_event_handlers(self):
        """Setup event handlers for system events"""
        self.event_handlers = {
            'component_failure': self._handle_component_failure,
            'performance_degradation': self._handle_performance_degradation,
            'resource_exhaustion': self._handle_resource_exhaustion,
            'data_quality_issue': self._handle_data_quality_issue,
            'external_system_failure': self._handle_external_system_failure
        }
    
    def _setup_recovery_procedures(self):
        """Setup automated recovery procedures"""
        self.recovery_procedures = {
            ComponentType.PREDICTION_ENGINE: self._recover_prediction_engine,
            ComponentType.FLEET_MONITOR: self._recover_fleet_monitor,
            ComponentType.MAINTENANCE_SCHEDULER: self._recover_maintenance_scheduler,
            ComponentType.ALERT_SYSTEM: self._recover_alert_system,
            ComponentType.FLIGHT_OPTIMIZER: self._recover_flight_optimizer
        }
    
    def start_system(self):
        """
        Algorithm 6.1: Holistic System Orchestration
        Start the complete fleet management system
        """
        try:
            self.logger.info("Starting Fleet Management System...")
            self.system_active = True
            
            # Start individual components
            self._start_components()
            
            # Start coordination and monitoring threads
            self._start_coordination_loop()
            self._start_monitoring_loop()
            
            # Wait for components to initialize
            self._wait_for_system_ready()
            
            self.logger.info("Fleet Management System started successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to start system: {str(e)}")
            self._emergency_shutdown()
            return False
    
    def _start_components(self):
        """Start all system components"""
        for component_type, component in self.components.items():
            try:
                self.logger.info(f"Starting {component_type.value}...")
                
                # Start component (each component should have a start method)
                if hasattr(component, 'start'):
                    component.start()
                elif hasattr(component, 'start_system'):
                    component.start_system()
                elif hasattr(component, 'start_systems'):
                    component.start_systems()
                
                # Update component status
                self.component_status[component_type].status = SystemStatus.HEALTHY
                self.component_status[component_type].last_heartbeat = datetime.now()
                
                self.logger.info(f"{component_type.value} started successfully")
                
            except Exception as e:
                self.logger.error(f"Failed to start {component_type.value}: {str(e)}")
                self.component_status[component_type].status = SystemStatus.FAILED
                self._publish_system_event(
                    event_type='component_failure',
                    component=component_type,
                    severity='critical',
                    message=f"Component failed to start: {str(e)}"
                )
    
    def _start_coordination_loop(self):
        """Start the main coordination loop"""
        self.coordination_thread = threading.Thread(
            target=self._orchestrate_fleet_management_system
        )
        self.coordination_thread.daemon = True
        self.coordination_thread.start()
    
    def _start_monitoring_loop(self):
        """Start the system monitoring loop"""
        self.monitoring_thread = threading.Thread(
            target=self._monitor_system_health
        )
        self.monitoring_thread.daemon = True
        self.monitoring_thread.start()
    
    def _wait_for_system_ready(self, timeout: int = 60):
        """Wait for all components to be ready"""
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            if self._all_components_healthy():
                return True
            time.sleep(1)
        
        raise TimeoutError("System failed to become ready within timeout")
    
    def _all_components_healthy(self) -> bool:
        """Check if all components are healthy"""
        for status in self.component_status.values():
            if status.status not in [SystemStatus.HEALTHY, SystemStatus.DEGRADED]:
                return False
        return True
    
    def _orchestrate_fleet_management_system(self):
        """
        Main coordination loop - implements Algorithm 6.1
        """
        self.logger.info("System orchestration started")
        
        while self.system_active:
            try:
                coordination_start_time = time.time()
                
                # Coordinated data collection
                system_snapshot = self._collect_coordinated_data()
                
                # Execute core algorithms in coordinated sequence
                algorithm_results = self._execute_coordinated_algorithms(system_snapshot)
                
                # Cross-component synchronization
                self._synchronize_components(algorithm_results)
                
                # Update system metrics
                self._update_system_metrics(coordination_start_time)
                
                # Store system snapshot
                self.current_system_snapshot = system_snapshot
                
            except Exception as e:
                self.logger.error(f"Coordination cycle error: {str(e)}")
                self._publish_system_event(
                    event_type='coordination_error',
                    component=ComponentType.PREDICTION_ENGINE,  # Default
                    severity='error',
                    message=f"Coordination cycle failed: {str(e)}"
                )
            
            time.sleep(self.coordination_interval)
        
        self.logger.info("System orchestration stopped")
    
    def _collect_coordinated_data(self) -> SystemSnapshot:
        """Collect comprehensive system data in coordinated manner"""
        snapshot = SystemSnapshot(
            timestamp=datetime.now(),
            fleet_data=self._collect_comprehensive_fleet_data(),
            operational_context=self._get_operational_context(),
            external_factors=self._get_external_factors(),
            system_metrics=self._collect_system_metrics()
        )
        
        return snapshot
    
    def _collect_comprehensive_fleet_data(self) -> Dict:
        """Collect fleet data from all relevant sources"""
        fleet_data = {
            'engine_count': 150,
            'active_engines': 142,
            'maintenance_engines': 8,
            'sensor_data': {},
            'health_status': {},
            'rul_predictions': {}
        }
        
        # Collect from fleet monitor if available
        fleet_monitor = self.components.get(ComponentType.FLEET_MONITOR)
        if fleet_monitor and hasattr(fleet_monitor, 'get_fleet_status'):
            try:
                fleet_status = fleet_monitor.get_fleet_status()
                fleet_data.update(fleet_status)
            except Exception as e:
                self.logger.warning(f"Failed to collect fleet data: {str(e)}")
        
        return fleet_data
    
    def _get_operational_context(self) -> Dict:
        """Get current operational context"""
        return {
            'current_flights': 45,
            'scheduled_maintenance': 3,
            'weather_conditions': 'mixed',
            'air_traffic_load': 'moderate',
            'fuel_prices': {'current': 2.85, 'trend': 'stable'},
            'regulatory_status': 'normal'
        }
    
    def _get_external_factors(self) -> Dict:
        """Get external factors affecting operations"""
        return {
            'weather_alerts': ['thunderstorms_northeast', 'fog_pacific'],
            'air_traffic_delays': {'average_delay': 12, 'affected_routes': 3},
            'fuel_availability': 'normal',
            'parts_supply_chain': 'normal',
            'regulatory_changes': []
        }
    
    def _collect_system_metrics(self) -> Dict:
        """Collect system performance metrics"""
        return {
            'cpu_usage': 45.2,
            'memory_usage': 68.7,
            'disk_usage': 23.1,
            'network_latency': 12.3,
            'database_connections': 23,
            'api_response_time': 150,  # ms
            'throughput': 1245  # operations per minute
        }
    
    def _execute_coordinated_algorithms(self, system_snapshot: SystemSnapshot) -> Dict:
        """Execute core algorithms in coordinated sequence"""
        results = {}
        
        try:
            # 1. RUL Predictions
            if ComponentType.PREDICTION_ENGINE in self.components:
                rul_predictions = self._execute_rul_predictions(system_snapshot.fleet_data)
                results['rul_predictions'] = rul_predictions
            
            # 2. Fleet Health Assessment
            if ComponentType.FLEET_MONITOR in self.components:
                fleet_health = self._execute_fleet_health_assessment(
                    system_snapshot.fleet_data, results.get('rul_predictions', {})
                )
                results['fleet_health'] = fleet_health
            
            # 3. Maintenance Scheduling
            if ComponentType.MAINTENANCE_SCHEDULER in self.components:
                maintenance_schedule = self._execute_maintenance_scheduling(
                    results.get('fleet_health', {})
                )
                results['maintenance_schedule'] = maintenance_schedule
            
            # 4. Flight Operations Optimization
            if ComponentType.FLIGHT_OPTIMIZER in self.components:
                flight_assignments = self._execute_flight_optimization(
                    results.get('fleet_health', {}),
                    results.get('maintenance_schedule', {})
                )
                results['flight_assignments'] = flight_assignments
            
        except Exception as e:
            self.logger.error(f"Algorithm execution error: {str(e)}")
            results['execution_error'] = str(e)
        
        return results
    
    def _execute_rul_predictions(self, fleet_data: Dict) -> Dict:
        """Execute RUL prediction algorithms"""
        try:
            prediction_engine = self.components[ComponentType.PREDICTION_ENGINE]
            if hasattr(prediction_engine, 'predict_fleet_rul'):
                return prediction_engine.predict_fleet_rul(fleet_data)
            else:
                # Fallback implementation
                return self._fallback_rul_predictions(fleet_data)
        except Exception as e:
            self.logger.error(f"RUL prediction execution failed: {str(e)}")
            return {}
    
    def _execute_fleet_health_assessment(self, fleet_data: Dict, rul_predictions: Dict) -> Dict:
        """Execute fleet health assessment"""
        try:
            fleet_monitor = self.components[ComponentType.FLEET_MONITOR]
            if hasattr(fleet_monitor, 'assess_fleet_health'):
                return fleet_monitor.assess_fleet_health(fleet_data, rul_predictions)
            else:
                return self._fallback_fleet_health(fleet_data, rul_predictions)
        except Exception as e:
            self.logger.error(f"Fleet health assessment failed: {str(e)}")
            return {}
    
    def _execute_maintenance_scheduling(self, fleet_health: Dict) -> Dict:
        """Execute maintenance scheduling optimization"""
        try:
            scheduler = self.components[ComponentType.MAINTENANCE_SCHEDULER]
            if hasattr(scheduler, 'optimize_maintenance_schedule'):
                scheduled_maintenance, conflicts = scheduler.optimize_maintenance_schedule(fleet_health)
                return {
                    'scheduled_maintenance': scheduled_maintenance,
                    'resource_conflicts': conflicts
                }
            else:
                return self._fallback_maintenance_scheduling(fleet_health)
        except Exception as e:
            self.logger.error(f"Maintenance scheduling failed: {str(e)}")
            return {}
    
    def _execute_flight_optimization(self, fleet_health: Dict, maintenance_schedule: Dict) -> Dict:
        """Execute flight operations optimization"""
        try:
            optimizer = self.components[ComponentType.FLIGHT_OPTIMIZER]
            if hasattr(optimizer, 'run_optimization_cycle'):
                return optimizer.run_optimization_cycle()
            else:
                return self._fallback_flight_optimization(fleet_health, maintenance_schedule)
        except Exception as e:
            self.logger.error(f"Flight optimization failed: {str(e)}")
            return {}
    
    def _synchronize_components(self, algorithm_results: Dict):
        """Cross-component synchronization"""
        synchronization_data = {
            'rul_predictions': algorithm_results.get('rul_predictions', {}),
            'fleet_health': algorithm_results.get('fleet_health', {}),
            'maintenance_schedule': algorithm_results.get('maintenance_schedule', {}),
            'flight_assignments': algorithm_results.get('flight_assignments', {}),
            'sync_timestamp': datetime.now()
        }
        
        # Synchronize each component
        for component_type, component in self.components.items():
            try:
                if hasattr(component, 'synchronize_data'):
                    component.synchronize_data(synchronization_data)
                elif hasattr(component, 'update_data'):
                    component.update_data(synchronization_data)
                
                # Update heartbeat
                self.component_status[component_type].last_heartbeat = datetime.now()
                
            except Exception as e:
                self.logger.warning(f"Failed to synchronize {component_type.value}: {str(e)}")
                self.component_status[component_type].error_count += 1
    
    def _update_system_metrics(self, coordination_start_time: float):
        """Update system performance metrics"""
        coordination_time = time.time() - coordination_start_time
        
        self.performance_metrics.update({
            'last_coordination_time': coordination_time,
            'coordination_frequency': 1.0 / self.coordination_interval,
            'system_throughput': len(self.components),
            'error_rate': self._calculate_system_error_rate(),
            'availability': self._calculate_system_availability()
        })
    
    def _monitor_system_health(self):
        """Continuous system health monitoring"""
        self.logger.info("System health monitoring started")
        
        while self.system_active:
            try:
                # Monitor component health
                system_health = self._assess_system_health()
                
                # Store health history
                self.system_health_history.append({
                    'timestamp': datetime.now(),
                    'health_status': system_health
                })
                
                # Keep only recent history (last 24 hours)
                cutoff_time = datetime.now() - timedelta(hours=24)
                self.system_health_history = [
                    h for h in self.system_health_history 
                    if h['timestamp'] > cutoff_time
                ]
                
                # Check for health issues
                if system_health['overall_status'] != SystemStatus.HEALTHY:
                    self._handle_system_health_issue(system_health)
                
                # Process system events
                self._process_system_events()
                
            except Exception as e:
                self.logger.error(f"Health monitoring error: {str(e)}")
            
            time.sleep(10)  # Monitor every 10 seconds
        
        self.logger.info("System health monitoring stopped")
    
    def _assess_system_health(self) -> Dict:
        """Assess overall system health"""
        component_health = {}
        failed_components = []
        degraded_components = []
        
        for component_type, status in self.component_status.items():
            # Check heartbeat freshness
            heartbeat_age = (datetime.now() - status.last_heartbeat).total_seconds()
            
            if heartbeat_age > 300:  # 5 minutes without heartbeat
                status.status = SystemStatus.FAILED
                failed_components.append(component_type)
            elif status.error_count > 10:
                status.status = SystemStatus.DEGRADED
                degraded_components.append(component_type)
            
            component_health[component_type.value] = {
                'status': status.status.value,
                'last_heartbeat': status.last_heartbeat,
                'error_count': status.error_count,
                'uptime': time.time() - (status.last_heartbeat.timestamp() - status.uptime_seconds)
            }
        
        # Determine overall system health
        if failed_components:
            overall_status = SystemStatus.CRITICAL if len(failed_components) > 1 else SystemStatus.DEGRADED
        elif degraded_components:
            overall_status = SystemStatus.DEGRADED
        else:
            overall_status = SystemStatus.HEALTHY
        
        return {
            'overall_status': overall_status,
            'component_health': component_health,
            'failed_components': failed_components,
            'degraded_components': degraded_components,
            'system_metrics': self.performance_metrics
        }
    
    def _handle_system_health_issue(self, health_status: Dict):
        """Handle system health issues"""
        overall_status = health_status['overall_status']
        
        if overall_status == SystemStatus.CRITICAL:
            self.logger.critical("System in critical state - executing recovery procedures")
            self._execute_system_recovery_procedures(health_status)
        elif overall_status == SystemStatus.DEGRADED:
            self.logger.warning("System performance degraded - monitoring closely")
            self._execute_degradation_mitigation(health_status)
    
    def _execute_system_recovery_procedures(self, health_status: Dict):
        """Execute system recovery procedures"""
        failed_components = health_status.get('failed_components', [])
        
        for component_type in failed_components:
            if component_type in self.recovery_procedures:
                try:
                    self.logger.info(f"Attempting recovery of {component_type.value}")
                    recovery_procedure = self.recovery_procedures[component_type]
                    recovery_procedure()
                except Exception as e:
                    self.logger.error(f"Recovery failed for {component_type.value}: {str(e)}")
    
    def _process_system_events(self):
        """Process queued system events"""
        while not self.system_events.empty():
            try:
                event = self.system_events.get_nowait()
                self._handle_system_event(event)
            except queue.Empty:
                break
            except Exception as e:
                self.logger.error(f"Event processing error: {str(e)}")
    
    def _handle_system_event(self, event: SystemEvent):
        """Handle individual system event"""
        handler = self.event_handlers.get(event.event_type)
        if handler:
            try:
                handler(event)
            except Exception as e:
                self.logger.error(f"Event handler failed for {event.event_type}: {str(e)}")
        else:
            self.logger.warning(f"No handler for event type: {event.event_type}")
    
    def _publish_system_event(self, event_type: str, component: ComponentType, 
                            severity: str, message: str, data: Dict = None):
        """Publish system event"""
        event = SystemEvent(
            event_id=f"{event_type}_{int(time.time())}",
            event_type=event_type,
            component=component,
            timestamp=datetime.now(),
            severity=severity,
            message=message,
            data=data or {}
        )
        
        self.system_events.put(event)
        self.logger.log(
            getattr(logging, severity.upper(), logging.INFO),
            f"System event: {event_type} - {message}"
        )
    
    def stop_system(self):
        """Gracefully stop the system"""
        self.logger.info("Initiating system shutdown...")
        self.system_active = False
        
        # Stop components
        self._stop_components()
        
        # Wait for threads to complete
        if self.coordination_thread and self.coordination_thread.is_alive():
            self.coordination_thread.join(timeout=10)
        
        if self.monitoring_thread and self.monitoring_thread.is_alive():
            self.monitoring_thread.join(timeout=10)
        
        self.logger.info("Fleet Management System shutdown complete")
    
    def _stop_components(self):
        """Stop all system components"""
        for component_type, component in self.components.items():
            try:
                self.logger.info(f"Stopping {component_type.value}...")
                
                if hasattr(component, 'stop'):
                    component.stop()
                elif hasattr(component, 'stop_system'):
                    component.stop_system()
                elif hasattr(component, 'stop_systems'):
                    component.stop_systems()
                
                self.component_status[component_type].status = SystemStatus.SHUTTING_DOWN
                
            except Exception as e:
                self.logger.error(f"Error stopping {component_type.value}: {str(e)}")
    
    def _handle_shutdown_signal(self, signum, frame):
        """Handle shutdown signals"""
        self.logger.info(f"Received shutdown signal {signum}")
        self.stop_system()
        sys.exit(0)
    
    def _emergency_shutdown(self):
        """Emergency system shutdown"""
        self.logger.critical("Initiating emergency shutdown")
        self.system_active = False
        # Force stop without graceful cleanup
        sys.exit(1)
    
    # Recovery procedures for each component
    def _recover_prediction_engine(self):
        """Recover prediction engine component"""
        try:
            component = self.components[ComponentType.PREDICTION_ENGINE]
            if hasattr(component, 'restart'):
                component.restart()
            else:
                # Reinitialize component
                from .algorithm_1_rul_prediction import MultiModelRULPredictor
                self.components[ComponentType.PREDICTION_ENGINE] = MultiModelRULPredictor()
            
            self.component_status[ComponentType.PREDICTION_ENGINE].status = SystemStatus.HEALTHY
            self.component_status[ComponentType.PREDICTION_ENGINE].error_count = 0
            
        except Exception as e:
            self.logger.error(f"Prediction engine recovery failed: {str(e)}")
    
    def _recover_fleet_monitor(self):
        """Recover fleet monitor component"""
        try:
            component = self.components[ComponentType.FLEET_MONITOR]
            if hasattr(component, 'restart'):
                component.restart()
            
            self.component_status[ComponentType.FLEET_MONITOR].status = SystemStatus.HEALTHY
            self.component_status[ComponentType.FLEET_MONITOR].error_count = 0
            
        except Exception as e:
            self.logger.error(f"Fleet monitor recovery failed: {str(e)}")
    
    def _recover_maintenance_scheduler(self):
        """Recover maintenance scheduler component"""
        try:
            component = self.components[ComponentType.MAINTENANCE_SCHEDULER]
            if hasattr(component, 'restart'):
                component.restart()
            
            self.component_status[ComponentType.MAINTENANCE_SCHEDULER].status = SystemStatus.HEALTHY
            self.component_status[ComponentType.MAINTENANCE_SCHEDULER].error_count = 0
            
        except Exception as e:
            self.logger.error(f"Maintenance scheduler recovery failed: {str(e)}")
    
    def _recover_alert_system(self):
        """Recover alert system component"""
        try:
            component = self.components[ComponentType.ALERT_SYSTEM]
            if hasattr(component, 'restart'):
                component.restart()
            
            self.component_status[ComponentType.ALERT_SYSTEM].status = SystemStatus.HEALTHY
            self.component_status[ComponentType.ALERT_SYSTEM].error_count = 0
            
        except Exception as e:
            self.logger.error(f"Alert system recovery failed: {str(e)}")
    
    def _recover_flight_optimizer(self):
        """Recover flight optimizer component"""
        try:
            component = self.components[ComponentType.FLIGHT_OPTIMIZER]
            if hasattr(component, 'restart'):
                component.restart()
            
            self.component_status[ComponentType.FLIGHT_OPTIMIZER].status = SystemStatus.HEALTHY
            self.component_status[ComponentType.FLIGHT_OPTIMIZER].error_count = 0
            
        except Exception as e:
            self.logger.error(f"Flight optimizer recovery failed: {str(e)}")
    
    # Event handlers
    def _handle_component_failure(self, event: SystemEvent):
        """Handle component failure event"""
        component_type = event.component
        self.logger.error(f"Component failure detected: {component_type.value}")
        
        # Attempt automatic recovery
        if component_type in self.recovery_procedures:
            self.recovery_procedures[component_type]()
    
    def _handle_performance_degradation(self, event: SystemEvent):
        """Handle performance degradation event"""
        self.logger.warning(f"Performance degradation in {event.component.value}")
        # Implement performance optimization measures
    
    def _handle_resource_exhaustion(self, event: SystemEvent):
        """Handle resource exhaustion event"""
        self.logger.critical(f"Resource exhaustion: {event.message}")
        # Implement resource management measures
    
    def _handle_data_quality_issue(self, event: SystemEvent):
        """Handle data quality issues"""
        self.logger.warning(f"Data quality issue: {event.message}")
        # Implement data quality improvement measures
    
    def _handle_external_system_failure(self, event: SystemEvent):
        """Handle external system failures"""
        self.logger.error(f"External system failure: {event.message}")
        # Switch to backup systems or degraded mode
    
    # Fallback implementations
    def _fallback_rul_predictions(self, fleet_data: Dict) -> Dict:
        """Fallback RUL predictions when component is unavailable"""
        # Simplified fallback logic
        return {engine_id: {'predicted_rul': 75, 'confidence': 0.7} 
                for engine_id in range(1, 151)}
    
    def _fallback_fleet_health(self, fleet_data: Dict, rul_predictions: Dict) -> Dict:
        """Fallback fleet health assessment"""
        return {'fleet_availability': 0.85, 'average_health': 0.78}
    
    def _fallback_maintenance_scheduling(self, fleet_health: Dict) -> Dict:
        """Fallback maintenance scheduling"""
        return {'scheduled_items': [], 'conflicts': []}
    
    def _fallback_flight_optimization(self, fleet_health: Dict, maintenance_schedule: Dict) -> Dict:
        """Fallback flight optimization"""
        return {'optimized_assignments': [], 'summary': {}}
    
    # Utility methods
    def _calculate_system_error_rate(self) -> float:
        """Calculate overall system error rate"""
        total_errors = sum(status.error_count for status in self.component_status.values())
        total_components = len(self.component_status)
        return total_errors / total_components if total_components > 0 else 0.0
    
    def _calculate_system_availability(self) -> float:
        """Calculate system availability"""
        healthy_components = sum(
            1 for status in self.component_status.values() 
            if status.status in [SystemStatus.HEALTHY, SystemStatus.DEGRADED]
        )
        total_components = len(self.component_status)
        return healthy_components / total_components if total_components > 0 else 0.0
    
    def _execute_degradation_mitigation(self, health_status: Dict):
        """Execute mitigation for system degradation"""
        degraded_components = health_status.get('degraded_components', [])
        
        for component_type in degraded_components:
            # Reset error counts and attempt light recovery
            self.component_status[component_type].error_count = 0
            self.logger.info(f"Attempting mitigation for {component_type.value}")
    
    # Public interface methods
    def get_system_status(self) -> Dict:
        """Get comprehensive system status"""
        return {
            'system_active': self.system_active,
            'overall_health': self._assess_system_health(),
            'component_status': {
                comp_type.value: asdict(status) 
                for comp_type, status in self.component_status.items()
            },
            'performance_metrics': self.performance_metrics,
            'recent_events': self._get_recent_events(),
            'uptime': self._calculate_system_uptime()
        }
    
    def _get_recent_events(self) -> List[Dict]:
        """Get recent system events"""
        # Return last 10 events from history
        recent_events = []
        temp_events = []
        
        # Drain current queue to temporary list
        while not self.system_events.empty():
            try:
                temp_events.append(self.system_events.get_nowait())
            except queue.Empty:
                break
        
        # Get most recent events and put back
        recent_events = temp_events[-10:] if len(temp_events) > 10 else temp_events
        for event in temp_events:
            self.system_events.put(event)
        
        return [asdict(event) for event in recent_events]
    
    def _calculate_system_uptime(self) -> float:
        """Calculate system uptime in seconds"""
        if not hasattr(self, '_start_time'):
            self._start_time = time.time()
        return time.time() - self._start_time


# Main system entry point
class FleetManagementSystem:
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.orchestrator = SystemOrchestrator(
            coordination_interval=self.config.get('coordination_interval', 30)
        )
        self.logger = logging.getLogger(__name__)
    
    def start(self) -> bool:
        """Start the complete fleet management system"""
        return self.orchestrator.start_system()
    
    def stop(self):
        """Stop the fleet management system"""
        self.orchestrator.stop_system()
    
    def get_status(self) -> Dict:
        """Get system status"""
        return self.orchestrator.get_system_status()
    
    def is_healthy(self) -> bool:
        """Check if system is healthy"""
        status = self.get_status()
        return status['overall_health']['overall_status'] == SystemStatus.HEALTHY