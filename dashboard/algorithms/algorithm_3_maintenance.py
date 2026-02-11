"""
Algorithm 3: AI-Driven Maintenance Optimization and Dynamic Schedule Adaptation
Implementation of intelligent maintenance scheduling algorithms
"""

import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
from dataclasses import dataclass, asdict
from enum import Enum

class MaintenanceType(Enum):
    PREVENTIVE = "preventive"
    CORRECTIVE = "corrective"
    PREDICTIVE = "predictive"
    EMERGENCY = "emergency"

class Priority(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4
    EMERGENCY = 5

@dataclass
class MaintenanceItem:
    engine_id: str
    priority_score: float
    rul_remaining: float
    confidence_level: float
    maintenance_type: MaintenanceType
    estimated_duration: int  # hours
    required_resources: List[str]
    operational_impact: str
    cost_estimate: float
    flexibility_window: int  # days
    earliest_start: datetime = None
    latest_completion: datetime = None

@dataclass
class ScheduleEntry:
    maintenance_item: MaintenanceItem
    scheduled_start: datetime
    scheduled_end: datetime
    assigned_resources: List[str]
    bay_assignment: str
    technician_team: List[str]

class MaintenanceScheduler:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.available_resources = self._initialize_resources()
        self.maintenance_bays = self._initialize_maintenance_bays()
        self.technician_teams = self._initialize_teams()
        self.current_schedule = []
        
    def _initialize_resources(self) -> Dict:
        """Initialize available maintenance resources"""
        return {
            'maintenance_bays': ['Bay_A', 'Bay_B', 'Bay_C', 'Bay_D'],
            'specialized_equipment': ['Engine_Hoist', 'Borescope', 'Vibration_Analyzer', 'Test_Cell'],
            'spare_parts_inventory': {
                'turbine_blades': 50,
                'fuel_injectors': 30,
                'bearings': 100,
                'sensors': 200
            },
            'technician_teams': ['Team_Alpha', 'Team_Beta', 'Team_Gamma', 'Team_Delta']
        }
    
    def _initialize_maintenance_bays(self) -> Dict:
        """Initialize maintenance bay availability"""
        return {
            'Bay_A': {'available': True, 'capacity': 'heavy_maintenance'},
            'Bay_B': {'available': True, 'capacity': 'medium_maintenance'},
            'Bay_C': {'available': True, 'capacity': 'light_maintenance'},
            'Bay_D': {'available': True, 'capacity': 'inspection'}
        }
    
    def _initialize_teams(self) -> Dict:
        """Initialize technician team availability"""
        return {
            'Team_Alpha': {'available': True, 'specialization': 'turbine', 'size': 4},
            'Team_Beta': {'available': True, 'specialization': 'fuel_system', 'size': 3},
            'Team_Gamma': {'available': True, 'specialization': 'electronics', 'size': 5},
            'Team_Delta': {'available': True, 'specialization': 'general', 'size': 6}
        }

    def determine_maintenance_type(self, engine_data: Dict) -> MaintenanceType:
        """Determine the type of maintenance required"""
        health_status = engine_data.get('health_status', 'NORMAL')
        rul_remaining = engine_data.get('rul_prediction', {}).get('predicted_rul', 100)
        anomaly_detected = engine_data.get('anomaly_detected', False)
        
        if health_status == "CRITICAL" or rul_remaining < 10:
            return MaintenanceType.EMERGENCY
        elif anomaly_detected:
            return MaintenanceType.CORRECTIVE
        elif rul_remaining < 50:
            return MaintenanceType.PREDICTIVE
        else:
            return MaintenanceType.PREVENTIVE

    def estimate_maintenance_duration(self, engine_data: Dict) -> int:
        """Estimate maintenance duration in hours"""
        maintenance_type = self.determine_maintenance_type(engine_data)
        base_durations = {
            MaintenanceType.PREVENTIVE: 8,
            MaintenanceType.PREDICTIVE: 16,
            MaintenanceType.CORRECTIVE: 24,
            MaintenanceType.EMERGENCY: 48
        }
        
        complexity_factor = engine_data.get('complexity_rating', 1.0)
        return int(base_durations[maintenance_type] * complexity_factor)

    def determine_required_resources(self, engine_data: Dict) -> List[str]:
        """Determine required resources for maintenance"""
        maintenance_type = self.determine_maintenance_type(engine_data)
        base_resources = []
        
        if maintenance_type in [MaintenanceType.EMERGENCY, MaintenanceType.CORRECTIVE]:
            base_resources.extend(['Engine_Hoist', 'Borescope', 'Test_Cell'])
        elif maintenance_type == MaintenanceType.PREDICTIVE:
            base_resources.extend(['Borescope', 'Vibration_Analyzer'])
        else:
            base_resources.extend(['Vibration_Analyzer'])
            
        return base_resources

    def calculate_comprehensive_priority(self, engine_data: Dict) -> float:
        """Calculate comprehensive maintenance priority score"""
        rul_weight = 0.35
        health_weight = 0.25
        trend_weight = 0.20
        criticality_weight = 0.15
        operational_weight = 0.05
        
        # RUL component (inverse relationship)
        rul_remaining = engine_data.get('rul_prediction', {}).get('predicted_rul', 100)
        rul_score = max(0, (100 - rul_remaining) / 100)
        
        # Health status component
        health_mapping = {'NORMAL': 0.1, 'WARNING': 0.5, 'CRITICAL': 0.9, 'EMERGENCY': 1.0}
        health_score = health_mapping.get(engine_data.get('health_status', 'NORMAL'), 0.1)
        
        # Degradation trend component
        trend_score = min(1.0, engine_data.get('trend_analysis', {}).get('degradation_rate', 0.1))
        
        # Criticality rating component
        criticality_score = engine_data.get('criticality_rating', 0.5)
        
        # Operational schedule impact
        operational_score = engine_data.get('operational_impact_score', 0.3)
        
        total_score = (
            rul_score * rul_weight +
            health_score * health_weight +
            trend_score * trend_weight +
            criticality_score * criticality_weight +
            operational_score * operational_weight
        )
        
        return min(1.0, total_score)

    def calculate_scheduling_flexibility(self, engine_data: Dict) -> int:
        """Calculate scheduling flexibility window in days"""
        rul_remaining = engine_data.get('rul_prediction', {}).get('predicted_rul', 100)
        confidence = engine_data.get('rul_prediction', {}).get('confidence', 0.8)
        
        base_flexibility = max(1, int(rul_remaining * 0.1))  # 10% of RUL as flexibility
        confidence_adjustment = int(base_flexibility * confidence)
        
        return min(30, max(1, confidence_adjustment))  # Between 1-30 days

    def _reset_resources(self):
        """Reset all resources to available for a fresh scheduling run."""
        for bay in self.maintenance_bays.values():
            bay['available'] = True
        for team in self.technician_teams.values():
            team['available'] = True
        self.current_schedule = []

    def optimize_maintenance_schedule(self, fleet_status: Dict) -> Tuple[List[ScheduleEntry], List[Dict]]:
        """
        Algorithm 3.1: AI-Driven Maintenance Optimization
        Main scheduling optimization function
        """
        # Reset resources so bays/teams are not permanently locked
        self._reset_resources()

        maintenance_queue = []
        
        # Build maintenance queue
        for engine_id, engine_data in fleet_status.items():
            health_status = engine_data.get('health_status', 'NORMAL')
            
            if health_status in ["WARNING", "CRITICAL", "ANOMALY"]:
                maintenance_item = MaintenanceItem(
                    engine_id=engine_id,
                    priority_score=self.calculate_comprehensive_priority(engine_data),
                    rul_remaining=engine_data.get('rul_prediction', {}).get('predicted_rul', 100),
                    confidence_level=engine_data.get('rul_prediction', {}).get('confidence', 0.8),
                    maintenance_type=self.determine_maintenance_type(engine_data),
                    estimated_duration=self.estimate_maintenance_duration(engine_data),
                    required_resources=self.determine_required_resources(engine_data),
                    operational_impact=engine_data.get('operational_impact', 'medium'),
                    cost_estimate=engine_data.get('cost_implications', {}).get('estimated_cost', 10000),
                    flexibility_window=self.calculate_scheduling_flexibility(engine_data)
                )
                maintenance_queue.append(maintenance_item)
        
        # Sort by priority score (highest first)
        maintenance_queue.sort(key=lambda x: x.priority_score, reverse=True)
        
        # Multi-criteria optimization
        optimal_schedule = self._solve_maintenance_scheduling_problem(maintenance_queue)
        
        # Resource allocation with conflict resolution
        scheduled_maintenance, resource_conflicts = self._allocate_resources(optimal_schedule)
        
        # Update system state
        self._update_maintenance_database(scheduled_maintenance)
        
        return scheduled_maintenance, resource_conflicts

    def _solve_maintenance_scheduling_problem(self, maintenance_queue: List[MaintenanceItem]) -> List[MaintenanceItem]:
        """Solve maintenance scheduling optimization problem"""
        # Priority-based scheduling with resource constraints
        scheduled_items = []
        
        for item in maintenance_queue:
            # Calculate optimal timing based on multiple factors
            optimal_timing = self._calculate_optimal_timing(item)
            item.earliest_start = optimal_timing['earliest']
            item.latest_completion = optimal_timing['latest']
            scheduled_items.append(item)
        
        return scheduled_items

    def _calculate_optimal_timing(self, item: MaintenanceItem) -> Dict:
        """Calculate optimal timing for maintenance item"""
        current_time = datetime.now()
        
        # Base timing on RUL and priority
        if item.maintenance_type == MaintenanceType.EMERGENCY:
            earliest = current_time + timedelta(hours=2)  # Emergency response
        elif item.priority_score > 0.8:
            earliest = current_time + timedelta(hours=24)  # High priority
        else:
            earliest = current_time + timedelta(days=2)  # Standard scheduling
        
        latest = earliest + timedelta(days=item.flexibility_window)
        
        return {'earliest': earliest, 'latest': latest}

    def _allocate_resources(self, optimal_schedule: List[MaintenanceItem]) -> Tuple[List[ScheduleEntry], List[Dict]]:
        """Allocate resources to maintenance items"""
        scheduled_maintenance = []
        resource_conflicts = []
        available_resources = self.available_resources.copy()
        
        for item in optimal_schedule:
            allocation_result = self._allocate_maintenance_resources(item, available_resources, scheduled_maintenance)
            
            if allocation_result['success']:
                schedule_entry = ScheduleEntry(
                    maintenance_item=item,
                    scheduled_start=allocation_result['start_time'],
                    scheduled_end=allocation_result['end_time'],
                    assigned_resources=allocation_result['resources'],
                    bay_assignment=allocation_result['bay'],
                    technician_team=allocation_result['team']
                )
                scheduled_maintenance.append(schedule_entry)
                
                # Update available resources
                self._update_resource_availability(available_resources, allocation_result)
            else:
                resource_conflicts.append({
                    'engine_id': item.engine_id,
                    'conflict_type': allocation_result['conflict_type'],
                    'required_resources': item.required_resources,
                    'alternative_slots': allocation_result.get('alternatives', [])
                })
        
        return scheduled_maintenance, resource_conflicts

    def _allocate_maintenance_resources(self, item: MaintenanceItem, available_resources: Dict, 
                                      existing_schedule: List[ScheduleEntry]) -> Dict:
        """Allocate specific resources to a maintenance item"""
        # Find available maintenance bay
        suitable_bay = self._find_suitable_bay(item, available_resources)
        if not suitable_bay:
            return {'success': False, 'conflict_type': 'bay_unavailable'}
        
        # Find available technician team
        suitable_team = self._find_suitable_team(item, available_resources)
        if not suitable_team:
            return {'success': False, 'conflict_type': 'team_unavailable'}
        
        # Schedule timing
        start_time = self._find_optimal_start_time(item, existing_schedule)
        end_time = start_time + timedelta(hours=item.estimated_duration)
        
        return {
            'success': True,
            'start_time': start_time,
            'end_time': end_time,
            'bay': suitable_bay,
            'team': suitable_team,
            'resources': item.required_resources
        }

    def _find_suitable_bay(self, item: MaintenanceItem, available_resources: Dict) -> Optional[str]:
        """Find suitable maintenance bay for the item"""
        for bay_id, bay_info in self.maintenance_bays.items():
            if bay_info['available'] and self._is_bay_suitable(bay_info, item):
                return bay_id
        return None

    def _is_bay_suitable(self, bay_info: Dict, item: MaintenanceItem) -> bool:
        """Check if bay is suitable for maintenance type"""
        capacity_requirements = {
            MaintenanceType.EMERGENCY: 'heavy_maintenance',
            MaintenanceType.CORRECTIVE: 'medium_maintenance',
            MaintenanceType.PREDICTIVE: 'light_maintenance',
            MaintenanceType.PREVENTIVE: 'inspection'
        }
        
        required_capacity = capacity_requirements.get(item.maintenance_type, 'light_maintenance')
        bay_capacity = bay_info.get('capacity', 'inspection')
        
        capacity_hierarchy = ['inspection', 'light_maintenance', 'medium_maintenance', 'heavy_maintenance']
        required_level = capacity_hierarchy.index(required_capacity)
        bay_level = capacity_hierarchy.index(bay_capacity)
        
        return bay_level >= required_level

    def _find_suitable_team(self, item: MaintenanceItem, available_resources: Dict) -> Optional[str]:
        """Find suitable technician team for the item"""
        for team_id, team_info in self.technician_teams.items():
            if team_info['available'] and self._is_team_suitable(team_info, item):
                return team_id
        return None

    def _is_team_suitable(self, team_info: Dict, item: MaintenanceItem) -> bool:
        """Check if team is suitable for maintenance type"""
        # General teams can handle any maintenance
        if team_info['specialization'] == 'general':
            return True
        
        # Match specialization to maintenance requirements
        maintenance_specializations = {
            'turbine': ['turbine_blades', 'compressor_maintenance'],
            'fuel_system': ['fuel_injectors', 'fuel_pumps'],
            'electronics': ['sensors', 'control_systems']
        }
        
        required_resources = item.required_resources
        team_specialization = team_info['specialization']
        
        if team_specialization in maintenance_specializations:
            specialized_resources = maintenance_specializations[team_specialization]
            return any(resource in str(required_resources) for resource in specialized_resources)
        
        return True

    def _find_optimal_start_time(self, item: MaintenanceItem, existing_schedule: List[ScheduleEntry]) -> datetime:
        """Find optimal start time considering existing schedule"""
        earliest_start = item.earliest_start or datetime.now() + timedelta(hours=4)
        
        # Check for conflicts with existing schedule
        for scheduled_item in existing_schedule:
            if self._has_resource_conflict(item, scheduled_item):
                # Adjust start time to avoid conflict
                conflict_end = scheduled_item.scheduled_end
                if conflict_end > earliest_start:
                    earliest_start = conflict_end + timedelta(hours=1)  # Buffer time
        
        return earliest_start

    def _has_resource_conflict(self, item: MaintenanceItem, scheduled_item: ScheduleEntry) -> bool:
        """Check if there's a resource conflict between items"""
        # Check bay conflicts
        required_bay_type = self._get_required_bay_type(item)
        scheduled_bay_type = self._get_required_bay_type(scheduled_item.maintenance_item)
        
        if required_bay_type == scheduled_bay_type:
            return True
        
        # Check resource conflicts
        required_resources = set(item.required_resources)
        scheduled_resources = set(scheduled_item.assigned_resources)
        
        return bool(required_resources.intersection(scheduled_resources))

    def _get_required_bay_type(self, item: MaintenanceItem) -> str:
        """Get required bay type for maintenance item"""
        type_mapping = {
            MaintenanceType.EMERGENCY: 'heavy_maintenance',
            MaintenanceType.CORRECTIVE: 'medium_maintenance',
            MaintenanceType.PREDICTIVE: 'light_maintenance',
            MaintenanceType.PREVENTIVE: 'inspection'
        }
        return type_mapping.get(item.maintenance_type, 'light_maintenance')

    def _update_resource_availability(self, available_resources: Dict, allocation_result: Dict):
        """Update resource availability after allocation"""
        # Mark bay as occupied
        bay = allocation_result['bay']
        if bay in self.maintenance_bays:
            self.maintenance_bays[bay]['available'] = False
        
        # Mark team as occupied
        team = allocation_result['team']
        if team in self.technician_teams:
            self.technician_teams[team]['available'] = False

    def _update_maintenance_database(self, scheduled_maintenance: List[ScheduleEntry]):
        """Update maintenance database with scheduled items"""
        for entry in scheduled_maintenance:
            self.current_schedule.append(entry)
            self.logger.info(f"Scheduled maintenance for engine {entry.maintenance_item.engine_id}")

    def adapt_maintenance_schedule(self, trigger_event: Dict) -> List[ScheduleEntry]:
        """
        Algorithm 3.2: Dynamic Schedule Adaptation
        Adapt maintenance schedule based on trigger events
        """
        current_schedule = self.current_schedule.copy()
        
        event_type = trigger_event.get('type', 'unknown')
        
        if event_type == "CRITICAL_RUL_CHANGE":
            current_schedule = self._handle_critical_rul_change(trigger_event, current_schedule)
        elif event_type == "RESOURCE_UNAVAILABILITY":
            current_schedule = self._handle_resource_unavailability(trigger_event, current_schedule)
        elif event_type == "OPERATIONAL_DEMAND_CHANGE":
            current_schedule = self._handle_operational_demand_change(trigger_event, current_schedule)
        else:
            self.logger.warning(f"Unknown trigger event type: {event_type}")
        
        # Validate schedule integrity
        if self._validate_updated_schedule(current_schedule):
            self.current_schedule = current_schedule
            self.logger.info("Schedule successfully adapted")
        else:
            self.logger.error("Schedule validation failed, rolling back changes")
        
        return current_schedule

    def _handle_critical_rul_change(self, trigger_event: Dict, current_schedule: List[ScheduleEntry]) -> List[ScheduleEntry]:
        """Handle critical RUL change event"""
        affected_engine = trigger_event.get('engine_id')
        new_rul = trigger_event.get('new_rul', 0)
        
        if new_rul < 10:  # Critical threshold
            # Find emergency maintenance slot
            emergency_slot = self._find_emergency_maintenance_slot()
            if emergency_slot:
                emergency_maintenance = self._create_emergency_maintenance(affected_engine, emergency_slot)
                current_schedule.insert(0, emergency_maintenance)  # Highest priority
                self.logger.critical(f"Emergency maintenance scheduled for engine {affected_engine}")
        
        return current_schedule

    def _handle_resource_unavailability(self, trigger_event: Dict, current_schedule: List[ScheduleEntry]) -> List[ScheduleEntry]:
        """Handle resource unavailability event"""
        unavailable_resource = trigger_event.get('resource')
        
        affected_schedules = [
            entry for entry in current_schedule
            if unavailable_resource in entry.assigned_resources
        ]
        
        for entry in affected_schedules:
            # Attempt to reschedule
            rescheduled_entry = self._reschedule_maintenance_item(entry)
            if rescheduled_entry:
                current_schedule.remove(entry)
                current_schedule.append(rescheduled_entry)
        
        return current_schedule

    def _handle_operational_demand_change(self, trigger_event: Dict, current_schedule: List[ScheduleEntry]) -> List[ScheduleEntry]:
        """Handle operational demand change event"""
        new_requirements = trigger_event.get('new_requirements', {})
        
        # Rebalance schedule based on new operational priorities
        rebalanced_schedule = []
        for entry in current_schedule:
            adjusted_entry = self._adjust_for_operational_requirements(entry, new_requirements)
            rebalanced_schedule.append(adjusted_entry)
        
        # Re-sort by updated priorities
        rebalanced_schedule.sort(key=lambda x: x.maintenance_item.priority_score, reverse=True)
        
        return rebalanced_schedule

    def _find_emergency_maintenance_slot(self) -> Optional[datetime]:
        """Find emergency maintenance slot within 24 hours"""
        current_time = datetime.now()
        return current_time + timedelta(hours=2)  # Emergency response time

    def _create_emergency_maintenance(self, engine_id: str, emergency_slot: datetime) -> ScheduleEntry:
        """Create emergency maintenance schedule entry"""
        emergency_item = MaintenanceItem(
            engine_id=engine_id,
            priority_score=1.0,  # Maximum priority
            rul_remaining=0,
            confidence_level=1.0,
            maintenance_type=MaintenanceType.EMERGENCY,
            estimated_duration=48,
            required_resources=['Engine_Hoist', 'Test_Cell', 'Borescope'],
            operational_impact='critical',
            cost_estimate=50000,
            flexibility_window=0
        )
        
        return ScheduleEntry(
            maintenance_item=emergency_item,
            scheduled_start=emergency_slot,
            scheduled_end=emergency_slot + timedelta(hours=48),
            assigned_resources=['Engine_Hoist', 'Test_Cell', 'Borescope'],
            bay_assignment='Bay_A',  # Use heavy maintenance bay
            technician_team=['Team_Alpha', 'Team_Beta']  # Multiple teams for emergency
        )

    def _reschedule_maintenance_item(self, entry: ScheduleEntry) -> Optional[ScheduleEntry]:
        """Reschedule a maintenance item to alternative slot"""
        # Find alternative resources and timing
        alternative_start = entry.scheduled_start + timedelta(hours=8)
        alternative_bay = self._find_alternative_bay(entry.bay_assignment)
        alternative_team = self._find_alternative_team(entry.technician_team)
        
        if alternative_bay and alternative_team:
            entry.scheduled_start = alternative_start
            entry.scheduled_end = alternative_start + timedelta(hours=entry.maintenance_item.estimated_duration)
            entry.bay_assignment = alternative_bay
            entry.technician_team = alternative_team
            return entry
        
        return None

    def _find_alternative_bay(self, current_bay: str) -> Optional[str]:
        """Find alternative maintenance bay"""
        for bay_id, bay_info in self.maintenance_bays.items():
            if bay_id != current_bay and bay_info['available']:
                return bay_id
        return None

    def _find_alternative_team(self, current_teams: List[str]) -> Optional[List[str]]:
        """Find alternative technician team"""
        for team_id, team_info in self.technician_teams.items():
            if team_id not in current_teams and team_info['available']:
                return [team_id]
        return None

    def _adjust_for_operational_requirements(self, entry: ScheduleEntry, new_requirements: Dict) -> ScheduleEntry:
        """Adjust maintenance entry for new operational requirements"""
        # Adjust priority based on new requirements
        priority_adjustment = new_requirements.get('priority_adjustments', {}).get(entry.maintenance_item.engine_id, 0)
        entry.maintenance_item.priority_score += priority_adjustment
        entry.maintenance_item.priority_score = min(1.0, max(0.0, entry.maintenance_item.priority_score))
        
        return entry

    def _validate_updated_schedule(self, schedule: List[ScheduleEntry]) -> bool:
        """Validate the integrity of the updated schedule"""
        # Check for resource conflicts
        for i, entry1 in enumerate(schedule):
            for j, entry2 in enumerate(schedule[i+1:], i+1):
                if self._schedules_conflict(entry1, entry2):
                    self.logger.error(f"Schedule conflict between engines {entry1.maintenance_item.engine_id} and {entry2.maintenance_item.engine_id}")
                    return False
        
        # Check resource availability
        for entry in schedule:
            if not self._validate_resource_allocation(entry):
                self.logger.error(f"Invalid resource allocation for engine {entry.maintenance_item.engine_id}")
                return False
        
        return True

    def _schedules_conflict(self, entry1: ScheduleEntry, entry2: ScheduleEntry) -> bool:
        """Check if two schedule entries conflict"""
        # Time overlap check
        if (entry1.scheduled_start < entry2.scheduled_end and 
            entry1.scheduled_end > entry2.scheduled_start):
            
            # Resource conflict check
            if (entry1.bay_assignment == entry2.bay_assignment or
                set(entry1.assigned_resources).intersection(set(entry2.assigned_resources))):
                return True
        
        return False

    def _validate_resource_allocation(self, entry: ScheduleEntry) -> bool:
        """Validate resource allocation for a schedule entry"""
        # Check if assigned resources are available and sufficient
        required_resources = set(entry.maintenance_item.required_resources)
        assigned_resources = set(entry.assigned_resources)
        
        return required_resources.issubset(assigned_resources)

    def get_maintenance_summary(self) -> Dict:
        """Get summary of current maintenance schedule"""
        if not self.current_schedule:
            return {'total_items': 0, 'summary': 'No maintenance scheduled'}
        
        summary = {
            'total_items': len(self.current_schedule),
            'by_priority': {},
            'by_type': {},
            'resource_utilization': self._calculate_resource_utilization(),
            'next_maintenance': None
        }
        
        # Analyze by priority and type
        for entry in self.current_schedule:
            priority = self._get_priority_category(entry.maintenance_item.priority_score)
            maintenance_type = entry.maintenance_item.maintenance_type.value
            
            summary['by_priority'][priority] = summary['by_priority'].get(priority, 0) + 1
            summary['by_type'][maintenance_type] = summary['by_type'].get(maintenance_type, 0) + 1
        
        # Next maintenance
        if self.current_schedule:
            next_item = min(self.current_schedule, key=lambda x: x.scheduled_start)
            summary['next_maintenance'] = {
                'engine_id': next_item.maintenance_item.engine_id,
                'scheduled_start': next_item.scheduled_start.isoformat(),
                'type': next_item.maintenance_item.maintenance_type.value
            }
        
        return summary

    def _get_priority_category(self, priority_score: float) -> str:
        """Convert priority score to category"""
        if priority_score >= 0.9:
            return 'Critical'
        elif priority_score >= 0.7:
            return 'High'
        elif priority_score >= 0.4:
            return 'Medium'
        else:
            return 'Low'

    def _calculate_resource_utilization(self) -> Dict:
        """Calculate resource utilization statistics"""
        total_bays = len(self.maintenance_bays)
        occupied_bays = sum(1 for bay in self.maintenance_bays.values() if not bay['available'])
        
        total_teams = len(self.technician_teams)
        occupied_teams = sum(1 for team in self.technician_teams.values() if not team['available'])
        
        return {
            'bay_utilization': occupied_bays / total_bays if total_bays > 0 else 0,
            'team_utilization': occupied_teams / total_teams if total_teams > 0 else 0,
            'schedule_efficiency': min(1.0, len(self.current_schedule) / (total_bays * 3))  # Assuming 3 shifts
        }