"""
Algorithm 5: Engine-Health-Aware Flight Optimization and Adaptive Route Planning
Implementation of flight operations optimization algorithms
"""

import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
from dataclasses import dataclass, asdict
from enum import Enum
import math

class FlightPhase(Enum):
    TAXI = "taxi"
    TAKEOFF = "takeoff"
    CLIMB = "climb"
    CRUISE = "cruise"
    DESCENT = "descent"
    LANDING = "landing"

class WeatherCondition(Enum):
    CLEAR = "clear"
    CLOUDS = "clouds"
    RAIN = "rain"
    STORM = "storm"
    SNOW = "snow"
    FOG = "fog"

@dataclass
class FlightRequirements:
    aircraft_type: str
    passenger_capacity: int
    cargo_weight: float
    range_requirement: float
    fuel_efficiency_target: float
    noise_restrictions: bool
    environmental_constraints: List[str]

@dataclass
class RouteSegment:
    start_point: Tuple[float, float]  # (lat, lon)
    end_point: Tuple[float, float]
    distance: float  # nautical miles
    altitude: int   # feet
    weather_conditions: WeatherCondition
    air_traffic_density: float  # 0-1 scale
    fuel_consumption_factor: float

@dataclass
class Flight:
    id: str
    origin: str
    destination: str
    aircraft_type: str
    scheduled_departure: datetime
    scheduled_arrival: datetime
    passenger_count: int
    cargo_weight: float
    route_requirements: FlightRequirements
    assigned_engine: Optional[str] = None
    current_route: Optional[List[RouteSegment]] = None
    priority_level: int = 1  # 1-5 scale

@dataclass
class Engine:
    id: str
    aircraft_type: str
    health_status: str
    rul_prediction: Dict
    efficiency_rating: float
    maintenance_window: Optional[Tuple[datetime, datetime]]
    operational_restrictions: List[str]
    fuel_burn_rate: float  # gallons per hour
    noise_level: float
    emission_rating: float

class FlightOptimizer:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.engines = {}
        self.flights = {}
        self.route_database = {}
        self.weather_service = WeatherService()
        self.air_traffic_service = AirTrafficService()
        
    def register_engine(self, engine: Engine):
        """Register an engine in the optimization system"""
        self.engines[engine.id] = engine
        self.logger.info(f"Engine {engine.id} registered for flight optimization")
    
    def register_flight(self, flight: Flight):
        """Register a flight for optimization"""
        self.flights[flight.id] = flight
        self.logger.info(f"Flight {flight.id} registered for optimization")
    
    def optimize_flight_operations(self) -> Dict[str, Dict]:
        """
        Algorithm 5.1: Engine-Health-Aware Flight Optimization
        Main flight optimization function
        """
        fleet_health_status = self._get_current_fleet_health()
        scheduled_flights = self._get_upcoming_flight_schedule()
        
        optimized_assignments = []
        
        for flight in scheduled_flights:
            # Get available engines for this flight type
            compatible_engines = self._filter_engines_by_flight_requirements(
                fleet_health_status,
                flight.aircraft_type,
                flight.route_requirements
            )
            
            if not compatible_engines:
                self.logger.warning(f"No compatible engines found for flight {flight.id}")
                continue
            
            # Score engines based on multiple criteria
            engine_scores = self._score_engines_for_flight(compatible_engines, flight)
            
            # Select optimal engine assignment
            optimal_engine_id = max(engine_scores.keys(), key=lambda x: engine_scores[x])
            optimal_engine = self.engines[optimal_engine_id]
            
            # Generate flight-specific recommendations
            flight_recommendations = self._generate_flight_recommendations(
                flight, optimal_engine, fleet_health_status[optimal_engine_id]
            )
            
            # Assess flight risk
            risk_assessment = self._assess_flight_risk(flight, optimal_engine)
            
            # Get backup engines
            backup_engines = self._get_backup_engines(engine_scores, exclude=[optimal_engine_id])
            
            optimized_assignment = {
                'flight_id': flight.id,
                'assigned_engine': optimal_engine_id,
                'assignment_score': engine_scores[optimal_engine_id],
                'recommendations': flight_recommendations,
                'risk_assessment': risk_assessment,
                'backup_engines': backup_engines
            }
            
            optimized_assignments.append(optimized_assignment)
        
        # Validate and optimize fleet-wide assignments
        validated_assignments = self._validate_fleet_assignments(optimized_assignments)
        
        return {
            'optimized_assignments': validated_assignments,
            'optimization_summary': self._generate_optimization_summary(validated_assignments)
        }
    
    def _get_current_fleet_health(self) -> Dict:
        """Get current health status for all engines"""
        fleet_health = {}
        for engine_id, engine in self.engines.items():
            fleet_health[engine_id] = {
                'health_status': engine.health_status,
                'rul_prediction': engine.rul_prediction,
                'efficiency_rating': engine.efficiency_rating,
                'operational_restrictions': engine.operational_restrictions,
                'maintenance_window': engine.maintenance_window
            }
        return fleet_health
    
    def _get_upcoming_flight_schedule(self) -> List[Flight]:
        """Get upcoming flights that need optimization"""
        current_time = datetime.now()
        upcoming_flights = []
        
        for flight in self.flights.values():
            if flight.scheduled_departure > current_time:
                upcoming_flights.append(flight)
        
        # Sort by priority and departure time
        upcoming_flights.sort(key=lambda f: (f.priority_level, f.scheduled_departure), reverse=True)
        return upcoming_flights
    
    def _filter_engines_by_flight_requirements(self, fleet_health: Dict, 
                                             aircraft_type: str, 
                                             requirements: FlightRequirements) -> List[str]:
        """Filter engines that meet flight requirements"""
        compatible_engines = []
        
        for engine_id, engine in self.engines.items():
            if engine.aircraft_type != aircraft_type:
                continue
            
            health_data = fleet_health[engine_id]
            
            # Check health status
            if health_data['health_status'] in ['CRITICAL', 'GROUNDED']:
                continue
            
            # Check maintenance window conflicts
            if self._has_maintenance_conflict(engine, requirements):
                continue
            
            # Check operational restrictions
            if self._violates_operational_restrictions(engine, requirements):
                continue
            
            compatible_engines.append(engine_id)
        
        return compatible_engines
    
    def _has_maintenance_conflict(self, engine: Engine, requirements: FlightRequirements) -> bool:
        """Check if engine has maintenance window conflicts"""
        if not engine.maintenance_window:
            return False
        
        # Implementation would check against flight schedule
        return False  # Simplified for now
    
    def _violates_operational_restrictions(self, engine: Engine, requirements: FlightRequirements) -> bool:
        """Check if flight violates engine operational restrictions"""
        for restriction in engine.operational_restrictions:
            if restriction == 'noise_sensitive' and requirements.noise_restrictions:
                if engine.noise_level > 75:  # dB threshold
                    return True
            elif restriction == 'short_haul_only' and requirements.range_requirement > 2000:
                return True
            elif restriction == 'reduced_power' and requirements.passenger_capacity > 200:
                return True
        
        return False
    
    def _score_engines_for_flight(self, compatible_engines: List[str], flight: Flight) -> Dict[str, float]:
        """Score engines based on health, efficiency, and operational factors"""
        engine_scores = {}
        
        for engine_id in compatible_engines:
            engine = self.engines[engine_id]
            
            health_score = self._calculate_health_fitness_score(engine, flight)
            efficiency_score = self._calculate_fuel_efficiency_score(engine, flight)
            maintenance_score = self._calculate_maintenance_alignment_score(engine, flight)
            operational_score = self._calculate_operational_readiness_score(engine, flight)
            
            total_score = (
                health_score * 0.35 +
                efficiency_score * 0.25 +
                maintenance_score * 0.25 +
                operational_score * 0.15
            )
            
            engine_scores[engine_id] = total_score
        
        return engine_scores
    
    def _calculate_health_fitness_score(self, engine: Engine, flight: Flight) -> float:
        """Calculate health fitness score for engine-flight combination"""
        base_score = 1.0
        
        # RUL consideration
        rul = engine.rul_prediction.get('predicted_rul', 100)
        rul_score = min(1.0, rul / 100.0)  # Normalize to 0-1
        
        # Health status penalty
        health_penalties = {
            'NORMAL': 0.0,
            'WARNING': 0.2,
            'CRITICAL': 0.8,
            'GROUNDED': 1.0
        }
        health_penalty = health_penalties.get(engine.health_status, 0.5)
        
        # Flight duration consideration
        flight_duration = (flight.scheduled_arrival - flight.scheduled_departure).total_seconds() / 3600
        duration_factor = 1.0 - (flight_duration / 24.0)  # Longer flights are more demanding
        
        health_fitness = base_score * rul_score * (1 - health_penalty) * duration_factor
        return max(0.0, min(1.0, health_fitness))
    
    def _calculate_fuel_efficiency_score(self, engine: Engine, flight: Flight) -> float:
        """Calculate fuel efficiency score"""
        base_efficiency = engine.efficiency_rating
        
        # Route-specific adjustments
        route_factor = 1.0
        if hasattr(flight, 'route_requirements'):
            if flight.route_requirements.range_requirement > 3000:  # Long haul
                route_factor = base_efficiency * 1.1  # Reward efficiency on long routes
            elif flight.route_requirements.range_requirement < 500:  # Short haul
                route_factor = base_efficiency * 0.9   # Efficiency less critical on short routes
        
        # Weight consideration
        weight_factor = 1.0
        if flight.cargo_weight > 10000:  # Heavy cargo
            weight_factor = base_efficiency * 0.95  # Slight penalty for heavy loads
        
        efficiency_score = base_efficiency * route_factor * weight_factor
        return max(0.0, min(1.0, efficiency_score))
    
    def _calculate_maintenance_alignment_score(self, engine: Engine, flight: Flight) -> float:
        """Calculate maintenance alignment score"""
        if not engine.maintenance_window:
            return 1.0  # No maintenance scheduled
        
        maintenance_start, maintenance_end = engine.maintenance_window
        
        # Check if flight conflicts with maintenance
        if (flight.scheduled_departure < maintenance_end and 
            flight.scheduled_arrival > maintenance_start):
            return 0.0  # Direct conflict
        
        # Calculate time to maintenance
        time_to_maintenance = (maintenance_start - flight.scheduled_arrival).total_seconds() / 3600
        
        if time_to_maintenance < 0:  # Maintenance already passed
            return 1.0
        elif time_to_maintenance < 24:  # Less than 24 hours
            return 0.5  # Moderate penalty
        elif time_to_maintenance < 72:  # Less than 72 hours
            return 0.8  # Minor penalty
        else:
            return 1.0  # No penalty
    
    def _calculate_operational_readiness_score(self, engine: Engine, flight: Flight) -> float:
        """Calculate operational readiness score"""
        readiness_score = 1.0
        
        # Check operational restrictions
        for restriction in engine.operational_restrictions:
            if restriction == 'noise_sensitive':
                # Check if flight operates from noise-sensitive airports
                if self._is_noise_sensitive_route(flight):
                    readiness_score *= 0.8
            elif restriction == 'weather_limited':
                # Check weather conditions
                if self._has_adverse_weather(flight):
                    readiness_score *= 0.7
        
        return max(0.0, readiness_score)
    
    def _generate_flight_recommendations(self, flight: Flight, engine: Engine, health_data: Dict) -> List[str]:
        """Generate flight-specific recommendations"""
        recommendations = []
        
        # Health-based recommendations
        if health_data['health_status'] == 'WARNING':
            recommendations.append("Monitor engine parameters closely during flight")
            recommendations.append("Consider shorter route if weather permits")
        
        # Efficiency recommendations
        if engine.efficiency_rating < 0.85:
            recommendations.append("Optimize climb profile for fuel efficiency")
            recommendations.append("Use continuous descent approach where possible")
        
        # Maintenance recommendations
        if engine.maintenance_window:
            days_to_maintenance = (engine.maintenance_window[0] - datetime.now()).days
            if days_to_maintenance < 7:
                recommendations.append(f"Engine maintenance scheduled in {days_to_maintenance} days")
        
        # Route-specific recommendations
        if flight.route_requirements.range_requirement > 4000:
            recommendations.append("Consider fuel stop for ultra-long range flights")
        
        return recommendations
    
    def _assess_flight_risk(self, flight: Flight, engine: Engine) -> Dict:
        """Assess risk for flight-engine combination"""
        risk_factors = {}
        overall_risk = 0.0
        
        # Health risk
        health_risk_map = {'NORMAL': 0.1, 'WARNING': 0.4, 'CRITICAL': 0.8, 'GROUNDED': 1.0}
        health_risk = health_risk_map.get(engine.health_status, 0.5)
        risk_factors['health_risk'] = health_risk
        
        # RUL risk
        rul = engine.rul_prediction.get('predicted_rul', 100)
        rul_risk = max(0.0, (50 - rul) / 50)  # Risk increases as RUL decreases below 50
        risk_factors['rul_risk'] = rul_risk
        
        # Route risk
        route_risk = 0.1  # Base route risk
        if flight.route_requirements.range_requirement > 5000:
            route_risk += 0.2  # Ultra-long range risk
        risk_factors['route_risk'] = route_risk
        
        # Weather risk
        weather_risk = self._assess_weather_risk(flight)
        risk_factors['weather_risk'] = weather_risk
        
        # Calculate overall risk
        overall_risk = (health_risk * 0.4 + rul_risk * 0.3 + 
                       route_risk * 0.2 + weather_risk * 0.1)
        
        risk_level = 'LOW' if overall_risk < 0.3 else 'MEDIUM' if overall_risk < 0.6 else 'HIGH'
        
        return {
            'overall_risk': overall_risk,
            'risk_level': risk_level,
            'risk_factors': risk_factors,
            'mitigation_actions': self._generate_risk_mitigation_actions(risk_factors)
        }
    
    def _get_backup_engines(self, engine_scores: Dict, exclude: List[str] = None, top_n: int = 2) -> List[Dict]:
        """Get backup engine options"""
        if exclude is None:
            exclude = []
        
        # Filter out excluded engines and sort by score
        filtered_scores = {k: v for k, v in engine_scores.items() if k not in exclude}
        sorted_engines = sorted(filtered_scores.items(), key=lambda x: x[1], reverse=True)
        
        backup_engines = []
        for engine_id, score in sorted_engines[:top_n]:
            backup_engines.append({
                'engine_id': engine_id,
                'score': score,
                'availability': 'available' if score > 0.5 else 'limited'
            })
        
        return backup_engines
    
    def plan_adaptive_routes(self) -> Dict:
        """
        Algorithm 5.2: Adaptive Route Planning with Engine Health Consideration
        Plan and adapt routes based on engine health
        """
        active_flights = self._get_active_flights()
        route_adaptations = []
        
        for flight in active_flights:
            if not flight.assigned_engine:
                continue
            
            engine = self.engines[flight.assigned_engine]
            engine_health = self._get_engine_health(engine)
            
            # Assess if route adaptation is needed
            adaptation_triggers = self._assess_adaptation_triggers(flight, engine_health)
            
            if any(adaptation_triggers.values()):
                # Generate alternative route options
                alternative_routes = self._generate_alternative_routes(flight)
                
                if alternative_routes:
                    # Evaluate routes based on engine health considerations
                    route_evaluations = self._evaluate_alternative_routes(
                        alternative_routes, flight, engine_health
                    )
                    
                    # Select optimal route
                    optimal_route = self._select_optimal_route(route_evaluations, flight.current_route)
                    
                    if optimal_route:
                        route_change_plan = self._create_route_change_plan(
                            flight, optimal_route, adaptation_triggers
                        )
                        route_adaptations.append(route_change_plan)
        
        return {
            'route_adaptations': route_adaptations,
            'adaptation_summary': self._generate_adaptation_summary(route_adaptations)
        }
    
    def _get_active_flights(self) -> List[Flight]:
        """Get currently active flights"""
        current_time = datetime.now()
        active_flights = []
        
        for flight in self.flights.values():
            if (flight.scheduled_departure <= current_time <= flight.scheduled_arrival):
                active_flights.append(flight)
        
        return active_flights
    
    def _get_engine_health(self, engine: Engine) -> Dict:
        """Get detailed engine health information"""
        return {
            'health_status': engine.health_status,
            'rul_prediction': engine.rul_prediction,
            'efficiency_rating': engine.efficiency_rating,
            'operational_restrictions': engine.operational_restrictions
        }
    
    def _assess_adaptation_triggers(self, flight: Flight, engine_health: Dict) -> Dict:
        """Assess triggers for route adaptation"""
        health_threshold = 30  # RUL threshold for health degradation
        
        triggers = {
            'health_degradation': (
                engine_health['rul_prediction'].get('predicted_rul', 100) < health_threshold
            ),
            'maintenance_proximity': self._is_approaching_maintenance_window(flight.assigned_engine),
            'performance_anomaly': self._detect_inflight_anomaly(flight.assigned_engine),
            'weather_conditions': self._assess_weather_impact_on_engine(flight, engine_health)
        }
        
        return triggers
    
    def _generate_alternative_routes(self, flight: Flight) -> List[List[RouteSegment]]:
        """Generate alternative route options"""
        # Simplified route generation - would use actual route planning algorithms
        alternative_routes = []
        
    def _generate_alternative_routes(self, flight: Flight) -> List[List[RouteSegment]]:
        """Generate alternative route options"""
        # Simplified route generation - would use actual route planning algorithms
        alternative_routes = []
        
        # Direct route (baseline)
        direct_route = self._create_direct_route(flight.origin, flight.destination)
        alternative_routes.append(direct_route)
        
        # Weather-avoiding route
        weather_route = self._create_weather_avoiding_route(flight.origin, flight.destination)
        alternative_routes.append(weather_route)
        
        # Fuel-efficient route
        efficient_route = self._create_fuel_efficient_route(flight.origin, flight.destination)
        alternative_routes.append(efficient_route)
        
        return alternative_routes
    
    def _create_direct_route(self, origin: str, destination: str) -> List[RouteSegment]:
        """Create direct route between origin and destination"""
        # Simplified - would use actual airport coordinates and routing
        return [
            RouteSegment(
                start_point=(40.6, -74.0),  # Example coordinates
                end_point=(34.0, -118.2),
                distance=2500,
                altitude=35000,
                weather_conditions=WeatherCondition.CLEAR,
                air_traffic_density=0.6,
                fuel_consumption_factor=1.0
            )
        ]
    
    def _create_weather_avoiding_route(self, origin: str, destination: str) -> List[RouteSegment]:
        """Create route that avoids adverse weather"""
        return [
            RouteSegment(
                start_point=(40.6, -74.0),
                end_point=(39.0, -94.0),  # Intermediate waypoint
                distance=1200,
                altitude=37000,
                weather_conditions=WeatherCondition.CLEAR,
                air_traffic_density=0.4,
                fuel_consumption_factor=1.05
            ),
            RouteSegment(
                start_point=(39.0, -94.0),
                end_point=(34.0, -118.2),
                distance=1400,
                altitude=35000,
                weather_conditions=WeatherCondition.CLEAR,
                air_traffic_density=0.5,
                fuel_consumption_factor=1.02
            )
        ]
    
    def _create_fuel_efficient_route(self, origin: str, destination: str) -> List[RouteSegment]:
        """Create fuel-efficient route"""
        return [
            RouteSegment(
                start_point=(40.6, -74.0),
                end_point=(34.0, -118.2),
                distance=2450,  # Slightly shorter
                altitude=39000,  # Higher altitude for efficiency
                weather_conditions=WeatherCondition.CLEAR,
                air_traffic_density=0.3,
                fuel_consumption_factor=0.92
            )
        ]
    
    def _evaluate_alternative_routes(self, routes: List[List[RouteSegment]], 
                                   flight: Flight, engine_health: Dict) -> Dict:
        """Evaluate routes based on engine health considerations"""
        route_evaluations = {}
        
        for i, route in enumerate(routes):
            route_id = f"route_{i}"
            
            evaluation = {
                'engine_stress_level': self._calculate_route_stress_impact(route, engine_health),
                'fuel_efficiency': self._calculate_route_fuel_efficiency(route, engine_health),
                'maintenance_impact': self._assess_route_maintenance_impact(route, engine_health),
                'safety_margin': self._calculate_route_safety_margin(route, engine_health),
                'operational_cost': self._calculate_route_operational_cost(route, flight)
            }
            
            # Multi-objective optimization score
            route_score = self._calculate_route_optimization_score(evaluation)
            route_evaluations[route_id] = {
                'route': route,
                'evaluation': evaluation,
                'score': route_score
            }
        
        return route_evaluations
    
    def _calculate_route_stress_impact(self, route: List[RouteSegment], engine_health: Dict) -> float:
        """Calculate stress impact of route on engine"""
        total_stress = 0.0
        
        for segment in route:
            # Altitude stress
            altitude_stress = max(0, (segment.altitude - 35000) / 10000 * 0.1)
            
            # Weather stress
            weather_stress_map = {
                WeatherCondition.CLEAR: 0.0,
                WeatherCondition.CLOUDS: 0.05,
                WeatherCondition.RAIN: 0.15,
                WeatherCondition.STORM: 0.4,
                WeatherCondition.SNOW: 0.2,
                WeatherCondition.FOG: 0.1
            }
            weather_stress = weather_stress_map.get(segment.weather_conditions, 0.1)
            
            # Traffic stress (more maneuvering)
            traffic_stress = segment.air_traffic_density * 0.1
            
            segment_stress = altitude_stress + weather_stress + traffic_stress
            total_stress += segment_stress * (segment.distance / 1000)  # Weight by distance
        
        # Adjust for engine health
        health_multiplier = 1.0
        if engine_health['health_status'] == 'WARNING':
            health_multiplier = 1.3
        elif engine_health['health_status'] == 'CRITICAL':
            health_multiplier = 1.8
        
        return total_stress * health_multiplier
    
    def _calculate_route_fuel_efficiency(self, route: List[RouteSegment], engine_health: Dict) -> float:
        """Calculate fuel efficiency of route"""
        total_fuel_factor = 0.0
        total_distance = 0.0
        
        for segment in route:
            total_fuel_factor += segment.fuel_consumption_factor * segment.distance
            total_distance += segment.distance
        
        base_efficiency = total_fuel_factor / total_distance if total_distance > 0 else 1.0
        
        # Adjust for engine efficiency
        engine_efficiency = engine_health.get('efficiency_rating', 0.9)
        
        return base_efficiency * engine_efficiency
    
    def _assess_route_maintenance_impact(self, route: List[RouteSegment], engine_health: Dict) -> float:
        """Assess impact of route on maintenance needs"""
        stress_impact = self._calculate_route_stress_impact(route, engine_health)
        rul_remaining = engine_health['rul_prediction'].get('predicted_rul', 100)
        
        # Higher stress routes consume more RUL
        maintenance_impact = stress_impact * (100 - rul_remaining) / 100
        
        return maintenance_impact
    
    def _calculate_route_safety_margin(self, route: List[RouteSegment], engine_health: Dict) -> float:
        """Calculate safety margin for route"""
        base_safety = 0.9
        
        # Reduce safety margin for adverse weather
        weather_penalty = 0.0
        for segment in route:
            if segment.weather_conditions in [WeatherCondition.STORM, WeatherCondition.SNOW]:
                weather_penalty += 0.1
        
        # Reduce safety margin for poor engine health
        health_penalty = 0.0
        if engine_health['health_status'] == 'WARNING':
            health_penalty = 0.15
        elif engine_health['health_status'] == 'CRITICAL':
            health_penalty = 0.4
        
        safety_margin = base_safety - weather_penalty - health_penalty
        return max(0.1, safety_margin)
    
    def _calculate_route_operational_cost(self, route: List[RouteSegment], flight: Flight) -> float:
        """Calculate operational cost of route"""
        base_cost_per_mile = 2.5  # dollars
        
        total_distance = sum(segment.distance for segment in route)
        fuel_cost = total_distance * base_cost_per_mile
        
        # Weather delays cost
        weather_delay_cost = 0.0
        for segment in route:
            if segment.weather_conditions in [WeatherCondition.STORM, WeatherCondition.FOG]:
                weather_delay_cost += 500  # Delay cost
        
        # Air traffic delay cost
        traffic_delay_cost = sum(segment.air_traffic_density * 200 for segment in route)
        
        total_cost = fuel_cost + weather_delay_cost + traffic_delay_cost
        return total_cost
    
    def _calculate_route_optimization_score(self, evaluation: Dict) -> float:
        """Calculate multi-objective optimization score"""
        # Normalize metrics (lower is better for most)
        stress_score = 1.0 - min(1.0, evaluation['engine_stress_level'])
        efficiency_score = evaluation['fuel_efficiency']
        maintenance_score = 1.0 - min(1.0, evaluation['maintenance_impact'])
        safety_score = evaluation['safety_margin']
        cost_score = 1.0 - min(1.0, evaluation['operational_cost'] / 10000)  # Normalize cost
        
        # Weighted combination
        total_score = (
            stress_score * 0.25 +
            efficiency_score * 0.20 +
            maintenance_score * 0.20 +
            safety_score * 0.25 +
            cost_score * 0.10
        )
        
        return total_score
    
    def _select_optimal_route(self, route_evaluations: Dict, current_route: List[RouteSegment]) -> Optional[List[RouteSegment]]:
        """Select optimal route from evaluations"""
        if not route_evaluations:
            return None
        
        # Find route with highest score
        best_route_id = max(route_evaluations.keys(), 
                           key=lambda x: route_evaluations[x]['score'])
        
        best_route_data = route_evaluations[best_route_id]
        
        # Only change route if improvement is significant
        if current_route:
            current_score = self._calculate_current_route_score(current_route)
            if best_route_data['score'] - current_score < 0.1:  # 10% improvement threshold
                return None
        
        return best_route_data['route']
    
    def _calculate_current_route_score(self, current_route: List[RouteSegment]) -> float:
        """Calculate score for current route"""
        # Simplified calculation for current route
        return 0.7  # Default score
    
    def _create_route_change_plan(self, flight: Flight, optimal_route: List[RouteSegment], 
                                triggers: Dict) -> Dict:
        """Create route change implementation plan"""
        primary_trigger = max(triggers.keys(), key=lambda x: triggers[x])
        
        return {
            'flight_id': flight.id,
            'current_route': flight.current_route,
            'proposed_route': optimal_route,
            'change_reason': primary_trigger,
            'expected_benefits': self._calculate_route_change_benefits(optimal_route, flight.current_route),
            'implementation_plan': self._generate_implementation_plan(flight, optimal_route),
            'approval_required': True,
            'estimated_cost_impact': self._estimate_cost_impact(optimal_route, flight.current_route)
        }
    
    def _calculate_route_change_benefits(self, new_route: List[RouteSegment], 
                                       current_route: List[RouteSegment]) -> Dict:
        """Calculate benefits of route change"""
        if not current_route:
            return {'fuel_savings': 0, 'time_savings': 0, 'safety_improvement': 0}
        
        # Simplified benefit calculation
        return {
            'fuel_savings_percent': 2.5,
            'time_savings_minutes': 15,
            'safety_improvement': 0.1,
            'cost_savings': 1200
        }
    
    def _generate_implementation_plan(self, flight: Flight, new_route: List[RouteSegment]) -> Dict:
        """Generate route change implementation plan"""
        return {
            'notification_requirements': ['air_traffic_control', 'operations_center', 'flight_crew'],
            'approval_time_required': 10,  # minutes
            'implementation_steps': [
                'Request ATC clearance for route change',
                'Update flight management system',
                'Brief flight crew on changes',
                'Monitor implementation'
            ],
            'rollback_plan': 'Revert to original route if issues arise'
        }
    
    def _estimate_cost_impact(self, new_route: List[RouteSegment], 
                            current_route: List[RouteSegment]) -> Dict:
        """Estimate cost impact of route change"""
        return {
            'fuel_cost_change': -150,  # Negative means savings
            'time_cost_change': -75,
            'operational_cost_change': 25,  # Administrative costs
            'net_cost_impact': -200  # Net savings
        }
    
    # Helper methods for trigger assessment
    def _is_approaching_maintenance_window(self, engine_id: str) -> bool:
        """Check if engine is approaching maintenance window"""
        engine = self.engines.get(engine_id)
        if not engine or not engine.maintenance_window:
            return False
        
        time_to_maintenance = (engine.maintenance_window[0] - datetime.now()).total_seconds() / 3600
        return time_to_maintenance < 48  # 48 hours
    
    def _detect_inflight_anomaly(self, engine_id: str) -> bool:
        """Detect in-flight performance anomalies"""
        # Simplified anomaly detection
        engine = self.engines.get(engine_id)
        if not engine:
            return False
        
        # Check for efficiency degradation
        return engine.efficiency_rating < 0.8
    
    def _assess_weather_impact_on_engine(self, flight: Flight, engine_health: Dict) -> bool:
        """Assess weather impact on engine health"""
        # Check current weather along route
        current_weather = self.weather_service.get_route_weather(flight.origin, flight.destination)
        
        # Engines with health issues are more susceptible to weather
        if engine_health['health_status'] in ['WARNING', 'CRITICAL']:
            adverse_conditions = ['STORM', 'SEVERE_TURBULENCE', 'ICING']
            return any(condition in current_weather for condition in adverse_conditions)
        
        return False
    
    # Risk assessment helpers
    def _assess_weather_risk(self, flight: Flight) -> float:
        """Assess weather-related risk for flight"""
        weather_conditions = self.weather_service.get_route_weather(flight.origin, flight.destination)
        
        risk_map = {
            'CLEAR': 0.05,
            'CLOUDS': 0.1,
            'RAIN': 0.2,
            'STORM': 0.6,
            'SNOW': 0.4,
            'FOG': 0.3
        }
        
        max_risk = max(risk_map.get(condition, 0.1) for condition in weather_conditions)
        return max_risk
    
    def _generate_risk_mitigation_actions(self, risk_factors: Dict) -> List[str]:
        """Generate risk mitigation actions"""
        actions = []
        
        if risk_factors.get('health_risk', 0) > 0.5:
            actions.append("Conduct pre-flight engine inspection")
            actions.append("Have maintenance crew on standby")
        
        if risk_factors.get('weather_risk', 0) > 0.4:
            actions.append("Monitor weather conditions closely")
            actions.append("Prepare alternate airports")
        
        if risk_factors.get('rul_risk', 0) > 0.3:
            actions.append("Consider engine replacement after flight")
            actions.append("Reduce flight stress where possible")
        
        return actions
    
    # Validation and summary methods
    def _validate_fleet_assignments(self, assignments: List[Dict]) -> List[Dict]:
        """Validate fleet-wide engine assignments"""
        validated = []
        used_engines = set()
        
        for assignment in assignments:
            engine_id = assignment['assigned_engine']
            
            # Check for double assignments
            if engine_id in used_engines:
                # Find alternative engine
                backup_engines = assignment['backup_engines']
                for backup in backup_engines:
                    if backup['engine_id'] not in used_engines:
                        assignment['assigned_engine'] = backup['engine_id']
                        assignment['assignment_score'] = backup['score']
                        break
                else:
                    # No backup available, flag for manual resolution
                    assignment['validation_issue'] = 'No available backup engine'
            
            used_engines.add(assignment['assigned_engine'])
            validated.append(assignment)
        
        return validated
    
    def _generate_optimization_summary(self, assignments: List[Dict]) -> Dict:
        """Generate optimization summary"""
        total_flights = len(assignments)
        avg_score = np.mean([a['assignment_score'] for a in assignments]) if assignments else 0
        
        risk_distribution = {}
        for assignment in assignments:
            risk_level = assignment['risk_assessment']['risk_level']
            risk_distribution[risk_level] = risk_distribution.get(risk_level, 0) + 1
        
        return {
            'total_flights_optimized': total_flights,
            'average_optimization_score': avg_score,
            'risk_distribution': risk_distribution,
            'validation_issues': sum(1 for a in assignments if 'validation_issue' in a)
        }
    
    def _generate_adaptation_summary(self, adaptations: List[Dict]) -> Dict:
        """Generate route adaptation summary"""
        total_adaptations = len(adaptations)
        
        if not adaptations:
            return {'total_adaptations': 0, 'benefits': {}}
        
        total_fuel_savings = sum(a['expected_benefits']['fuel_savings_percent'] for a in adaptations)
        total_time_savings = sum(a['expected_benefits']['time_savings_minutes'] for a in adaptations)
        total_cost_savings = sum(a['expected_benefits']['cost_savings'] for a in adaptations)
        
        return {
            'total_adaptations': total_adaptations,
            'benefits': {
                'total_fuel_savings_percent': total_fuel_savings,
                'total_time_savings_minutes': total_time_savings,
                'total_cost_savings': total_cost_savings
            },
            'adaptation_triggers': self._analyze_adaptation_triggers(adaptations)
        }
    
    def _analyze_adaptation_triggers(self, adaptations: List[Dict]) -> Dict:
        """Analyze what triggered route adaptations"""
        triggers = {}
        for adaptation in adaptations:
            reason = adaptation['change_reason']
            triggers[reason] = triggers.get(reason, 0) + 1
        return triggers
    
    # Helper methods for route utilities
    def _is_noise_sensitive_route(self, flight: Flight) -> bool:
        """Check if route involves noise-sensitive airports"""
        # Simplified check - would use actual airport data
        noise_sensitive_airports = ['JFK', 'LGA', 'BUR', 'SNA']
        return flight.origin in noise_sensitive_airports or flight.destination in noise_sensitive_airports
    
    def _has_adverse_weather(self, flight: Flight) -> bool:
        """Check for adverse weather conditions"""
        weather = self.weather_service.get_route_weather(flight.origin, flight.destination)
        adverse_conditions = ['STORM', 'SNOW', 'FOG']
        return any(condition in weather for condition in adverse_conditions)


# Supporting service classes
class WeatherService:
    def get_route_weather(self, origin: str, destination: str) -> List[str]:
        """Get weather conditions along route"""
        # Simplified weather service
        conditions = ['CLEAR', 'CLOUDS', 'RAIN', 'STORM']
        return [np.random.choice(conditions) for _ in range(3)]


class AirTrafficService:
    def get_traffic_density(self, route: List[RouteSegment]) -> Dict:
        """Get air traffic density along route"""
        return {'average_density': 0.6, 'peak_density': 0.8}


# Main flight optimization manager
class FlightOptimizationManager:
    def __init__(self):
        self.flight_optimizer = FlightOptimizer()
        self.logger = logging.getLogger(__name__)
    
    def run_optimization_cycle(self) -> Dict:
        """Run complete flight optimization cycle"""
        try:
            # Optimize flight operations
            optimization_results = self.flight_optimizer.optimize_flight_operations()
            
            # Plan adaptive routes
            route_results = self.flight_optimizer.plan_adaptive_routes()
            
            # Combine results
            complete_results = {
                'timestamp': datetime.now(),
                'flight_optimization': optimization_results,
                'route_adaptation': route_results,
                'system_status': self._get_system_status()
            }
            
            self.logger.info("Flight optimization cycle completed successfully")
            return complete_results
            
        except Exception as e:
            self.logger.error(f"Flight optimization cycle failed: {str(e)}")
            return {'error': str(e), 'timestamp': datetime.now()}
    
    def _get_system_status(self) -> Dict:
        """Get flight optimization system status"""
        return {
            'registered_engines': len(self.flight_optimizer.engines),
            'registered_flights': len(self.flight_optimizer.flights),
            'system_health': 'operational'
        }