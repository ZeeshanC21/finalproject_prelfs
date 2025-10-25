"""
Scenario Loader - Pre-configured scenarios for research demonstrations
Provides realistic test cases showing different aspects of the system
"""

import numpy as np
from typing import Dict, List
from dataclasses import dataclass
from dashboard.data.real_data_flight_simulator import FlightSimulator, FlightMode, EngineState

@dataclass
class Scenario:
    """Definition of a research scenario"""
    name: str
    description: str
    dataset: str
    num_engines: int
    initial_conditions: List[Dict]
    simulation_steps: List[Dict]
    expected_outcomes: Dict

class ScenarioLoader:
    """
    Loads and executes pre-configured scenarios for demonstrations
    """
    
    def __init__(self):
        self.scenarios = self._initialize_scenarios()
    
    def _initialize_scenarios(self) -> Dict[str, Scenario]:
        """Initialize all pre-configured scenarios"""
        scenarios = {}
        
        # Scenario 1: Normal Fleet Operations
        scenarios['normal_operations'] = Scenario(
            name="Normal Fleet Operations",
            description="Standard flight operations with gradual degradation. Demonstrates baseline system performance.",
            dataset="FD001",
            num_engines=5,
            initial_conditions=[
                {'engine_id': 1, 'initial_rul': 120, 'role': 'primary'},
                {'engine_id': 2, 'initial_rul': 100, 'role': 'primary'},
                {'engine_id': 3, 'initial_rul': 85, 'role': 'backup'},
                {'engine_id': 4, 'initial_rul': 70, 'role': 'maintenance_soon'},
                {'engine_id': 5, 'initial_rul': 130, 'role': 'new_engine'}
            ],
            simulation_steps=[
                {'cycles': 20, 'mode': FlightMode.NORMAL, 'engines': [1, 2, 3]},
                {'cycles': 10, 'mode': FlightMode.IDLE, 'engines': [4, 5]}
            ],
            expected_outcomes={
                'maintenance_required': [4],
                'alerts_expected': True,
                'avg_rul_change': -10
            }
        )
        
        # Scenario 2: Emergency Response
        scenarios['emergency_response'] = Scenario(
            name="Emergency Response Scenario",
            description="Demonstrates system response to emergency conditions and rapid degradation.",
            dataset="FD001",
            num_engines=3,
            initial_conditions=[
                {'engine_id': 1, 'initial_rul': 90, 'role': 'emergency_aircraft'},
                {'engine_id': 2, 'initial_rul': 110, 'role': 'backup'},
                {'engine_id': 3, 'initial_rul': 100, 'role': 'backup'}
            ],
            simulation_steps=[
                {'cycles': 5, 'mode': FlightMode.EMERGENCY, 'engines': [1]},
                {'cycles': 3, 'mode': FlightMode.HIGH_STRESS, 'engines': [1]},
                {'cycles': 10, 'mode': FlightMode.NORMAL, 'engines': [2, 3]}
            ],
            expected_outcomes={
                'critical_engines': [1],
                'rapid_degradation': True,
                'emergency_maintenance': True
            }
        )
        
        # Scenario 3: Multi-Condition Operations (FD002)
        scenarios['multi_condition'] = Scenario(
            name="Multi-Condition Operations",
            description="Complex scenario with multiple operating conditions (FD002). Tests model performance across varying conditions.",
            dataset="FD002",
            num_engines=6,
            initial_conditions=[
                {'engine_id': i, 'initial_rul': np.random.randint(70, 120), 'role': 'active'}
                for i in range(1, 7)
            ],
            simulation_steps=[
                {'cycles': 15, 'mode': FlightMode.NORMAL, 'engines': list(range(1, 7))},
                {'cycles': 5, 'mode': FlightMode.HIGH_STRESS, 'engines': [1, 3, 5]}
            ],
            expected_outcomes={
                'variable_degradation': True,
                'model_performance_test': True
            }
        )
        
        # Scenario 4: Multi-Fault Scenario (FD003)
        scenarios['multi_fault'] = Scenario(
            name="Multi-Fault Detection",
            description="Tests system ability to detect and predict RUL with multiple fault types (HPC + Fan degradation).",
            dataset="FD003",
            num_engines=4,
            initial_conditions=[
                {'engine_id': 1, 'initial_rul': 100, 'role': 'hpc_fault_expected'},
                {'engine_id': 2, 'initial_rul': 95, 'role': 'fan_fault_expected'},
                {'engine_id': 3, 'initial_rul': 110, 'role': 'dual_fault_expected'},
                {'engine_id': 4, 'initial_rul': 120, 'role': 'healthy_baseline'}
            ],
            simulation_steps=[
                {'cycles': 25, 'mode': FlightMode.NORMAL, 'engines': [1, 2, 3, 4]},
                {'cycles': 10, 'mode': FlightMode.HIGH_STRESS, 'engines': [1, 2, 3]}
            ],
            expected_outcomes={
                'fault_detection': True,
                'multiple_fault_types': True,
                'anomaly_alerts': True
            }
        )
        
        # Scenario 5: Maintenance Optimization
        scenarios['maintenance_optimization'] = Scenario(
            name="Predictive Maintenance Optimization",
            description="Demonstrates optimal maintenance scheduling and RUL recovery.",
            dataset="FD001",
            num_engines=6,
            initial_conditions=[
                {'engine_id': 1, 'initial_rul': 25, 'role': 'needs_immediate_maintenance'},
                {'engine_id': 2, 'initial_rul': 45, 'role': 'maintenance_window'},
                {'engine_id': 3, 'initial_rul': 75, 'role': 'scheduled_maintenance'},
                {'engine_id': 4, 'initial_rul': 100, 'role': 'healthy'},
                {'engine_id': 5, 'initial_rul': 110, 'role': 'healthy'},
                {'engine_id': 6, 'initial_rul': 120, 'role': 'healthy'}
            ],
            simulation_steps=[
                {'cycles': 10, 'mode': FlightMode.NORMAL, 'engines': [4, 5, 6]},
                {'maintenance': True, 'engines': [1, 2], 'recovery': 30},
                {'cycles': 15, 'mode': FlightMode.NORMAL, 'engines': [1, 2, 3, 4, 5, 6]}
            ],
            expected_outcomes={
                'maintenance_effectiveness': True,
                'rul_recovery': [1, 2],
                'optimal_scheduling': True
            }
        )
        
        # Scenario 6: Model Ensemble Comparison
        scenarios['model_comparison'] = Scenario(
            name="Model Ensemble Performance",
            description="Comprehensive test of all 4 deep learning models. Shows ensemble prediction advantages.",
            dataset="FD001",
            num_engines=4,
            initial_conditions=[
                {'engine_id': 1, 'initial_rul': 50, 'role': 'critical_zone'},
                {'engine_id': 2, 'initial_rul': 80, 'role': 'warning_zone'},
                {'engine_id': 3, 'initial_rul': 110, 'role': 'healthy_zone'},
                {'engine_id': 4, 'initial_rul': 90, 'role': 'transition_zone'}
            ],
            simulation_steps=[
                {'cycles': 5, 'mode': FlightMode.NORMAL, 'engines': [1, 2, 3, 4]},
                {'prediction_checkpoint': True, 'all_models': True}
            ],
            expected_outcomes={
                'model_agreement_analysis': True,
                'ensemble_superiority': True,
                'individual_model_strengths': True
            }
        )
        
        # Scenario 7: Fleet Scale-up (FD004 - Most Complex)
        scenarios['fleet_scaleup'] = Scenario(
            name="Large Fleet Management",
            description="Large-scale fleet with complex conditions and multiple faults (FD004). Tests system scalability.",
            dataset="FD004",
            num_engines=10,
            initial_conditions=[
                {'engine_id': i, 'initial_rul': np.random.randint(60, 130), 'role': 'active'}
                for i in range(1, 11)
            ],
            simulation_steps=[
                {'cycles': 20, 'mode': FlightMode.NORMAL, 'engines': list(range(1, 11))},
                {'cycles': 5, 'mode': FlightMode.HIGH_STRESS, 'engines': [1, 3, 5, 7, 9]}
            ],
            expected_outcomes={
                'scalability_test': True,
                'fleet_wide_analytics': True,
                'distributed_predictions': True
            }
        )
        
        # Scenario 8: Cost-Benefit Analysis
        scenarios['cost_benefit'] = Scenario(
            name="Cost-Benefit Analysis",
            description="Demonstrates cost savings through predictive maintenance vs reactive maintenance.",
            dataset="FD001",
            num_engines=4,
            initial_conditions=[
                {'engine_id': 1, 'initial_rul': 35, 'role': 'predictive_maintenance_candidate'},
                {'engine_id': 2, 'initial_rul': 30, 'role': 'reactive_maintenance_simulation'},
                {'engine_id': 3, 'initial_rul': 100, 'role': 'healthy_baseline'},
                {'engine_id': 4, 'initial_rul': 100, 'role': 'healthy_baseline'}
            ],
            simulation_steps=[
                {'cycles': 15, 'mode': FlightMode.NORMAL, 'engines': [1, 2, 3, 4]},
                {'maintenance': True, 'engines': [1], 'type': 'predictive'},
                {'cycles': 10, 'mode': FlightMode.NORMAL, 'engines': [1, 2, 3, 4]}
            ],
            expected_outcomes={
                'cost_comparison': True,
                'downtime_reduction': True,
                'roi_calculation': True
            }
        )
        
        return scenarios
    
    def get_scenario(self, scenario_name: str) -> Scenario:
        """Get a specific scenario by name"""
        if scenario_name not in self.scenarios:
            raise ValueError(f"Scenario '{scenario_name}' not found. Available: {list(self.scenarios.keys())}")
        return self.scenarios[scenario_name]
    
    def list_scenarios(self) -> List[Dict]:
        """List all available scenarios with descriptions"""
        return [
            {
                'name': scenario.name,
                'key': key,
                'description': scenario.description,
                'dataset': scenario.dataset,
                'num_engines': scenario.num_engines
            }
            for key, scenario in self.scenarios.items()
        ]
    
    def execute_scenario(self, scenario_name: str, simulator: FlightSimulator) -> Dict:
        """
        Execute a complete scenario and return results
        """
        scenario = self.get_scenario(scenario_name)
        results = {
            'scenario_name': scenario.name,
            'dataset': scenario.dataset,
            'engines': {},
            'events': [],
            'metrics': {}
        }
        
        # Initialize engines
        engines = {}
        for init_cond in scenario.initial_conditions:
            engine_id = init_cond['engine_id']
            initial_rul = init_cond['initial_rul']
            
            engine = simulator.initialize_engine(engine_id, initial_rul)
            engines[engine_id] = engine
            
            results['events'].append({
                'step': 0,
                'event': 'engine_initialized',
                'engine_id': engine_id,
                'initial_rul': initial_rul,
                'role': init_cond['role']
            })
        
        results['engines'] = {eid: simulator.get_engine_summary(e) for eid, e in engines.items()}
        
        # Execute simulation steps
        step_number = 1
        for step in scenario.simulation_steps:
            if 'cycles' in step:
                # Flight simulation step
                mode = step['mode']
                affected_engines = step['engines']
                num_cycles = step['cycles']
                
                for cycle in range(num_cycles):
                    for engine_id in affected_engines:
                        if engine_id in engines:
                            engines[engine_id] = simulator.simulate_flight_cycle(
                                engines[engine_id], mode
                            )
                
                results['events'].append({
                    'step': step_number,
                    'event': 'flight_cycles_completed',
                    'mode': mode.value,
                    'cycles': num_cycles,
                    'engines': affected_engines
                })
            
            elif 'maintenance' in step and step['maintenance']:
                # Maintenance step
                affected_engines = step['engines']
                recovery = step.get('recovery', 30)
                
                for engine_id in affected_engines:
                    if engine_id in engines:
                        engines[engine_id] = simulator.apply_maintenance(
                            engines[engine_id], recovery
                        )
                
                results['events'].append({
                    'step': step_number,
                    'event': 'maintenance_applied',
                    'engines': affected_engines,
                    'recovery_amount': recovery
                })
            
            elif 'prediction_checkpoint' in step:
                # Prediction checkpoint
                results['events'].append({
                    'step': step_number,
                    'event': 'prediction_checkpoint',
                    'all_models': step.get('all_models', False)
                })
            
            step_number += 1
        
        # Final engine states
        results['final_states'] = {
            eid: simulator.get_engine_summary(e) for eid, e in engines.items()
        }
        
        # Calculate scenario metrics
        initial_avg_rul = np.mean([e['current_rul'] for e in results['engines'].values()])
        final_avg_rul = np.mean([e['current_rul'] for e in results['final_states'].values()])
        
        results['metrics'] = {
            'initial_avg_rul': round(initial_avg_rul, 2),
            'final_avg_rul': round(final_avg_rul, 2),
            'avg_rul_change': round(final_avg_rul - initial_avg_rul, 2),
            'total_cycles_simulated': sum(step.get('cycles', 0) for step in scenario.simulation_steps),
            'maintenance_events': sum(1 for step in scenario.simulation_steps if 'maintenance' in step),
            'engines_critical': sum(1 for e in results['final_states'].values() if e['health_status'] == 'Critical'),
            'engines_warning': sum(1 for e in results['final_states'].values() if e['health_status'] == 'Warning'),
            'engines_healthy': sum(1 for e in results['final_states'].values() if e['health_status'] == 'Healthy')
        }
        
        return results
    
    def get_scenario_recommendations(self, use_case: str) -> List[str]:
        """Recommend scenarios based on use case"""
        recommendations = {
            'demonstration': ['normal_operations', 'model_comparison'],
            'research': ['multi_fault', 'model_comparison', 'fleet_scaleup'],
            'validation': ['normal_operations', 'emergency_response', 'maintenance_optimization'],
            'performance': ['model_comparison', 'fleet_scaleup'],
            'cost_analysis': ['cost_benefit', 'maintenance_optimization']
        }
        
        return recommendations.get(use_case.lower(), ['normal_operations'])


# Example usage
if __name__ == "__main__":
    print("=== Scenario Loader Test ===\n")
    
    loader = ScenarioLoader()
    
    # List all scenarios
    print("Available Scenarios:")
    for scenario_info in loader.list_scenarios():
        print(f"\n  {scenario_info['key']}: {scenario_info['name']}")
        print(f"    Dataset: {scenario_info['dataset']}, Engines: {scenario_info['num_engines']}")
        print(f"    {scenario_info['description']}")
    
    # Get recommendations
    print("\n\nRecommended for Research:")
    research_scenarios = loader.get_scenario_recommendations('research')
    print(f"  {', '.join(research_scenarios)}")
    
    # Execute a scenario
    print("\n\nExecuting 'normal_operations' scenario...")
    simulator = FlightSimulator("FD001")
    results = loader.execute_scenario('normal_operations', simulator)
    
    print(f"\nScenario Results:")
    print(f"  Total Cycles: {results['metrics']['total_cycles_simulated']}")
    print(f"  RUL Change: {results['metrics']['avg_rul_change']:.2f}")
    print(f"  Final Status - Critical: {results['metrics']['engines_critical']}, Warning: {results['metrics']['engines_warning']}, Healthy: {results['metrics']['engines_healthy']}")