"""
Algorithm 7: System Performance Analytics and Continuous Improvement
Implementation of comprehensive performance monitoring and optimization
"""

import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
from dataclasses import dataclass, asdict
from collections import defaultdict, deque
import statistics
import threading
import time

@dataclass
class PerformanceMetric:
    name: str
    value: float
    unit: str
    timestamp: datetime
    category: str
    target_value: float = None
    threshold_warning: float = None
    threshold_critical: float = None

@dataclass
class TrendAnalysis:
    metric_name: str
    trend_direction: str  # 'improving', 'stable', 'degrading'
    trend_strength: float  # 0.0 to 1.0
    confidence_level: float
    projected_value: float
    time_horizon_days: int

@dataclass
class ImprovementOpportunity:
    area: str
    current_performance: float
    potential_improvement: float
    impact_score: float
    implementation_complexity: str  # 'low', 'medium', 'high'
    estimated_cost: float
    expected_roi: float
    priority_score: float

class PerformanceAnalytics:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.metrics_history = defaultdict(deque)
        self.performance_targets = self._initialize_performance_targets()
        self.baseline_metrics = {}
        self.analysis_active = True
        self.analysis_thread = None
        self.analysis_interval = 300  # 5 minutes
        
        # Performance categories
        self.metric_categories = {
            'prediction_accuracy': 'Model Performance',
            'maintenance_efficiency': 'Operations',
            'cost_optimization': 'Financial',
            'system_reliability': 'Technical',
            'user_satisfaction': 'User Experience'
        }
        
        # Start continuous monitoring
        self.start_performance_monitoring()
    
    def _initialize_performance_targets(self) -> Dict:
        """Initialize performance targets and thresholds"""
        return {
            'prediction_accuracy': {
                'target': 0.95,
                'warning_threshold': 0.90,
                'critical_threshold': 0.85,
                'unit': 'percentage'
            },
            'maintenance_efficiency': {
                'target': 0.92,
                'warning_threshold': 0.85,
                'critical_threshold': 0.75,
                'unit': 'percentage'
            },
            'cost_per_flight_hour': {
                'target': 200.0,
                'warning_threshold': 250.0,
                'critical_threshold': 300.0,
                'unit': 'dollars'
            },
            'system_availability': {
                'target': 0.999,
                'warning_threshold': 0.995,
                'critical_threshold': 0.990,
                'unit': 'percentage'
            },
            'alert_response_time': {
                'target': 2.0,
                'warning_threshold': 5.0,
                'critical_threshold': 10.0,
                'unit': 'minutes'
            },
            'fuel_efficiency': {
                'target': 0.95,
                'warning_threshold': 0.90,
                'critical_threshold': 0.85,
                'unit': 'percentage'
            }
        }
    
    def start_performance_monitoring(self):
        """Start continuous performance monitoring"""
        self.analysis_thread = threading.Thread(target=self._continuous_analysis)
        self.analysis_thread.daemon = True
        self.analysis_thread.start()
        self.logger.info("Performance monitoring started")
    
    def stop_performance_monitoring(self):
        """Stop performance monitoring"""
        self.analysis_active = False
        if self.analysis_thread and self.analysis_thread.is_alive():
            self.analysis_thread.join()
        self.logger.info("Performance monitoring stopped")
    
    def _continuous_analysis(self):
        """Continuous performance analysis loop"""
        while self.analysis_active:
            try:
                # Collect current metrics
                current_metrics = self._collect_current_metrics()
                
                # Store metrics in history
                self._store_metrics(current_metrics)
                
                # Perform analysis
                analysis_results = self._perform_periodic_analysis()
                
                # Check for alerts
                self._check_performance_alerts(current_metrics)
                
                # Log analysis summary
                self.logger.info(f"Performance analysis completed: {len(current_metrics)} metrics analyzed")
                
            except Exception as e:
                self.logger.error(f"Performance analysis error: {str(e)}")
            
            time.sleep(self.analysis_interval)
    
    def monitor_system_performance(self) -> Dict:
        """
        Algorithm 7.1: System Performance Analytics
        Main performance monitoring function
        """
        try:
            # Calculate performance metrics
            performance_metrics = self._calculate_performance_metrics()
            
            # Analyze trends
            performance_trends = self._analyze_performance_trends(performance_metrics)
            
            # Identify improvement opportunities
            improvement_opportunities = self._identify_improvement_areas(
                performance_metrics, performance_trends
            )
            
            # Generate performance report
            performance_report = {
                'timestamp': datetime.now(),
                'current_metrics': performance_metrics,
                'trends': performance_trends,
                'improvement_recommendations': improvement_opportunities,
                'system_health_score': self._calculate_system_health_score(performance_metrics),
                'performance_summary': self._generate_performance_summary(performance_metrics)
            }
            
            # Save report
            self._save_performance_report(performance_report)
            
            return performance_report
            
        except Exception as e:
            self.logger.error(f"Performance monitoring failed: {str(e)}")
            return {
                'error': str(e),
                'timestamp': datetime.now(),
                'status': 'failed'
            }
    
    def _calculate_performance_metrics(self) -> Dict[str, PerformanceMetric]:
        """Calculate current performance metrics"""
        metrics = {}
        
        # Prediction accuracy metrics
        prediction_accuracy = self._calculate_prediction_accuracy_metrics()
        metrics.update(prediction_accuracy)
        
        # Maintenance efficiency metrics
        maintenance_efficiency = self._calculate_maintenance_efficiency_metrics()
        metrics.update(maintenance_efficiency)
        
        # Cost optimization metrics
        cost_metrics = self._calculate_cost_optimization_metrics()
        metrics.update(cost_metrics)
        
        # System reliability metrics
        reliability_metrics = self._calculate_system_reliability_metrics()
        metrics.update(reliability_metrics)
        
        # User satisfaction metrics
        satisfaction_metrics = self._collect_user_satisfaction_metrics()
        metrics.update(satisfaction_metrics)
        
        return metrics
    
    def _calculate_prediction_accuracy_metrics(self) -> Dict[str, PerformanceMetric]:
        """Calculate prediction accuracy metrics"""
        # Simulated metrics - would be calculated from actual prediction results
        current_time = datetime.now()
        
        return {
            'rul_prediction_accuracy': PerformanceMetric(
                name='RUL Prediction Accuracy',
                value=0.912,
                unit='percentage',
                timestamp=current_time,
                category='Model Performance',
                target_value=0.95,
                threshold_warning=0.90,
                threshold_critical=0.85
            ),
            'model_confidence': PerformanceMetric(
                name='Average Model Confidence',
                value=0.887,
                unit='percentage',
                timestamp=current_time,
                category='Model Performance',
                target_value=0.90,
                threshold_warning=0.80,
                threshold_critical=0.70
            ),
            'prediction_drift': PerformanceMetric(
                name='Model Prediction Drift',
                value=0.045,
                unit='percentage',
                timestamp=current_time,
                category='Model Performance',
                target_value=0.02,
                threshold_warning=0.05,
                threshold_critical=0.10
            )
        }
    
    def _calculate_maintenance_efficiency_metrics(self) -> Dict[str, PerformanceMetric]:
        """Calculate maintenance efficiency metrics"""
        current_time = datetime.now()
        
        return {
            'maintenance_completion_rate': PerformanceMetric(
                name='Maintenance Completion Rate',
                value=0.943,
                unit='percentage',
                timestamp=current_time,
                category='Operations',
                target_value=0.95,
                threshold_warning=0.90,
                threshold_critical=0.85
            ),
            'preventive_vs_corrective_ratio': PerformanceMetric(
                name='Preventive vs Corrective Maintenance Ratio',
                value=0.825,
                unit='ratio',
                timestamp=current_time,
                category='Operations',
                target_value=0.85,
                threshold_warning=0.75,
                threshold_critical=0.65
            ),
            'maintenance_schedule_adherence': PerformanceMetric(
                name='Maintenance Schedule Adherence',
                value=0.891,
                unit='percentage',
                timestamp=current_time,
                category='Operations',
                target_value=0.92,
                threshold_warning=0.85,
                threshold_critical=0.75
            ),
            'resource_utilization': PerformanceMetric(
                name='Maintenance Resource Utilization',
                value=0.786,
                unit='percentage',
                timestamp=current_time,
                category='Operations',
                target_value=0.80,
                threshold_warning=0.70,
                threshold_critical=0.60
            )
        }
    
    def _calculate_cost_optimization_metrics(self) -> Dict[str, PerformanceMetric]:
        """Calculate cost optimization metrics"""
        current_time = datetime.now()
        
        return {
            'cost_per_flight_hour': PerformanceMetric(
                name='Cost Per Flight Hour',
                value=245.50,
                unit='dollars',
                timestamp=current_time,
                category='Financial',
                target_value=200.0,
                threshold_warning=250.0,
                threshold_critical=300.0
            ),
            'maintenance_cost_reduction': PerformanceMetric(
                name='Maintenance Cost Reduction',
                value=0.185,
                unit='percentage',
                timestamp=current_time,
                category='Financial',
                target_value=0.20,
                threshold_warning=0.15,
                threshold_critical=0.10
            ),
            'fuel_cost_optimization': PerformanceMetric(
                name='Fuel Cost Optimization',
                value=0.127,
                unit='percentage',
                timestamp=current_time,
                category='Financial',
                target_value=0.15,
                threshold_warning=0.10,
                threshold_critical=0.05
            ),
            'roi_predictive_maintenance': PerformanceMetric(
                name='ROI from Predictive Maintenance',
                value=0.234,
                unit='ratio',
                timestamp=current_time,
                category='Financial',
                target_value=0.25,
                threshold_warning=0.20,
                threshold_critical=0.15
            )
        }
    
    def _calculate_system_reliability_metrics(self) -> Dict[str, PerformanceMetric]:
        """Calculate system reliability metrics"""
        current_time = datetime.now()
        
        return {
            'system_uptime': PerformanceMetric(
                name='System Uptime',
                value=0.9987,
                unit='percentage',
                timestamp=current_time,
                category='Technical',
                target_value=0.999,
                threshold_warning=0.995,
                threshold_critical=0.990
            ),
            'data_quality_score': PerformanceMetric(
                name='Data Quality Score',
                value=0.923,
                unit='percentage',
                timestamp=current_time,
                category='Technical',
                target_value=0.95,
                threshold_warning=0.90,
                threshold_critical=0.85
            ),
            'alert_false_positive_rate': PerformanceMetric(
                name='Alert False Positive Rate',
                value=0.078,
                unit='percentage',
                timestamp=current_time,
                category='Technical',
                target_value=0.05,
                threshold_warning=0.10,
                threshold_critical=0.15
            ),
            'system_response_time': PerformanceMetric(
                name='Average System Response Time',
                value=1.23,
                unit='seconds',
                timestamp=current_time,
                category='Technical',
                target_value=1.0,
                threshold_warning=2.0,
                threshold_critical=3.0
            )
        }
    
    def _collect_user_satisfaction_metrics(self) -> Dict[str, PerformanceMetric]:
        """Collect user satisfaction metrics"""
        current_time = datetime.now()
        
        # Simulated user satisfaction data
        return {
            'user_satisfaction_score': PerformanceMetric(
                name='Overall User Satisfaction',
                value=0.847,
                unit='rating',
                timestamp=current_time,
                category='User Experience',
                target_value=0.90,
                threshold_warning=0.80,
                threshold_critical=0.70
            ),
            'dashboard_usability_score': PerformanceMetric(
                name='Dashboard Usability Score',
                value=0.892,
                unit='rating',
                timestamp=current_time,
                category='User Experience',
                target_value=0.90,
                threshold_warning=0.80,
                threshold_critical=0.70
            ),
            'alert_relevance_score': PerformanceMetric(
                name='Alert Relevance Score',
                value=0.813,
                unit='rating',
                timestamp=current_time,
                category='User Experience',
                target_value=0.85,
                threshold_warning=0.75,
                threshold_critical=0.65
            )
        }
    
    def _analyze_performance_trends(self, current_metrics: Dict[str, PerformanceMetric]) -> Dict[str, TrendAnalysis]:
        """Analyze performance trends over time"""
        trends = {}
        
        for metric_name, metric in current_metrics.items():
            # Get historical data for this metric
            historical_data = self._get_metric_history(metric_name, days=30)
            
            if len(historical_data) < 5:  # Need at least 5 data points
                continue
            
            # Calculate trend
            trend_analysis = self._calculate_trend(metric_name, historical_data, metric.value)
            trends[metric_name] = trend_analysis
        
        return trends
    
    def _get_metric_history(self, metric_name: str, days: int = 30) -> List[Tuple[datetime, float]]:
        """Get historical data for a metric"""
        cutoff_date = datetime.now() - timedelta(days=days)
        
        # Get from history deque
        if metric_name in self.metrics_history:
            history = list(self.metrics_history[metric_name])
            return [(record['timestamp'], record['value']) for record in history
                   if record['timestamp'] > cutoff_date]
        
        # Generate simulated historical data for demonstration
        history = []
        base_value = np.random.uniform(0.7, 0.95)
        for i in range(days):
            date = datetime.now() - timedelta(days=days-i)
            # Add some trend and noise
            trend_factor = 1 + (i * 0.001)  # Slight upward trend
            noise = np.random.normal(0, 0.02)
            value = base_value * trend_factor + noise
            history.append((date, max(0, min(1, value))))
        
        return history
    
    def _calculate_trend(self, metric_name: str, historical_data: List[Tuple[datetime, float]], 
                        current_value: float) -> TrendAnalysis:
        """Calculate trend analysis for a metric"""
        if len(historical_data) < 2:
            return TrendAnalysis(
                metric_name=metric_name,
                trend_direction='stable',
                trend_strength=0.0,
                confidence_level=0.0,
                projected_value=current_value,
                time_horizon_days=30
            )
        
        # Extract values and calculate linear trend
        values = [point[1] for point in historical_data]
        x = np.arange(len(values))
        
        # Linear regression
        coeffs = np.polyfit(x, values, 1)
        slope = coeffs[0]
        
        # Determine trend direction
        if abs(slope) < 0.001:
            direction = 'stable'
        elif slope > 0:
            direction = 'improving'
        else:
            direction = 'degrading'
        
        # Calculate trend strength (normalized)
        trend_strength = min(1.0, abs(slope) * 1000)
        
        # Calculate confidence based on R-squared
        y_pred = np.polyval(coeffs, x)
        ss_res = np.sum((values - y_pred) ** 2)
        ss_tot = np.sum((values - np.mean(values)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        confidence = max(0.0, min(1.0, r_squared))
        
        # Project future value (30 days ahead)
        future_x = len(values) + 30
        projected_value = max(0, min(1, np.polyval(coeffs, future_x)))
        
        return TrendAnalysis(
            metric_name=metric_name,
            trend_direction=direction,
            trend_strength=trend_strength,
            confidence_level=confidence,
            projected_value=projected_value,
            time_horizon_days=30
        )
    
    def _identify_improvement_areas(self, metrics: Dict[str, PerformanceMetric], 
                                  trends: Dict[str, TrendAnalysis]) -> List[ImprovementOpportunity]:
        """Identify areas for improvement"""
        opportunities = []
        
        # Analyze each metric for improvement potential
        for metric_name, metric in metrics.items():
            target = self.performance_targets.get(metric_name, {})
            target_value = target.get('target', metric.value)
            
            if metric.value < target_value:
                # Calculate improvement potential
                improvement_potential = target_value - metric.value
                
                # Get trend information
                trend = trends.get(metric_name)
                
                # Calculate impact score
                impact_score = self._calculate_improvement_impact(metric, improvement_potential)
                
                # Determine implementation complexity
                complexity = self._assess_implementation_complexity(metric_name)
                
                # Estimate cost and ROI
                estimated_cost, expected_roi = self._estimate_improvement_economics(metric_name, improvement_potential)
                
                # Calculate priority score
                priority_score = self._calculate_priority_score(impact_score, complexity, expected_roi)
                
                opportunity = ImprovementOpportunity(
                    area=metric.name,
                    current_performance=metric.value,
                    potential_improvement=improvement_potential,
                    impact_score=impact_score,
                    implementation_complexity=complexity,
                    estimated_cost=estimated_cost,
                    expected_roi=expected_roi,
                    priority_score=priority_score
                )
                
                opportunities.append(opportunity)
        
        # Sort by priority score
        opportunities.sort(key=lambda x: x.priority_score, reverse=True)
        
        return opportunities
    
    def _calculate_improvement_impact(self, metric: PerformanceMetric, improvement_potential: float) -> float:
        """Calculate the impact score of an improvement"""
        # Base impact on the relative improvement and metric category
        category_weights = {
            'Model Performance': 0.9,
            'Operations': 0.8,
            'Financial': 1.0,
            'Technical': 0.7,
            'User Experience': 0.6
        }
        
        category_weight = category_weights.get(metric.category, 0.5)
        relative_improvement = improvement_potential / metric.value if metric.value > 0 else 0
        
        return min(1.0, relative_improvement * category_weight)
    
    def _assess_implementation_complexity(self, metric_name: str) -> str:
        """Assess implementation complexity for improvement"""
        complexity_mapping = {
            'rul_prediction_accuracy': 'high',
            'model_confidence': 'high',
            'prediction_drift': 'medium',
            'maintenance_completion_rate': 'medium',
            'preventive_vs_corrective_ratio': 'medium',
            'maintenance_schedule_adherence': 'low',
            'resource_utilization': 'medium',
            'cost_per_flight_hour': 'medium',
            'maintenance_cost_reduction': 'medium',
            'fuel_cost_optimization': 'high',
            'roi_predictive_maintenance': 'low',
            'system_uptime': 'high',
            'data_quality_score': 'medium',
            'alert_false_positive_rate': 'medium',
            'system_response_time': 'low',
            'user_satisfaction_score': 'low',
            'dashboard_usability_score': 'low',
            'alert_relevance_score': 'medium'
        }
        
        return complexity_mapping.get(metric_name, 'medium')
    
    def _estimate_improvement_economics(self, metric_name: str, improvement_potential: float) -> Tuple[float, float]:
        """Estimate cost and ROI for improvement"""
        # Simplified cost and ROI estimation
        base_costs = {
            'low': 10000,
            'medium': 50000,
            'high': 200000
        }
        
        complexity = self._assess_implementation_complexity(metric_name)
        estimated_cost = base_costs[complexity]
        
        # Estimate ROI based on metric category and improvement potential
        roi_factors = {
            'Model Performance': 3.0,
            'Operations': 2.5,
            'Financial': 4.0,
            'Technical': 2.0,
            'User Experience': 1.5
        }
        
        metric_category = 'Operations'  # Default
        for metric, perf_metric in self._calculate_performance_metrics().items():
            if metric == metric_name:
                metric_category = perf_metric.category
                break
        
        roi_factor = roi_factors.get(metric_category, 2.0)
        expected_roi = improvement_potential * roi_factor
        
        return estimated_cost, expected_roi
    
    def _calculate_priority_score(self, impact_score: float, complexity: str, expected_roi: float) -> float:
        """Calculate priority score for improvement opportunity"""
        complexity_penalties = {'low': 0.0, 'medium': 0.2, 'high': 0.4}
        complexity_penalty = complexity_penalties[complexity]
        
        # Normalize ROI (assuming max ROI of 5.0)
        normalized_roi = min(1.0, expected_roi / 5.0)
        
        priority_score = (impact_score * 0.4 + normalized_roi * 0.4) * (1 - complexity_penalty * 0.2)
        
        return max(0.0, min(1.0, priority_score))
    
    def _calculate_system_health_score(self, metrics: Dict[str, PerformanceMetric]) -> float:
        """Calculate overall system health score"""
        scores = []
        weights = []
        
        category_weights = {
            'Model Performance': 0.25,
            'Operations': 0.25,
            'Financial': 0.20,
            'Technical': 0.20,
            'User Experience': 0.10
        }
        
        for metric in metrics.values():
            target = self.performance_targets.get(metric.name.lower().replace(' ', '_'), {})
            target_value = target.get('target', 1.0)
            
            # Calculate metric score (0-1)
            if target_value > 0:
                metric_score = min(1.0, metric.value / target_value)
            else:
                metric_score = 1.0 - abs(metric.value)  # For metrics where lower is better
            
            scores.append(metric_score)
            weights.append(category_weights.get(metric.category, 0.1))
        
        if not scores:
            return 0.5
        
        # Calculate weighted average
        total_weight = sum(weights)
        if total_weight > 0:
            weighted_score = sum(s * w for s, w in zip(scores, weights)) / total_weight
        else:
            weighted_score = sum(scores) / len(scores)
        
        return max(0.0, min(1.0, weighted_score))
    
    def _generate_performance_summary(self, metrics: Dict[str, PerformanceMetric]) -> Dict:
        """Generate performance summary"""
        summary = {
            'total_metrics': len(metrics),
            'metrics_by_category': {},
            'metrics_above_target': 0,
            'metrics_below_warning': 0,
            'metrics_below_critical': 0,
            'top_performing_areas': [],
            'areas_needing_attention': []
        }
        
        # Categorize metrics
        for metric in metrics.values():
            category = metric.category
            if category not in summary['metrics_by_category']:
                summary['metrics_by_category'][category] = 0
            summary['metrics_by_category'][category] += 1
            
            # Check thresholds
            if metric.target_value and metric.value >= metric.target_value:
                summary['metrics_above_target'] += 1
            
            if metric.threshold_warning and metric.value < metric.threshold_warning:
                summary['metrics_below_warning'] += 1
            
            if metric.threshold_critical and metric.value < metric.threshold_critical:
                summary['metrics_below_critical'] += 1
        
        # Identify top performing and attention areas
        category_scores = defaultdict(list)
        for metric in metrics.values():
            if metric.target_value and metric.target_value > 0:
                score = metric.value / metric.target_value
                category_scores[metric.category].append(score)
        
        category_averages = {
            category: statistics.mean(scores) 
            for category, scores in category_scores.items()
        }
        
        sorted_categories = sorted(category_averages.items(), key=lambda x: x[1], reverse=True)
        
        summary['top_performing_areas'] = [cat for cat, score in sorted_categories[:2] if score > 0.9]
        summary['areas_needing_attention'] = [cat for cat, score in sorted_categories if score < 0.8]
        
        return summary
    
    def _save_performance_report(self, report: Dict):
        """Save performance report to file"""
        try:
            timestamp = report['timestamp'].strftime('%Y%m%d_%H%M%S')
            filename = f"outputs/artifacts/performance_reports/performance_report_{timestamp}.json"
            
            # Convert datetime objects to strings for JSON serialization
            json_report = self._prepare_report_for_json(report)
            
            with open(filename, 'w') as f:
                json.dump(json_report, f, indent=2, default=str)
            
            self.logger.info(f"Performance report saved: {filename}")
            
        except Exception as e:
            self.logger.error(f"Failed to save performance report: {str(e)}")
    
    def _prepare_report_for_json(self, report: Dict) -> Dict:
        """Prepare report for JSON serialization"""
        json_report = {}
        
        for key, value in report.items():
            if isinstance(value, datetime):
                json_report[key] = value.isoformat()
            elif isinstance(value, dict):
                if all(isinstance(v, PerformanceMetric) for v in value.values()):
                    json_report[key] = {k: asdict(v) for k, v in value.items()}
                elif all(isinstance(v, (TrendAnalysis, ImprovementOpportunity)) for v in value.values()):
                    json_report[key] = {k: asdict(v) for k, v in value.items()}
                else:
                    json_report[key] = value
            elif isinstance(value, list):
                if all(isinstance(item, (TrendAnalysis, ImprovementOpportunity)) for item in value):
                    json_report[key] = [asdict(item) for item in value]
                else:
                    json_report[key] = value
            else:
                json_report[key] = value
        
        return json_report
    
    # Helper methods for continuous monitoring
    def _collect_current_metrics(self) -> Dict[str, PerformanceMetric]:
        """Collect current performance metrics"""
        return self._calculate_performance_metrics()
    
    def _store_metrics(self, metrics: Dict[str, PerformanceMetric]):
        """Store metrics in history"""
        for metric_name, metric in metrics.items():
            # Store in deque with max length to limit memory usage
            if metric_name not in self.metrics_history:
                self.metrics_history[metric_name] = deque(maxlen=1000)
            
            self.metrics_history[metric_name].append({
                'timestamp': metric.timestamp,
                'value': metric.value,
                'unit': metric.unit
            })
    
    def _perform_periodic_analysis(self) -> Dict:
        """Perform periodic analysis"""
        current_metrics = self._calculate_performance_metrics()
        trends = self._analyze_performance_trends(current_metrics)
        
        return {
            'metrics_analyzed': len(current_metrics),
            'trends_identified': len(trends),
            'analysis_timestamp': datetime.now()
        }
    
    def _check_performance_alerts(self, metrics: Dict[str, PerformanceMetric]):
        """Check for performance alerts"""
        for metric in metrics.values():
            if metric.threshold_critical and metric.value < metric.threshold_critical:
                self.logger.critical(f"CRITICAL: {metric.name} below critical threshold: {metric.value}")
            elif metric.threshold_warning and metric.value < metric.threshold_warning:
                self.logger.warning(f"WARNING: {metric.name} below warning threshold: {metric.value}")
    
    def get_performance_dashboard_data(self) -> Dict:
        """Get data for performance dashboard"""
        current_metrics = self._calculate_performance_metrics()
        trends = self._analyze_performance_trends(current_metrics)
        
        return {
            'current_metrics': {k: asdict(v) for k, v in current_metrics.items()},
            'trends': {k: asdict(v) for k, v in trends.items()},
            'system_health_score': self._calculate_system_health_score(current_metrics),
            'last_updated': datetime.now().isoformat()
        }
    
    def get_improvement_recommendations(self) -> List[Dict]:
        """Get current improvement recommendations"""
        current_metrics = self._calculate_performance_metrics()
        trends = self._analyze_performance_trends(current_metrics)
        opportunities = self._identify_improvement_areas(current_metrics, trends)
        
        return [asdict(opp) for opp in opportunities[:10]]  # Top 10 recommendations


# Main performance manager class
class PerformanceManager:
    def __init__(self):
        self.analytics = PerformanceAnalytics()
        self.logger = logging.getLogger(__name__)
    
    def start_monitoring(self):
        """Start performance monitoring"""
        self.analytics.start_performance_monitoring()
        self.logger.info("Performance management started")
    
    def stop_monitoring(self):
        """Stop performance monitoring"""
        self.analytics.stop_performance_monitoring()
        self.logger.info("Performance management stopped")
    
    def generate_performance_report(self) -> Dict:
        """Generate comprehensive performance report"""
        return self.analytics.monitor_system_performance()
    
    def get_dashboard_data(self) -> Dict:
        """Get performance dashboard data"""
        return self.analytics.get_performance_dashboard_data()
    
    def get_recommendations(self) -> List[Dict]:
        """Get improvement recommendations"""
        return self.analytics.get_improvement_recommendations()