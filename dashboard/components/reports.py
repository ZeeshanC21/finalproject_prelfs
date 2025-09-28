"""
components/reports.py - Report Generation Components

Automated report generation for fleet management, maintenance planning,
and performance analytics in the aircraft engine predictive maintenance system.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import json
import logging
from io import StringIO, BytesIO

from config.settings import config

class ReportGenerator:
    """Main report generation class"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
    def generate_executive_report(self, dashboard_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate executive summary report"""
        
        fleet_health = dashboard_data.get('fleet_health', {})
        fleet_metrics = dashboard_data.get('fleet_metrics', {})
        active_alerts = dashboard_data.get('active_alerts', [])
        
        report = {
            'report_type': 'Executive Summary',
            'generated_at': datetime.now(),
            'period': 'Current Status',
            'summary': self._generate_executive_summary(fleet_health, fleet_metrics, active_alerts),
            'key_metrics': self._calculate_executive_metrics(fleet_health, fleet_metrics),
            'recommendations': self._generate_executive_recommendations(fleet_health, active_alerts),
            'financial_impact': self._calculate_financial_impact(fleet_metrics)
        }
        
        return report
    
    def generate_maintenance_report(self, dashboard_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate detailed maintenance report"""
        
        fleet_health = dashboard_data.get('fleet_health', {})
        maintenance_schedule = dashboard_data.get('maintenance_schedule', [])
        active_alerts = dashboard_data.get('active_alerts', [])
        
        report = {
            'report_type': 'Maintenance Report',
            'generated_at': datetime.now(),
            'period': 'Next 30 Days',
            'maintenance_summary': self._generate_maintenance_summary(fleet_health, maintenance_schedule),
            'critical_engines': self._identify_critical_engines(fleet_health),
            'maintenance_schedule': self._format_maintenance_schedule(maintenance_schedule),
            'parts_forecast': self._generate_parts_forecast(fleet_health),
            'resource_requirements': self._calculate_resource_requirements(maintenance_schedule)
        }
        
        return report
    
    def generate_performance_report(self, dashboard_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate system performance report"""
        
        performance_metrics = dashboard_data.get('performance_metrics', {})
        fleet_health = dashboard_data.get('fleet_health', {})
        
        report = {
            'report_type': 'Performance Report',
            'generated_at': datetime.now(),
            'period': 'Last 30 Days',
            'model_performance': self._analyze_model_performance(performance_metrics),
            'prediction_accuracy': self._calculate_prediction_accuracy(fleet_health),
            'system_health': self._assess_system_health(performance_metrics),
            'improvement_areas': self._identify_improvement_areas(performance_metrics)
        }
        
        return report
    
    def generate_fleet_health_report(self, dashboard_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate comprehensive fleet health report"""
        
        fleet_health = dashboard_data.get('fleet_health', {})
        active_alerts = dashboard_data.get('active_alerts', [])
        
        report = {
            'report_type': 'Fleet Health Report',
            'generated_at': datetime.now(),
            'period': 'Current Status',
            'fleet_overview': self._generate_fleet_overview(fleet_health),
            'health_distribution': self._calculate_health_distribution(fleet_health),
            'rul_analysis': self._analyze_rul_distribution(fleet_health),
            'risk_assessment': self._assess_fleet_risks(fleet_health, active_alerts),
            'trend_analysis': self._analyze_health_trends(fleet_health)
        }
        
        return report
    
    def _generate_executive_summary(self, fleet_health: Dict[str, Any], 
                                   fleet_metrics: Dict[str, Any], 
                                   active_alerts: List[Dict[str, Any]]) -> str:
        """Generate executive summary text"""
        
        total_engines = len(fleet_health)
        critical_engines = sum(1 for engine in fleet_health.values() 
                              if engine.get('health_status') == 'CRITICAL')
        critical_alerts = len([alert for alert in active_alerts 
                              if alert.get('severity') == 'CRITICAL'])
        
        availability = fleet_metrics.get('fleet_availability', 0.95)
        cost_savings = fleet_metrics.get('cost_savings_mtd', 0.12)
        
        summary = f"""
        FLEET STATUS SUMMARY
        
        Our predictive maintenance system is monitoring {total_engines} aircraft engines across the fleet. 
        Current fleet availability stands at {availability*100:.1f}%, which is {'above' if availability > 0.93 else 'at' if availability > 0.90 else 'below'} industry benchmark.
        
        {'CRITICAL ATTENTION REQUIRED: ' if critical_engines > 0 else ''}{critical_engines} engines currently require immediate attention due to critical health status. 
        {'IMMEDIATE ACTION: ' if critical_alerts > 0 else ''}{critical_alerts} critical alerts are active and require immediate response.
        
        The system has delivered ${cost_savings*1000000:.1f}M in cost savings month-to-date through optimized maintenance scheduling 
        and early failure detection. This represents a {cost_savings*100:.1f}% improvement over traditional maintenance approaches.
        
        {'Overall fleet health is stable with proactive maintenance recommendations being implemented.' if critical_engines == 0 else 'Fleet requires immediate attention to address critical engine health issues.'}
        """
        
        return summary.strip()
    
    def _calculate_executive_metrics(self, fleet_health: Dict[str, Any], 
                                   fleet_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate key executive metrics"""
        
        total_engines = len(fleet_health)
        health_counts = {'HEALTHY': 0, 'WARNING': 0, 'CRITICAL': 0, 'CAUTION': 0}
        
        rul_values = []
        for engine in fleet_health.values():
            status = engine.get('health_status', 'UNKNOWN')
            if status in health_counts:
                health_counts[status] += 1
            
            rul_pred = engine.get('rul_prediction', {})
            if isinstance(rul_pred, dict):
                rul = rul_pred.get('predicted_rul', 0)
            else:
                rul = rul_pred if rul_pred else 0
            rul_values.append(rul)
        
        return {
            'fleet_size': total_engines,
            'fleet_availability': fleet_metrics.get('fleet_availability', 0.95),
            'health_distribution': health_counts,
            'average_rul': np.mean(rul_values) if rul_values else 0,
            'engines_at_risk': health_counts['CRITICAL'] + health_counts['WARNING'],
            'cost_savings_mtd': fleet_metrics.get('cost_savings_mtd', 0.12),
            'prediction_accuracy': fleet_metrics.get('prediction_accuracy', 0.88),
            'maintenance_efficiency': fleet_metrics.get('maintenance_efficiency', 0.85)
        }
    
    def _generate_executive_recommendations(self, fleet_health: Dict[str, Any], 
                                          active_alerts: List[Dict[str, Any]]) -> List[str]:
        """Generate executive-level recommendations"""
        
        recommendations = []
        
        critical_engines = sum(1 for engine in fleet_health.values() 
                              if engine.get('health_status') == 'CRITICAL')
        warning_engines = sum(1 for engine in fleet_health.values() 
                             if engine.get('health_status') == 'WARNING')
        critical_alerts = len([alert for alert in active_alerts 
                              if alert.get('severity') == 'CRITICAL'])
        
        if critical_engines > 0:
            recommendations.append(f"IMMEDIATE: Address {critical_engines} critical engines to prevent AOG events")
        
        if critical_alerts > 0:
            recommendations.append(f"URGENT: Respond to {critical_alerts} critical system alerts")
        
        if warning_engines > 3:
            recommendations.append(f"Schedule maintenance reviews for {warning_engines} engines showing warning status")
        
        recommendations.extend([
            "Continue predictive maintenance program expansion to remaining fleet",
            "Review maintenance budget allocation based on current cost savings",
            "Consider advanced analytics implementation for route optimization"
        ])
        
        return recommendations
    
    def _calculate_financial_impact(self, fleet_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate financial impact metrics"""
        
        cost_savings = fleet_metrics.get('cost_savings_mtd', 0.12)
        baseline_maintenance_cost = 2400000  # $2.4M monthly baseline
        
        return {
            'monthly_savings': cost_savings * 1000000,
            'annual_projected_savings': cost_savings * 12 * 1000000,
            'roi_percentage': cost_savings * 100,
            'cost_avoidance': cost_savings * 1.5 * 1000000,  # Including avoided downtime
            'payback_period_months': 6,  # Simulated
            'maintenance_efficiency_gain': fleet_metrics.get('maintenance_efficiency', 0.85) - 0.70
        }
    
    def _generate_maintenance_summary(self, fleet_health: Dict[str, Any], 
                                    maintenance_schedule: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate maintenance summary"""
        
        # Simulate maintenance data if not available
        if not maintenance_schedule:
            maintenance_schedule = self._generate_sample_maintenance_schedule(fleet_health)
        
        scheduled_count = len(maintenance_schedule)
        urgent_count = len([item for item in maintenance_schedule 
                           if item.get('priority', 'LOW') in ['CRITICAL', 'HIGH']])
        
        return {
            'total_scheduled': scheduled_count,
            'urgent_maintenance': urgent_count,
            'next_7_days': len([item for item in maintenance_schedule 
                               if self._is_within_days(item.get('scheduled_date'), 7)]),
            'next_30_days': len([item for item in maintenance_schedule 
                                if self._is_within_days(item.get('scheduled_date'), 30)]),
            'maintenance_types': self._categorize_maintenance_types(maintenance_schedule)
        }
    
    def _generate_sample_maintenance_schedule(self, fleet_health: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate sample maintenance schedule"""
        
        schedule = []
        maintenance_types = ['A-Check', 'B-Check', 'C-Check', 'Engine Change', 'Borescope']
        
        for engine_id, engine_data in fleet_health.items():
            health_status = engine_data.get('health_status', 'HEALTHY')
            
                    # continuation of _generate_sample_maintenance_schedule
            if health_status in ['CRITICAL', 'WARNING']:
                days_ahead = 1 if health_status == 'CRITICAL' else int(np.random.randint(3, 15))
                scheduled_date = datetime.now() + timedelta(days=days_ahead)
                schedule.append({
                    'engine_id': engine_id,
                    'priority': 'CRITICAL' if health_status == 'CRITICAL' else 'HIGH',
                    'scheduled_date': scheduled_date,
                    'maintenance_type': np.random.choice(maintenance_types),
                    'estimated_downtime_hours': int(np.random.randint(4, 72)),
                    'parts_required': [
                        {'part_id': f'P-{np.random.randint(1000,9999)}', 'qty': int(np.random.randint(1, 4))}
                        for _ in range(int(np.random.randint(1, 4)))
                    ]
                })
            else:
                # occasional preventive schedules
                if np.random.rand() < 0.05:
                    days_ahead = int(np.random.randint(7, 90))
                    schedule.append({
                        'engine_id': engine_id,
                        'priority': 'LOW',
                        'scheduled_date': datetime.now() + timedelta(days=days_ahead),
                        'maintenance_type': np.random.choice(maintenance_types),
                        'estimated_downtime_hours': int(np.random.randint(2, 24)),
                        'parts_required': []
                    })
        return schedule

    def _is_within_days(self, date_obj: Optional[Any], days: int) -> bool:
        """Return True if the date_obj lies within the next `days` days."""
        if date_obj is None:
            return False
        if isinstance(date_obj, str):
            try:
                date_obj = datetime.fromisoformat(date_obj)
            except Exception:
                return False
        if not isinstance(date_obj, datetime):
            return False
        now = datetime.now()
        delta = date_obj - now
        return 0 <= delta.days <= days

    def _categorize_maintenance_types(self, schedule: List[Dict[str, Any]]) -> Dict[str, int]:
        """Count maintenance types in a schedule list."""
        counts = {}
        for item in schedule:
            t = item.get('maintenance_type', 'Unknown')
            counts[t] = counts.get(t, 0) + 1
        return counts

    def _identify_critical_engines(self, fleet_health: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Return a list of engines in critical condition with summary fields."""
        critical = []
        for engine_id, data in fleet_health.items():
            if data.get('health_status') == 'CRITICAL':
                critical.append({
                    'engine_id': engine_id,
                    'aircraft_type': data.get('aircraft_type'),
                    'rul': data.get('rul_prediction', {}).get('predicted_rul', None),
                    'last_maintenance': data.get('last_maintenance'),
                    'flight_hours': data.get('flight_hours', None),
                    'cycles': data.get('cycles', None)
                })
        # Sort by RUL ascending (most urgent first)
        critical.sort(key=lambda x: (x.get('rul') if x.get('rul') is not None else float('inf')))
        return critical

    def _format_maintenance_schedule(self, schedule: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Normalize schedule dates to ISO strings and ensure fields exist."""
        formatted = []
        for item in schedule:
            sd = item.get('scheduled_date')
            if isinstance(sd, datetime):
                sd_iso = sd.isoformat()
            elif isinstance(sd, str):
                sd_iso = sd
            else:
                sd_iso = None
            formatted.append({
                'engine_id': item.get('engine_id'),
                'priority': item.get('priority', 'LOW'),
                'scheduled_date': sd_iso,
                'maintenance_type': item.get('maintenance_type', 'Unknown'),
                'estimated_downtime_hours': int(item.get('estimated_downtime_hours', 0)),
                'parts_required': item.get('parts_required', [])
            })
        # return sorted by date (None at end)
        formatted.sort(key=lambda x: x['scheduled_date'] or '9999-12-31T23:59:59')
        return formatted

    def _generate_parts_forecast(self, fleet_health: Dict[str, Any]) -> Dict[str, int]:
        """Produce a simple parts demand forecast from fleet health (counts per part_id)."""
        parts = {}
        # If engines include a 'parts_forecast' field prefer that
        for data in fleet_health.values():
            pf = data.get('parts_forecast', [])
            for p in pf:
                pid = p.get('part_id')
                qty = int(p.get('qty', 0))
                if pid:
                    parts[pid] = parts.get(pid, 0) + qty

        # If none present, simulate some common part demand for warning/critical engines
        if not parts:
            for engine_id, data in fleet_health.items():
                status = data.get('health_status', 'HEALTHY')
                if status in ['WARNING', 'CRITICAL']:
                    # simulate a turbine seal and sensor demand
                    parts['PS-1001'] = parts.get('PS-1001', 0) + 1  # sensor
                    parts['TS-2002'] = parts.get('TS-2002', 0) + (2 if status == 'CRITICAL' else 1)
        return parts

    def _calculate_resource_requirements(self, maintenance_schedule: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Estimate crew-hours, spares, and shop capacity required."""
        crew_hours = 0
        spares_count = {}
        shop_slots = 0
        for item in maintenance_schedule:
            ht = item.get('estimated_downtime_hours', 8)
            crew_needed = max(1, int(np.ceil(ht / 8)))  # assume one crew per 8 hours
            crew_hours += ht * crew_needed
            shop_slots += 1
            for part in item.get('parts_required', []):
                pid = part.get('part_id')
                qty = int(part.get('qty', 1))
                spares_count[pid] = spares_count.get(pid, 0) + qty

        return {
            'estimated_crew_hours': int(crew_hours),
            'estimated_shop_slots': shop_slots,
            'spares_required': spares_count
        }

    def _analyze_model_performance(self, performance_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Summarize model performance (ROC/AUC, precision/recall) with fallbacks."""
        # Accept either nested dicts or flat keys
        auc = performance_metrics.get('auc') or performance_metrics.get('roc_auc') or 0.88
        precision = performance_metrics.get('precision', 0.85)
        recall = performance_metrics.get('recall', 0.82)
        f1 = performance_metrics.get('f1_score', None)
        if f1 is None and (precision + recall) > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        return {
            'roc_auc': float(auc),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1)
        }

    def _calculate_prediction_accuracy(self, fleet_health: Dict[str, Any]) -> Dict[str, Any]:
        """Estimate prediction accuracy by comparing last predictions and outcomes if available."""
        # If engine records contain true failure labels or error metrics, compute; otherwise return a simulated summary.
        accuracies = []
        for engine in fleet_health.values():
            meta = engine.get('model_evaluation', {})
            if 'accuracy' in meta:
                try:
                    accuracies.append(float(meta['accuracy']))
                except Exception:
                    pass
        if accuracies:
            return {
                'mean_accuracy': float(np.mean(accuracies)),
                'min_accuracy': float(np.min(accuracies)),
                'max_accuracy': float(np.max(accuracies)),
                'sample_count': len(accuracies)
            }
        # fallback simulated
        return {
            'mean_accuracy': 0.88,
            'min_accuracy': 0.75,
            'max_accuracy': 0.95,
            'sample_count': 0
        }

    def _assess_system_health(self, performance_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Assess monitoring/processing system health from metrics."""
        latency_ms = performance_metrics.get('avg_inference_latency_ms', 120)
        pipeline_uptime = performance_metrics.get('pipeline_uptime', 0.995)
        backlog = performance_metrics.get('processing_backlog', 0)
        return {
            'avg_inference_latency_ms': int(latency_ms),
            'pipeline_uptime': float(pipeline_uptime),
            'processing_backlog': int(backlog),
            'status': 'OK' if pipeline_uptime > 0.99 and latency_ms < 500 else 'DEGRADED'
        }

    def _identify_improvement_areas(self, performance_metrics: Dict[str, Any]) -> List[str]:
        """Return prioritized list of improvement opportunities based on metrics."""
        items = []
        if performance_metrics.get('avg_inference_latency_ms', 0) > 300:
            items.append('Optimize inference pipeline to reduce latency')
        if performance_metrics.get('pipeline_uptime', 1.0) < 0.99:
            items.append('Improve deployment resilience and auto-restart monitors')
        if performance_metrics.get('prediction_drift_detected', False):
            items.append('Investigate data drift and retrain model with recent data')
        if not items:
            items.append('Continue monitoring — no immediate actions detected')
        return items

    def _generate_fleet_overview(self, fleet_health: Dict[str, Any]) -> Dict[str, Any]:
        """High-level overview for fleet (counts and sample stats)."""
        total = len(fleet_health)
        status_counts = {}
        ruls = []
        for eid, data in fleet_health.items():
            stt = data.get('health_status', 'UNKNOWN')
            status_counts[stt] = status_counts.get(stt, 0) + 1
            try:
                rul = data.get('rul_prediction', {}).get('predicted_rul', None)
                if rul is not None:
                    ruls.append(float(rul))
            except Exception:
                pass
        return {
            'total_engines': total,
            'status_counts': status_counts,
            'average_rul': float(np.mean(ruls)) if ruls else None,
            'median_rul': float(np.median(ruls)) if ruls else None
        }

    def _calculate_health_distribution(self, fleet_health: Dict[str, Any]) -> Dict[str, Any]:
        """Return percentage distribution by health status."""
        total = max(1, len(fleet_health))
        counts = {}
        for data in fleet_health.values():
            s = data.get('health_status', 'UNKNOWN')
            counts[s] = counts.get(s, 0) + 1
        distribution = {k: {'count': v, 'pct': round((v / total) * 100, 1)} for k, v in counts.items()}
        return distribution

    def _analyze_rul_distribution(self, fleet_health: Dict[str, Any]) -> Dict[str, Any]:
        """Return bucketed RUL counts and basic statistics."""
        rul_list = []
        for data in fleet_health.values():
            try:
                r = data.get('rul_prediction', {}).get('predicted_rul', None)
                if r is not None:
                    rul_list.append(float(r))
            except Exception:
                pass
        if not rul_list:
            # simulated distribution
            rul_list = list((np.random.beta(2, 1.5, 150) * 100).astype(float))

        buckets = {
            '<10': sum(1 for v in rul_list if v < 10),
            '10-30': sum(1 for v in rul_list if 10 <= v < 30),
            '30-60': sum(1 for v in rul_list if 30 <= v < 60),
            '60+': sum(1 for v in rul_list if v >= 60)
        }
        return {
            'count': len(rul_list),
            'mean_rul': float(np.mean(rul_list)),
            'median_rul': float(np.median(rul_list)),
            'std_rul': float(np.std(rul_list)),
            'buckets': buckets
        }

    def _assess_fleet_risks(self, fleet_health: Dict[str, Any], active_alerts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Return a simple risk assessment summary."""
        critical = sum(1 for e in fleet_health.values() if e.get('health_status') == 'CRITICAL')
        warning = sum(1 for e in fleet_health.values() if e.get('health_status') == 'WARNING')
        alerts_by_severity = {}
        for a in active_alerts:
            sev = a.get('severity', 'INFO')
            alerts_by_severity[sev] = alerts_by_severity.get(sev, 0) + 1
        risk_score = min(100, critical * 3 + warning * 1 + sum(alerts_by_severity.values()))
        return {
            'critical_engines': critical,
            'warning_engines': warning,
            'active_alerts': alerts_by_severity,
            'risk_score': int(risk_score),
            'risk_level': 'HIGH' if risk_score > 50 else 'MEDIUM' if risk_score > 20 else 'LOW'
        }

    def _analyze_health_trends(self, fleet_health: Dict[str, Any]) -> Dict[str, Any]:
        """Create a lightweight time-series style summary based on available per-engine history if present."""
        # Sample approach: if engines contain 'history' lists with (date, rul) entries, aggregate counts over last 30 days
        window_days = 30
        now = datetime.now()
        daily_critical = {}
        for data in fleet_health.values():
            history = data.get('history', [])
            # history expected as list of dicts: {'date': iso/string/datetime, 'health_status': 'NORMAL', 'rul': float}
            for entry in history:
                d = entry.get('date')
                if isinstance(d, str):
                    try:
                        d = datetime.fromisoformat(d)
                    except Exception:
                        continue
                if not isinstance(d, datetime):
                    continue
                if (now - d).days <= window_days:
                    day_key = d.date().isoformat()
                    if entry.get('health_status') == 'CRITICAL':
                        daily_critical[day_key] = daily_critical.get(day_key, 0) + 1
        # Convert to list of dict for JSON friendliness
        trend_points = [{'date': k, 'critical_count': v} for k, v in sorted(daily_critical.items())]
        return {
            'window_days': window_days,
            'critical_trend_points': trend_points
        }

    # Utility: export report to CSV/JSON/Bytes
    def export_report_json(self, report: Dict[str, Any]) -> bytes:
        """Return bytes of JSON serialized report (utf-8)."""
        # Convert datetimes to isoformat
        def _prepare(obj):
            if isinstance(obj, datetime):
                return obj.isoformat()
            if isinstance(obj, dict):
                return {k: _prepare(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_prepare(v) for v in obj]
            return obj
        return json.dumps(_prepare(report), indent=2).encode('utf-8')

    def export_report_csv(self, report: Dict[str, Any], table_key: str = 'maintenance_schedule') -> Optional[bytes]:
        """Export a commonly used table from the report as CSV bytes (if present)."""
        table = report.get(table_key)
        if not table:
            return None
        try:
            df = pd.DataFrame(table)
            # Convert datetimes if present
            for col in df.columns:
                if df[col].dtype == 'datetime64[ns]':
                    df[col] = df[col].dt.isoformat()
            csv = df.to_csv(index=False)
            return csv.encode('utf-8')
        except Exception:
            return None
