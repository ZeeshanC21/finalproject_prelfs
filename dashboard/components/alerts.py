"""
components/alerts.py - Alert System Components

Alert generation, management, and display components for the aircraft engine
predictive maintenance dashboard.
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import logging

from config.settings import config

class AlertSystem:
    """Core alert system for managing alerts and notifications"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.alert_rules = self._load_alert_rules()
        
    def _load_alert_rules(self) -> Dict[str, Any]:
        """Load alert rules and thresholds"""
        return {
            'rul_thresholds': config.get('thresholds.rul', {}),
            'anomaly_thresholds': config.get('thresholds.anomaly', {}),
            'confidence_thresholds': config.get('thresholds.confidence', {}),
            'degradation_thresholds': config.get('thresholds.degradation_rate', {})
        }
    
    def generate_alerts(self, fleet_health: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate alerts based on current fleet health"""
        alerts = []
        
        for engine_id, engine_data in fleet_health.items():
            # RUL-based alerts
            rul_alerts = self._check_rul_alerts(engine_id, engine_data)
            alerts.extend(rul_alerts)
            
            # Health status alerts
            health_alerts = self._check_health_status_alerts(engine_id, engine_data)
            alerts.extend(health_alerts)
            
            # Confidence-based alerts
            confidence_alerts = self._check_confidence_alerts(engine_id, engine_data)
            alerts.extend(confidence_alerts)
            
            # Trend-based alerts
            trend_alerts = self._check_trend_alerts(engine_id, engine_data)
            alerts.extend(trend_alerts)
        
        return alerts
    
    def _check_rul_alerts(self, engine_id: str, engine_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Check for RUL-based alerts"""
        alerts = []
        
        rul_pred = engine_data.get('rul_prediction', {})
        if isinstance(rul_pred, dict):
            predicted_rul = rul_pred.get('predicted_rul', 0)
            confidence = rul_pred.get('confidence', 0)
        else:
            predicted_rul = rul_pred if rul_pred else 0
            confidence = 0.8
        
        # Critical RUL alert
        if predicted_rul <= self.alert_rules['rul_thresholds'].get('critical', 20):
            alerts.append({
                'alert_id': f"RUL_CRITICAL_{engine_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                'engine_id': engine_id,
                'alert_type': 'Critical RUL Warning',
                'severity': 'CRITICAL',
                'message': f'Engine {engine_id} has critically low RUL: {predicted_rul:.0f} cycles remaining',
                'predicted_rul': predicted_rul,
                'confidence': confidence,
                'timestamp': datetime.now(),
                'recommended_actions': [
                    'Ground aircraft immediately',
                    'Schedule emergency maintenance',
                    'Notify maintenance team'
                ],
                'escalation_required': True
            })
        
        # Warning RUL alert
        elif predicted_rul <= self.alert_rules['rul_thresholds'].get('warning', 50):
            alerts.append({
                'alert_id': f"RUL_WARNING_{engine_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                'engine_id': engine_id,
                'alert_type': 'Low RUL Warning',
                'severity': 'WARNING',
                'message': f'Engine {engine_id} approaching maintenance threshold: {predicted_rul:.0f} cycles remaining',
                'predicted_rul': predicted_rul,
                'confidence': confidence,
                'timestamp': datetime.now(),
                'recommended_actions': [
                    'Schedule maintenance within next maintenance window',
                    'Monitor closely',
                    'Restrict to shorter routes if possible'
                ],
                'escalation_required': False
            })
        
        return alerts
    
    def _check_health_status_alerts(self, engine_id: str, engine_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Check for health status change alerts"""
        alerts = []
        
        health_status = engine_data.get('health_status', 'UNKNOWN')
        
        if health_status == 'CRITICAL':
            alerts.append({
                'alert_id': f"HEALTH_CRITICAL_{engine_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                'engine_id': engine_id,
                'alert_type': 'Critical Health Status',
                'severity': 'CRITICAL',
                'message': f'Engine {engine_id} health status is CRITICAL',
                'health_status': health_status,
                'timestamp': datetime.now(),
                'recommended_actions': [
                    'Immediate inspection required',
                    'Consider grounding aircraft',
                    'Alert maintenance manager'
                ],
                'escalation_required': True
            })
        
        return alerts
    
    def _check_confidence_alerts(self, engine_id: str, engine_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Check for low confidence alerts"""
        alerts = []
        
        rul_pred = engine_data.get('rul_prediction', {})
        if isinstance(rul_pred, dict):
            confidence = rul_pred.get('confidence', 1.0)
        else:
            confidence = 0.8
        
        if confidence < self.alert_rules['confidence_thresholds'].get('low', 0.5):
            alerts.append({
                'alert_id': f"CONFIDENCE_LOW_{engine_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                'engine_id': engine_id,
                'alert_type': 'Low Prediction Confidence',
                'severity': 'CAUTION',
                'message': f'Low confidence in RUL prediction for engine {engine_id}: {confidence:.1%}',
                'confidence': confidence,
                'timestamp': datetime.now(),
                'recommended_actions': [
                    'Verify sensor data quality',
                    'Consider additional diagnostic tests',
                    'Use conservative maintenance planning'
                ],
                'escalation_required': False
            })
        
        return alerts
    
    def _check_trend_alerts(self, engine_id: str, engine_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Check for degradation trend alerts"""
        alerts = []
        
        # Simulated trend analysis (in real implementation, would analyze historical data)
        trend_analysis = engine_data.get('trend_analysis', {})
        degradation_rate = trend_analysis.get('degradation_rate', 0)
        
        if degradation_rate > self.alert_rules['degradation_thresholds'].get('warning', 2.0):
            severity = 'CRITICAL' if degradation_rate > self.alert_rules['degradation_thresholds'].get('critical', 5.0) else 'WARNING'
            
            alerts.append({
                'alert_id': f"TREND_{severity}_{engine_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                'engine_id': engine_id,
                'alert_type': 'Accelerated Degradation',
                'severity': severity,
                'message': f'Engine {engine_id} showing accelerated degradation: {degradation_rate:.1f} RUL decrease per cycle',
                'degradation_rate': degradation_rate,
                'timestamp': datetime.now(),
                'recommended_actions': [
                    'Investigate cause of accelerated degradation',
                    'Review recent maintenance history',
                    'Consider advanced diagnostics'
                ],
                'escalation_required': severity == 'CRITICAL'
            })
        
        return alerts

def display_alert_summary(alerts: List[Dict[str, Any]]):
    """Display alert summary widget"""
    if not alerts:
        st.success("No active alerts")
        return
    
    # Count alerts by severity
    severity_counts = {}
    for alert in alerts:
        severity = alert.get('severity', 'INFO')
        severity_counts[severity] = severity_counts.get(severity, 0) + 1
    
    # Display in columns
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        critical = severity_counts.get('CRITICAL', 0)
        if critical > 0:
            st.error(f"🚨 {critical} Critical")
        else:
            st.metric("Critical", "0")
    
    with col2:
        warnings = severity_counts.get('WARNING', 0)
        if warnings > 0:
            st.warning(f"⚠️ {warnings} Warning")
        else:
            st.metric("Warning", "0")
    
    with col3:
        cautions = severity_counts.get('CAUTION', 0)
        if cautions > 0:
            st.info(f"🟡 {cautions} Caution")
        else:
            st.metric("Caution", "0")
    
    with col4:
        total = len(alerts)
        st.metric("Total Active", total)

def display_alert_list(alerts: List[Dict[str, Any]], max_display: int = 10):
    """Display list of alerts with actions"""
    if not alerts:
        st.info("No alerts to display")
        return
    
    # Sort alerts by severity and timestamp
    severity_order = {'CRITICAL': 0, 'WARNING': 1, 'CAUTION': 2, 'INFO': 3}
    sorted_alerts = sorted(alerts, 
                          key=lambda x: (severity_order.get(x.get('severity', 'INFO'), 4), 
                                       x.get('timestamp', datetime.min)))
    
    # Display alerts
    for i, alert in enumerate(sorted_alerts[:max_display]):
        display_alert_card(alert, i)

def display_alert_card(alert: Dict[str, Any], index: int):
    """Display individual alert card"""
    severity = alert.get('severity', 'INFO')
    alert_type = alert.get('alert_type', 'Unknown')
    engine_id = alert.get('engine_id', 'N/A')
    message = alert.get('message', 'No details available')
    timestamp = alert.get('timestamp', datetime.now())
    recommended_actions = alert.get('recommended_actions', [])
    
    # Choose styling based on severity
    if severity == 'CRITICAL':
        border_color = "#d32f2f"
        bg_color = "#ffebee"
        icon = "🚨"
    elif severity == 'WARNING':
        border_color = "#f57c00"
        bg_color = "#fff3e0"
        icon = "⚠️"
    elif severity == 'CAUTION':
        border_color = "#ffa000"
        bg_color = "#fff8e1"
        icon = "🟡"
    else:
        border_color = "#1976d2"
        bg_color = "#e3f2fd"
        icon = "ℹ️"
    
    # Create expandable alert card
    with st.expander(f"{icon} {alert_type} - Engine {engine_id}", expanded=(severity == 'CRITICAL')):
        col1, col2 = st.columns([3, 1])
        
        with col1:
            st.markdown(f"**Message:** {message}")
            st.markdown(f"**Time:** {timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
            
            if recommended_actions:
                st.markdown("**Recommended Actions:**")
                for action in recommended_actions:
                    st.markdown(f"• {action}")
        
        with col2:
            st.markdown(f"**Severity:** {severity}")
            
            # Action buttons
            col2_1, col2_2 = st.columns(2)
            
            with col2_1:
                if st.button("Acknowledge", key=f"ack_{index}"):
                    st.success("Alert acknowledged")
            
            with col2_2:
                if st.button("Details", key=f"details_{index}"):
                    display_alert_details(alert)

def display_alert_details(alert: Dict[str, Any]):
    """Display detailed alert information in a modal-like format"""
    st.markdown("---")
    st.markdown("### Alert Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"**Alert ID:** {alert.get('alert_id', 'N/A')}")
        st.markdown(f"**Engine ID:** {alert.get('engine_id', 'N/A')}")
        st.markdown(f"**Alert Type:** {alert.get('alert_type', 'N/A')}")
        st.markdown(f"**Severity:** {alert.get('severity', 'N/A')}")
    
    with col2:
        st.markdown(f"**Timestamp:** {alert.get('timestamp', 'N/A')}")
        st.markdown(f"**Escalation Required:** {'Yes' if alert.get('escalation_required', False) else 'No'}")
        
        if 'predicted_rul' in alert:
            st.markdown(f"**Predicted RUL:** {alert['predicted_rul']:.0f} cycles")
        
        if 'confidence' in alert:
            st.markdown(f"**Confidence:** {alert['confidence']:.1%}")
    
    st.markdown(f"**Message:** {alert.get('message', 'No message available')}")
    
    recommended_actions = alert.get('recommended_actions', [])
    if recommended_actions:
        st.markdown("**Recommended Actions:**")
        for i, action in enumerate(recommended_actions, 1):
            st.markdown(f"{i}. {action}")

def display_fleet_alerts(alerts: List[Dict[str, Any]]):
    """Display fleet-wide alert dashboard"""
    if not alerts:
        st.success("✅ Fleet Status: All systems normal")
        return
    
    # Alert summary
    display_alert_summary(alerts)
    
    st.markdown("---")
    
    # Filter controls
    col1, col2, col3 = st.columns(3)
    
    with col1:
        severity_options = ['ALL'] + list(set(alert.get('severity', 'INFO') for alert in alerts))
        selected_severity = st.selectbox("Filter by Severity", severity_options)
    
    with col2:
        alert_types = ['ALL'] + list(set(alert.get('alert_type', 'Unknown') for alert in alerts))
        selected_type = st.selectbox("Filter by Type", alert_types)
    
    with col3:
        engine_ids = ['ALL'] + list(set(alert.get('engine_id', 'N/A') for alert in alerts))
        selected_engine = st.selectbox("Filter by Engine", engine_ids)
    
    # Apply filters
    filtered_alerts = alerts
    
    if selected_severity != 'ALL':
        filtered_alerts = [alert for alert in filtered_alerts if alert.get('severity') == selected_severity]
    
    if selected_type != 'ALL':
        filtered_alerts = [alert for alert in filtered_alerts if alert.get('alert_type') == selected_type]
    
    if selected_engine != 'ALL':
        filtered_alerts = [alert for alert in filtered_alerts if alert.get('engine_id') == selected_engine]
    
    # Display filtered alerts
    st.markdown(f"### Showing {len(filtered_alerts)} of {len(alerts)} alerts")
    display_alert_list(filtered_alerts)

def create_alert_notification(alert: Dict[str, Any]) -> str:
    """Create formatted notification message for an alert"""
    severity = alert.get('severity', 'INFO')
    alert_type = alert.get('alert_type', 'Unknown')
    engine_id = alert.get('engine_id', 'N/A')
    message = alert.get('message', 'No details available')
    
    notification = f"""
🚨 AIRCRAFT ENGINE ALERT 🚨

Severity: {severity}
Alert Type: {alert_type}
Engine: {engine_id}
Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Details: {message}

Immediate attention required for {severity.lower()} level alerts.
"""
    
    return notification

class AlertHistoryManager:
    """Manages alert history and analytics"""
    
    def __init__(self):
        self.alert_history = []
    
    def add_alert(self, alert: Dict[str, Any]):
        """Add alert to history"""
        alert_with_id = alert.copy()
        alert_with_id['added_to_history'] = datetime.now()
        self.alert_history.append(alert_with_id)
    
    def get_alert_statistics(self, days: int = 30) -> Dict[str, Any]:
        """Get alert statistics for the specified period"""
        cutoff_date = datetime.now() - timedelta(days=days)
        recent_alerts = [alert for alert in self.alert_history 
                        if alert.get('timestamp', datetime.min) > cutoff_date]
        
        stats = {
            'total_alerts': len(recent_alerts),
            'by_severity': {},
            'by_type': {},
            'by_engine': {},
            'avg_alerts_per_day': len(recent_alerts) / days
        }
        
        for alert in recent_alerts:
            # Count by severity
            severity = alert.get('severity', 'INFO')
            stats['by_severity'][severity] = stats['by_severity'].get(severity, 0) + 1
            
            # Count by type
            alert_type = alert.get('alert_type', 'Unknown')
            stats['by_type'][alert_type] = stats['by_type'].get(alert_type, 0) + 1
            
            # Count by engine
            engine_id = alert.get('engine_id', 'N/A')
            stats['by_engine'][engine_id] = stats['by_engine'].get(engine_id, 0) + 1
        
        return stats
    
    def clear_old_alerts(self, days: int = 90):
        """Clear alerts older than specified days"""
        cutoff_date = datetime.now() - timedelta(days=days)
        self.alert_history = [alert for alert in self.alert_history 
                             if alert.get('timestamp', datetime.min) > cutoff_date]

# Global alert system instance
alert_system = AlertSystem()
alert_history = AlertHistoryManager()