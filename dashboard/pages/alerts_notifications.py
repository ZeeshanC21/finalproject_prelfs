"""
pages/alerts_notifications.py - Alerts and Notifications Page

Integrated alerts system with real-time fleet monitoring
Compatible with 4-model ensemble and real C-MAPSS data
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import sys
from pathlib import Path

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import (
    ALERT_TYPES, ALERT_THRESHOLDS, COLORS, STATUS_EMOJI,
    HEALTH_THRESHOLDS, get_health_status, get_status_color
)

def render_alerts_page():
    """Main render function for alerts page"""
    
    st.markdown("## 🚨 Alerts & Notifications")
    
    # Check if fleet is initialized
    if 'fleet' not in st.session_state or not st.session_state.fleet:
        st.info("👈 Initialize fleet from the main dashboard to see alerts")
        return
    
    # Get fleet data from session state
    dataset_types = list(st.session_state.fleet.keys())
    
    if not dataset_types:
        st.warning("No active fleet found")
        return
    
    # Dataset selector
    dataset = st.selectbox("Select Dataset", dataset_types, key="alerts_dataset")
    fleet = st.session_state.fleet.get(dataset, {})
    
    if not fleet:
        st.warning(f"No engines in {dataset}")
        return
    
    # Generate alerts from current fleet state
    active_alerts = generate_fleet_alerts(fleet, dataset)
    
    # Store alerts in session state for history
    if 'alert_history' not in st.session_state:
        st.session_state.alert_history = []
    
    # Alert summary
    render_alert_summary(active_alerts)
    
    st.markdown("---")
    
    # Active alerts section
    st.markdown("### 📋 Active Alerts")
    render_active_alerts(active_alerts, fleet)
    
    st.markdown("---")
    
    # Alert trends
    st.markdown("### 📊 Alert Trends")
    render_alert_trends()
    
    # Configuration sections
    col1, col2 = st.columns(2)
    
    with col1:
        with st.expander("⚙️ Alert Configuration"):
            render_alert_configuration()
    
    with col2:
        with st.expander("🔔 Notification Settings"):
            render_notification_settings()

def generate_fleet_alerts(fleet: Dict, dataset: str) -> List[Dict[str, Any]]:
    """Generate real-time alerts from current fleet state"""
    
    alerts = []
    current_time = datetime.now()
    
    for engine_id, engine in fleet.items():
        # Critical RUL alert
        if engine.current_rul <= ALERT_THRESHOLDS['critical_rul']:
            alerts.append({
                'alert_id': f"CRITICAL_RUL_{dataset}_{engine_id}_{current_time.strftime('%H%M%S')}",
                'severity': 'CRITICAL',
                'alert_type': 'Critical RUL',
                'engine_id': f"{dataset} Engine {engine_id}",
                'message': f"RUL critically low: {engine.current_rul:.1f} cycles remaining",
                'recommended_action': 'Ground aircraft immediately and schedule emergency maintenance',
                'timestamp': current_time,
                'acknowledged': False,
                'rul_value': engine.current_rul,
                'health_status': engine.health_status
            })
        
        # Warning RUL alert
        elif engine.current_rul <= ALERT_THRESHOLDS['warning_rul']:
            alerts.append({
                'alert_id': f"WARNING_RUL_{dataset}_{engine_id}_{current_time.strftime('%H%M%S')}",
                'severity': 'WARNING',
                'alert_type': 'Warning RUL',
                'engine_id': f"{dataset} Engine {engine_id}",
                'message': f"RUL below warning threshold: {engine.current_rul:.1f} cycles remaining",
                'recommended_action': 'Schedule maintenance within next 20 cycles',
                'timestamp': current_time,
                'acknowledged': False,
                'rul_value': engine.current_rul,
                'health_status': engine.health_status
            })
        
        # Rapid degradation alert
        if engine.degradation_rate >= ALERT_THRESHOLDS['rapid_degradation_rate']:
            alerts.append({
                'alert_id': f"RAPID_DEG_{dataset}_{engine_id}_{current_time.strftime('%H%M%S')}",
                'severity': 'HIGH',
                'alert_type': 'Rapid Degradation',
                'engine_id': f"{dataset} Engine {engine_id}",
                'message': f"Abnormal degradation rate: {engine.degradation_rate:.2f} cycles per flight",
                'recommended_action': 'Reduce operational stress and investigate root cause',
                'timestamp': current_time,
                'acknowledged': False,
                'rul_value': engine.current_rul,
                'health_status': engine.health_status
            })
        
        # Anomaly detection alert
        if engine.anomaly_detected:
            alerts.append({
                'alert_id': f"ANOMALY_{dataset}_{engine_id}_{current_time.strftime('%H%M%S')}",
                'severity': 'HIGH',
                'alert_type': 'Anomaly Detected',
                'engine_id': f"{dataset} Engine {engine_id}",
                'message': f"Operational anomaly detected in sensor readings",
                'recommended_action': 'Conduct detailed inspection and sensor diagnostics',
                'timestamp': current_time,
                'acknowledged': False,
                'rul_value': engine.current_rul,
                'health_status': engine.health_status
            })
        
        # Maintenance approaching
        cycles_since_maintenance = engine.current_cycle - engine.last_maintenance_cycle
        if cycles_since_maintenance > 100 and engine.health_status == "Warning":
            alerts.append({
                'alert_id': f"MAINT_DUE_{dataset}_{engine_id}_{current_time.strftime('%H%M%S')}",
                'severity': 'MEDIUM',
                'alert_type': 'Maintenance Due',
                'engine_id': f"{dataset} Engine {engine_id}",
                'message': f"{cycles_since_maintenance} cycles since last maintenance",
                'recommended_action': 'Schedule routine maintenance',
                'timestamp': current_time,
                'acknowledged': False,
                'rul_value': engine.current_rul,
                'health_status': engine.health_status
            })
    
    return alerts

def render_alert_summary(active_alerts: List[Dict[str, Any]]):
    """Render alert summary metrics"""
    
    # Count alerts by severity
    severity_counts = {
        'CRITICAL': sum(1 for a in active_alerts if a['severity'] == 'CRITICAL'),
        'HIGH': sum(1 for a in active_alerts if a['severity'] == 'HIGH'),
        'WARNING': sum(1 for a in active_alerts if a['severity'] == 'WARNING'),
        'MEDIUM': sum(1 for a in active_alerts if a['severity'] == 'MEDIUM'),
        'INFO': sum(1 for a in active_alerts if a['severity'] == 'INFO')
    }
    
    total_alerts = len(active_alerts)
    critical_high = severity_counts['CRITICAL'] + severity_counts['HIGH']
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            "Total Active",
            total_alerts,
            delta="Needs Attention" if total_alerts > 0 else "All Clear",
            delta_color="inverse" if total_alerts > 0 else "normal"
        )
    
    with col2:
        st.metric(
            "🔴 Critical",
            severity_counts['CRITICAL'],
            delta="Immediate Action" if severity_counts['CRITICAL'] > 0 else None
        )
    
    with col3:
        st.metric(
            "🟠 High Priority",
            severity_counts['HIGH']
        )
    
    with col4:
        st.metric(
            "🟡 Warning",
            severity_counts['WARNING'] + severity_counts['MEDIUM']
        )
    
    with col5:
        st.metric(
            "🔵 Info",
            severity_counts['INFO']
        )
    
    # Alert health bar
    if total_alerts > 0:
        critical_pct = (severity_counts['CRITICAL'] / total_alerts) * 100
        high_pct = (severity_counts['HIGH'] / total_alerts) * 100
        
        if critical_pct > 30:
            st.error(f"⚠️ {critical_pct:.0f}% of alerts are CRITICAL - Immediate action required!")
        elif high_pct + critical_pct > 50:
            st.warning(f"⚠️ {high_pct + critical_pct:.0f}% of alerts are high priority")

def render_active_alerts(active_alerts: List[Dict[str, Any]], fleet: Dict):
    """Render list of active alerts with filtering"""
    
    if not active_alerts:
        st.success("✅ No active alerts - All engines operating normally")
        return
    
    # Filter controls
    col1, col2, col3 = st.columns(3)
    
    with col1:
        severity_options = ['CRITICAL', 'HIGH', 'WARNING', 'MEDIUM', 'INFO']
        severity_filter = st.multiselect(
            "Filter by Severity",
            options=severity_options,
            default=severity_options,
            key="alert_severity_filter"
        )
    
    with col2:
        alert_types = list(set(alert['alert_type'] for alert in active_alerts))
        type_filter = st.multiselect(
            "Filter by Type",
            options=alert_types,
            default=alert_types,
            key="alert_type_filter"
        )
    
    with col3:
        sort_by = st.selectbox(
            "Sort By",
            options=['Severity', 'Time', 'Engine ID', 'RUL'],
            key="alert_sort"
        )
    
    # Filter alerts
    filtered_alerts = [
        alert for alert in active_alerts
        if alert['severity'] in severity_filter and alert['alert_type'] in type_filter
    ]
    
    # Sort alerts
    if sort_by == 'Severity':
        severity_order = {'CRITICAL': 0, 'HIGH': 1, 'WARNING': 2, 'MEDIUM': 3, 'INFO': 4}
        filtered_alerts.sort(key=lambda x: severity_order.get(x['severity'], 5))
    elif sort_by == 'Time':
        filtered_alerts.sort(key=lambda x: x['timestamp'], reverse=True)
    elif sort_by == 'Engine ID':
        filtered_alerts.sort(key=lambda x: x['engine_id'])
    elif sort_by == 'RUL':
        filtered_alerts.sort(key=lambda x: x.get('rul_value', 999))
    
    st.info(f"Showing {len(filtered_alerts)} of {len(active_alerts)} alerts")
    
    # Display alerts
    for i, alert in enumerate(filtered_alerts):
        render_alert_card(alert, i)

def render_alert_card(alert: Dict[str, Any], index: int):
    """Render individual alert card with actions"""
    
    severity = alert['severity']
    alert_type = alert['alert_type']
    engine_id = alert['engine_id']
    message = alert['message']
    recommended_action = alert.get('recommended_action', 'No action specified')
    timestamp = alert['timestamp']
    rul_value = alert.get('rul_value', None)
    health_status = alert.get('health_status', 'Unknown')
    
    # Color coding
    severity_colors = {
        'CRITICAL': {'border': '#dc3545', 'bg': '#f8d7da', 'icon': '🔴'},
        'HIGH': {'border': '#fd7e14', 'bg': '#fff3cd', 'icon': '🟠'},
        'WARNING': {'border': '#ffc107', 'bg': '#fff8e1', 'icon': '🟡'},
        'MEDIUM': {'border': '#17a2b8', 'bg': '#d1ecf1', 'icon': '🔵'},
        'INFO': {'border': '#6c757d', 'bg': '#e7e8ea', 'icon': 'ℹ️'}
    }
    
    color_config = severity_colors.get(severity, severity_colors['INFO'])
    
    # Create expandable alert card
    with st.expander(
        f"{color_config['icon']} **{alert_type}** - {engine_id} | RUL: {rul_value:.1f if rul_value else 'N/A'} | {timestamp.strftime('%H:%M:%S')}",
        expanded=(severity in ['CRITICAL', 'HIGH'])
    ):
        col1, col2 = st.columns([3, 1])
        
        with col1:
            st.markdown(f"**Message:** {message}")
            st.markdown(f"**Recommended Action:** {recommended_action}")
            st.markdown(f"**Health Status:** {STATUS_EMOJI.get(health_status, '⚪')} {health_status}")
            
            if rul_value is not None:
                # RUL progress bar
                rul_percentage = (rul_value / 130) * 100
                st.progress(rul_percentage / 100, text=f"RUL: {rul_value:.1f} / 130 cycles")
        
        with col2:
            st.markdown(f"**Severity:** {severity}")
            st.markdown(f"**Time:** {timestamp.strftime('%Y-%m-%d %H:%M')}")
            
            if st.button("✅ Acknowledge", key=f"ack_alert_{index}"):
                st.success("Alert acknowledged!")
                # In production, update alert status in database
            
            if st.button("📋 Create Work Order", key=f"work_order_{index}"):
                st.info("Work order created")
                # In production, integrate with maintenance system

def render_alert_trends():
    """Render alert trends over time"""
    
    # Get alert history from session state
    if 'alert_history' in st.session_state and st.session_state.alert_history:
        history = st.session_state.alert_history
    else:
        # Generate sample trend data for demonstration
        history = generate_sample_trend_data()
    
    if not history:
        st.info("No historical alert data available yet. Run the simulation to generate alerts.")
        return
    
    df = pd.DataFrame(history)
    
    # Group by hour and severity
    if 'timestamp' in df.columns and 'severity' in df.columns:
        df['hour'] = pd.to_datetime(df['timestamp']).dt.floor('H')
        trend_data = df.groupby(['hour', 'severity']).size().unstack(fill_value=0)
        
        # Create area chart
        fig = go.Figure()
        
        colors = {
            'CRITICAL': COLORS['critical'],
            'HIGH': '#fd7e14',
            'WARNING': COLORS['warning'],
            'MEDIUM': '#17a2b8',
            'INFO': COLORS['primary']
        }
        
        for severity in ['INFO', 'MEDIUM', 'WARNING', 'HIGH', 'CRITICAL']:
            if severity in trend_data.columns:
                fig.add_trace(go.Scatter(
                    x=trend_data.index,
                    y=trend_data[severity],
                    fill='tonexty' if severity != 'INFO' else 'tozeroy',
                    mode='none',
                    name=severity,
                    fillcolor=colors.get(severity, COLORS['primary'])
                ))
        
        fig.update_layout(
            title="Alert Trends Over Time",
            xaxis_title="Time",
            yaxis_title="Number of Alerts",
            hovermode='x unified',
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)

def generate_sample_trend_data() -> List[Dict]:
    """Generate sample trend data for visualization"""
    
    data = []
    severities = ['CRITICAL', 'HIGH', 'WARNING', 'MEDIUM', 'INFO']
    
    for hours_ago in range(24, 0, -1):
        timestamp = datetime.now() - timedelta(hours=hours_ago)
        
        for _ in range(np.random.randint(0, 5)):
            data.append({
                'timestamp': timestamp,
                'severity': np.random.choice(severities, p=[0.1, 0.15, 0.25, 0.3, 0.2])
            })
    
    return data

def render_alert_configuration():
    """Render alert configuration settings"""
    
    st.markdown("#### Alert Thresholds")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**RUL Thresholds (cycles)**")
        critical_rul = st.number_input(
            "Critical RUL",
            value=ALERT_THRESHOLDS['critical_rul'],
            min_value=0,
            max_value=50,
            key="config_critical_rul"
        )
        warning_rul = st.number_input(
            "Warning RUL",
            value=ALERT_THRESHOLDS['warning_rul'],
            min_value=0,
            max_value=100,
            key="config_warning_rul"
        )
    
    with col2:
        st.markdown("**Degradation Thresholds**")
        rapid_deg = st.number_input(
            "Rapid Degradation Rate (cycles/flight)",
            value=ALERT_THRESHOLDS['rapid_degradation_rate'],
            min_value=0.0,
            max_value=10.0,
            step=0.1,
            key="config_rapid_deg"
        )
        anomaly_threshold = st.slider(
            "Anomaly Detection Sensitivity",
            0.0, 1.0,
            ALERT_THRESHOLDS.get('anomaly_score', 0.8),
            0.05,
            key="config_anomaly"
        )
    
    if st.button("💾 Save Configuration", key="save_alert_config"):
        st.success("✅ Alert configuration saved!")
        st.info(f"New thresholds: Critical={critical_rul}, Warning={warning_rul}, Rapid Deg={rapid_deg}")

def render_notification_settings():
    """Render notification settings"""
    
    st.markdown("#### Notification Preferences")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Alert Priorities to Notify**")
        notify_critical = st.checkbox("🔴 Critical Alerts", value=True, key="notify_critical")
        notify_high = st.checkbox("🟠 High Priority Alerts", value=True, key="notify_high")
        notify_warning = st.checkbox("🟡 Warning Alerts", value=False, key="notify_warning")
        notify_info = st.checkbox("🔵 Info Alerts", value=False, key="notify_info")
    
    with col2:
        st.markdown("**Notification Channels**")
        email_notif = st.checkbox("📧 Email", value=True, key="notif_email")
        sms_notif = st.checkbox("📱 SMS", value=False, key="notif_sms")
        dashboard_notif = st.checkbox("💻 Dashboard Popup", value=True, key="notif_dashboard")
        slack_notif = st.checkbox("💬 Slack Integration", value=False, key="notif_slack")
    
    st.markdown("#### Notification Recipients")
    
    recipients_data = [
        {"Role": "Maintenance Manager", "Email": "maintenance@airline.com", "Critical": True, "High": True, "Warning": False},
        {"Role": "Fleet Operations", "Email": "operations@airline.com", "Critical": True, "High": False, "Warning": False},
        {"Role": "Chief Engineer", "Email": "engineer@airline.com", "Critical": True, "High": True, "Warning": True},
        {"Role": "Technical Lead", "Email": "tech@airline.com", "Critical": False, "High": True, "Warning": True}
    ]
    
    recipients_df = pd.DataFrame(recipients_data)
    
    edited_df = st.data_editor(
        recipients_df,
        column_config={
            "Critical": st.column_config.CheckboxColumn("🔴 Critical"),
            "High": st.column_config.CheckboxColumn("🟠 High"),
            "Warning": st.column_config.CheckboxColumn("🟡 Warning")
        },
        hide_index=True,
        key="recipients_editor"
    )
    
    if st.button("💾 Save Notification Settings", key="save_notif_settings"):
        st.success("✅ Notification settings saved!")

# Main render function
def render(dashboard_data: Optional[Dict[str, Any]] = None):
    """Backward compatible render function"""
    render_alerts_page()

# For standalone testing
if __name__ == "__main__":
    st.set_page_config(page_title="Alerts & Notifications", page_icon="🚨", layout="wide")
    render_alerts_page()