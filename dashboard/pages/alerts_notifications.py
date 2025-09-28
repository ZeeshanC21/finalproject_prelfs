"""
pages/alerts_notifications.py - Alerts and Notifications Page

Displays active alerts, alert history, and notification management
for the aircraft engine predictive maintenance system.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from typing import Dict, List, Any

from config.settings import config

def render(dashboard_data: Dict[str, Any]):
    """Render the alerts and notifications page"""
    
    st.header("🚨 Alerts & Notifications")
    
    # Extract alert data
    active_alerts = dashboard_data.get('active_alerts', [])
    fleet_health = dashboard_data.get('fleet_health', {})
    
    # Alert summary
    render_alert_summary(active_alerts)
    
    # Active alerts section
    st.subheader("Active Alerts")
    render_active_alerts(active_alerts, fleet_health)
    
    # Alert trends
    st.subheader("Alert Trends")
    render_alert_trends()
    
    # Alert configuration
    with st.expander("Alert Configuration"):
        render_alert_configuration()
    
    # Notification settings
    with st.expander("Notification Settings"):
        render_notification_settings()

def render_alert_summary(active_alerts: List[Dict[str, Any]]):
    """Render alert summary metrics"""
    
    # Count alerts by severity
    severity_counts = {'CRITICAL': 0, 'WARNING': 0, 'CAUTION': 0, 'INFO': 0}
    
    for alert in active_alerts:
        severity = alert.get('severity', 'INFO').upper()
        if severity in severity_counts:
            severity_counts[severity] += 1
    
    # Generate some sample alerts if none exist
    if not active_alerts:
        severity_counts = {
            'CRITICAL': np.random.randint(0, 3),
            'WARNING': np.random.randint(2, 8),
            'CAUTION': np.random.randint(5, 15),
            'INFO': np.random.randint(10, 25)
        }
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        total_alerts = sum(severity_counts.values())
        st.metric("Total Active", total_alerts)
    
    with col2:
        critical = severity_counts['CRITICAL']
        st.metric("Critical", critical, delta="High Priority" if critical > 0 else None)
    
    with col3:
        warnings = severity_counts['WARNING']  
        st.metric("Warning", warnings)
    
    with col4:
        cautions = severity_counts['CAUTION']
        st.metric("Caution", cautions)
    
    with col5:
        info = severity_counts['INFO']
        st.metric("Info", info)

def render_active_alerts(active_alerts: List[Dict[str, Any]], fleet_health: Dict[str, Any]):
    """Render list of active alerts"""
    
    # Generate sample alerts if none exist
    if not active_alerts:
        active_alerts = generate_sample_alerts(fleet_health)
    
    if not active_alerts:
        st.info("No active alerts")
        return
    
    # Filter controls
    col1, col2, col3 = st.columns(3)
    
    with col1:
        severity_filter = st.multiselect(
            "Filter by Severity",
            options=['CRITICAL', 'WARNING', 'CAUTION', 'INFO'],
            default=['CRITICAL', 'WARNING', 'CAUTION', 'INFO']
        )
    
    with col2:
        alert_types = list(set(alert.get('alert_type', 'Unknown') for alert in active_alerts))
        type_filter = st.multiselect(
            "Filter by Type",
            options=alert_types,
            default=alert_types
        )
    
    with col3:
        show_acknowledged = st.checkbox("Show Acknowledged", value=True)
    
    # Filter alerts
    filtered_alerts = []
    for alert in active_alerts:
        if (alert.get('severity', 'INFO') in severity_filter and 
            alert.get('alert_type', 'Unknown') in type_filter and
            (show_acknowledged or not alert.get('acknowledged', False))):
            filtered_alerts.append(alert)
    
    # Sort by severity and timestamp
    severity_order = {'CRITICAL': 0, 'WARNING': 1, 'CAUTION': 2, 'INFO': 3}
    filtered_alerts.sort(key=lambda x: (severity_order.get(x.get('severity', 'INFO'), 4), 
                                       x.get('timestamp', datetime.now())))
    
    # Display alerts
    for i, alert in enumerate(filtered_alerts):
        render_alert_card(alert, i)

def render_alert_card(alert: Dict[str, Any], index: int):
    """Render individual alert card"""
    
    severity = alert.get('severity', 'INFO')
    alert_type = alert.get('alert_type', 'Unknown')
    engine_id = alert.get('engine_id', 'N/A')
    message = alert.get('message', 'No details available')
    timestamp = alert.get('timestamp', datetime.now())
    acknowledged = alert.get('acknowledged', False)
    
    # Choose color based on severity
    if severity == 'CRITICAL':
        border_color = "#ff4444"
        bg_color = "#ffe6e6"
        icon = "🔴"
    elif severity == 'WARNING':
        border_color = "#ffb300"
        bg_color = "#fff8e1"
        icon = "🟡"
    elif severity == 'CAUTION':
        border_color = "#ffa726"
        bg_color = "#fff3e0"
        icon = "🟠"
    else:
        border_color = "#2196f3"
        bg_color = "#e3f2fd"
        icon = "🔵"
    
    # Create alert container
    container = st.container()
    
    with container:
        st.markdown(f"""
        <div style="border-left: 4px solid {border_color}; 
                    background-color: {bg_color}; 
                    padding: 1rem; 
                    margin: 0.5rem 0; 
                    border-radius: 0 8px 8px 0;
                    opacity: 0.7;" class="{'acknowledged' if acknowledged else ''}">
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns([0.5, 2, 1, 1])
        
        with col1:
            st.write(icon)
        
        with col2:
            st.write(f"**{alert_type}** - Engine {engine_id}")
            st.write(message)
            
        with col3:
            st.write(f"**{severity}**")
            st.write(f"{timestamp.strftime('%H:%M:%S')}")
            
        with col4:
            if not acknowledged:
                if st.button(f"Acknowledge", key=f"ack_{index}"):
                    st.success(f"Alert acknowledged")
                    # In real implementation, this would update the alert status
            else:
                st.write("✓ Acknowledged")

def render_alert_trends():
    """Render alert trends over time"""
    
    # Generate sample trend data
    dates = pd.date_range(start=datetime.now() - timedelta(days=7), end=datetime.now(), freq='H')
    
    trend_data = []
    for date in dates:
        trend_data.append({
            'timestamp': date,
            'critical': max(0, np.random.poisson(0.5)),
            'warning': max(0, np.random.poisson(2)),
            'caution': max(0, np.random.poisson(4)),
            'info': max(0, np.random.poisson(8))
        })
    
    df = pd.DataFrame(trend_data)
    
    # Create stacked area chart
    fig = go.Figure()
    
    colors = {'critical': '#ff4444', 'warning': '#ffb300', 'caution': '#ffa726', 'info': '#2196f3'}
    
    for severity in ['info', 'caution', 'warning', 'critical']:
        fig.add_trace(go.Scatter(
            x=df['timestamp'],
            y=df[severity],
            fill='tonexty' if severity != 'info' else 'tozeroy',
            mode='none',
            name=severity.capitalize(),
            line=dict(color=colors[severity]),
            fillcolor=colors[severity]
        ))
    
    fig.update_layout(
        title="Alert Trends (Last 7 Days)",
        xaxis_title="Time",
        yaxis_title="Number of Alerts",
        hovermode='x unified',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)

def render_alert_configuration():
    """Render alert configuration settings"""
    
    st.subheader("Alert Thresholds")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**RUL Thresholds**")
        critical_rul = st.number_input("Critical RUL", value=20, min_value=0, max_value=200)
        warning_rul = st.number_input("Warning RUL", value=50, min_value=0, max_value=200)
        caution_rul = st.number_input("Caution RUL", value=100, min_value=0, max_value=200)
    
    with col2:
        st.write("**Anomaly Thresholds**")
        critical_anomaly = st.slider("Critical Anomaly Score", 0.0, 1.0, 0.9, 0.01)
        warning_anomaly = st.slider("Warning Anomaly Score", 0.0, 1.0, 0.7, 0.01)
        caution_anomaly = st.slider("Caution Anomaly Score", 0.0, 1.0, 0.5, 0.01)
    
    if st.button("Update Thresholds"):
        st.success("Alert thresholds updated successfully!")
        # In real implementation, this would update the configuration

def render_notification_settings():
    """Render notification settings"""
    
    st.subheader("Notification Preferences")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Alert Types to Notify**")
        notify_critical = st.checkbox("Critical Alerts", value=True)
        notify_warning = st.checkbox("Warning Alerts", value=True)
        notify_caution = st.checkbox("Caution Alerts", value=False)
        notify_info = st.checkbox("Info Alerts", value=False)
    
    with col2:
        st.write("**Notification Methods**")
        email_notifications = st.checkbox("Email Notifications", value=True)
        sms_notifications = st.checkbox("SMS Notifications", value=False)
        push_notifications = st.checkbox("Push Notifications", value=True)
        dashboard_popup = st.checkbox("Dashboard Popups", value=True)
    
    st.write("**Notification Recipients**")
    
    recipients_data = [
        {"Role": "Maintenance Manager", "Email": "maintenance@airline.com", "SMS": "+1-555-0101", "Critical": True, "Warning": True},
        {"Role": "Fleet Operations", "Email": "operations@airline.com", "SMS": "+1-555-0102", "Critical": True, "Warning": False},
        {"Role": "Chief Engineer", "Email": "engineer@airline.com", "SMS": "+1-555-0103", "Critical": True, "Warning": True},
    ]
    
    recipients_df = pd.DataFrame(recipients_data)
    
    edited_df = st.data_editor(
        recipients_df,
        column_config={
            "Critical": st.column_config.CheckboxColumn("Critical Alerts"),
            "Warning": st.column_config.CheckboxColumn("Warning Alerts"),
        },
        hide_index=True,
    )
    
    if st.button("Save Notification Settings"):
        st.success("Notification settings saved successfully!")

def generate_sample_alerts(fleet_health: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate sample alerts for demonstration"""
    
    sample_alerts = []
    
    # Get some engine IDs from fleet data
    engine_ids = list(fleet_health.keys())[:5] if fleet_health else ['FD001_engine_1', 'FD002_engine_3', 'FD003_engine_2']
    
    alert_templates = [
        {
            'alert_type': 'Low RUL Warning',
            'severity': 'CRITICAL',
            'message': 'Remaining Useful Life below critical threshold (15 cycles)'
        },
        {
            'alert_type': 'Anomaly Detection',
            'severity': 'WARNING', 
            'message': 'Unusual sensor pattern detected in temperature readings'
        },
        {
            'alert_type': 'Maintenance Due',
            'severity': 'CAUTION',
            'message': 'Scheduled maintenance window approaching in 3 days'
        },
        {
            'alert_type': 'Performance Degradation',
            'severity': 'WARNING',
            'message': 'Engine efficiency decreased by 5% over last week'
        },
        {
            'alert_type': 'Sensor Malfunction',
            'severity': 'INFO',
            'message': 'Pressure sensor P30 showing intermittent readings'
        }
    ]
    
    for i, template in enumerate(alert_templates):
        if i < len(engine_ids):
            alert = template.copy()
            alert.update({
                'engine_id': engine_ids[i],
                'timestamp': datetime.now() - timedelta(hours=i),
                'acknowledged': np.random.choice([True, False], p=[0.3, 0.7]),
                'alert_id': f"ALERT_{datetime.now().strftime('%Y%m%d')}_{i:03d}"
            })
            sample_alerts.append(alert)
    
    return sample_alerts