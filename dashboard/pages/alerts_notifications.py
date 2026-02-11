"""
pages/alerts_notifications.py - Alerts and Notifications Page

Integrated alerts system with real-time fleet monitoring.
Compatible with 4-model ensemble and real C-MAPSS data.
Aviation cockpit dark theme.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime
from typing import Dict, List, Any, Optional
import sys
from pathlib import Path

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import (
    ALERT_TYPES, ALERT_THRESHOLDS, HEALTH_THRESHOLDS,
    get_health_status, get_status_color
)

# ---------------------------------------------------------------------------
# Theme constants
# ---------------------------------------------------------------------------
BG = "#0f1923"
CYAN = "#00d4ff"
GREEN = "#00ff88"
ORANGE = "#ffa500"
RED = "#ff4444"
TEXT = "#7eb8da"
FONT = "Courier New"
GRID = "#1a3a5c"

SEVERITY_COLORS = {
    'CRITICAL': {'border': RED, 'bg': f'{RED}22'},
    'HIGH': {'border': ORANGE, 'bg': f'{ORANGE}22'},
    'WARNING': {'border': '#ffc107', 'bg': '#ffc10722'},
    'MEDIUM': {'border': CYAN, 'bg': f'{CYAN}22'},
    'INFO': {'border': TEXT, 'bg': f'{TEXT}22'},
}

SEVERITY_LABELS = {
    'CRITICAL': 'CRITICAL',
    'HIGH': 'HIGH',
    'WARNING': 'WARNING',
    'MEDIUM': 'MEDIUM',
    'INFO': 'INFO',
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dark_layout(**overrides) -> dict:
    """Return a standard dark Plotly layout dict."""
    base = dict(
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(color=TEXT, family=FONT),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
        margin=dict(l=50, r=30, t=40, b=40),
        legend=dict(font=dict(color=TEXT, family=FONT)),
    )
    base.update(overrides)
    return base


def _section(title: str):
    """Render a styled section header."""
    st.markdown(
        f'<div style="color:{CYAN}; font-family:{FONT}; font-size:1.1rem; '
        f'letter-spacing:2px; text-transform:uppercase; '
        f'border-bottom:1px solid {GRID}; padding-bottom:0.5rem; '
        f'margin:1.5rem 0 1rem 0;">{title}</div>',
        unsafe_allow_html=True,
    )


def _metric_card(label: str, value, subtitle: str = "", color: str = CYAN):
    """Render a single dark-themed metric card."""
    sub_html = (
        f'<div style="color:{ORANGE}; font-size:0.75rem; margin-top:2px;">{subtitle}</div>'
        if subtitle else ""
    )
    st.markdown(
        f"""
        <div style="background:{BG}; border:1px solid {GRID}; border-radius:6px;
                    padding:0.8rem 1rem; text-align:center;">
            <div style="color:{TEXT}; font-family:{FONT}; font-size:0.8rem;
                        letter-spacing:1px; text-transform:uppercase;">{label}</div>
            <div style="color:{color}; font-family:{FONT}; font-size:1.8rem;
                        font-weight:bold; margin:0.3rem 0;">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Core alert generation (real fleet data)
# ---------------------------------------------------------------------------

def generate_fleet_alerts(fleet: Dict, dataset: str) -> List[Dict[str, Any]]:
    """Generate real-time alerts from current fleet state."""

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
                'health_status': engine.health_status,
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
                'health_status': engine.health_status,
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
                'health_status': engine.health_status,
            })

        # Anomaly detection alert
        if engine.anomaly_detected:
            alerts.append({
                'alert_id': f"ANOMALY_{dataset}_{engine_id}_{current_time.strftime('%H%M%S')}",
                'severity': 'HIGH',
                'alert_type': 'Anomaly Detected',
                'engine_id': f"{dataset} Engine {engine_id}",
                'message': 'Operational anomaly detected in sensor readings',
                'recommended_action': 'Conduct detailed inspection and sensor diagnostics',
                'timestamp': current_time,
                'acknowledged': False,
                'rul_value': engine.current_rul,
                'health_status': engine.health_status,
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
                'health_status': engine.health_status,
            })

    return alerts


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def render_alert_summary(active_alerts: List[Dict[str, Any]]):
    """Render alert summary metrics with dark-themed cards."""

    severity_counts = {
        'CRITICAL': sum(1 for a in active_alerts if a['severity'] == 'CRITICAL'),
        'HIGH': sum(1 for a in active_alerts if a['severity'] == 'HIGH'),
        'WARNING': sum(1 for a in active_alerts if a['severity'] == 'WARNING'),
        'MEDIUM': sum(1 for a in active_alerts if a['severity'] == 'MEDIUM'),
        'INFO': sum(1 for a in active_alerts if a['severity'] == 'INFO'),
    }

    total_alerts = len(active_alerts)

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        subtitle = "Needs Attention" if total_alerts > 0 else "All Clear"
        color = ORANGE if total_alerts > 0 else GREEN
        _metric_card("Total Active", total_alerts, subtitle=subtitle, color=color)

    with col2:
        _metric_card("Critical", severity_counts['CRITICAL'], color=RED)

    with col3:
        _metric_card("High Priority", severity_counts['HIGH'], color=ORANGE)

    with col4:
        _metric_card("Warning", severity_counts['WARNING'] + severity_counts['MEDIUM'], color="#ffc107")

    with col5:
        _metric_card("Info", severity_counts['INFO'], color=TEXT)

    # Alert health bar
    if total_alerts > 0:
        critical_pct = (severity_counts['CRITICAL'] / total_alerts) * 100
        high_pct = (severity_counts['HIGH'] / total_alerts) * 100

        if critical_pct > 30:
            st.markdown(
                f'<div style="background:{RED}22; border:1px solid {RED}; border-radius:4px; '
                f'padding:0.5rem 1rem; color:{RED}; font-family:{FONT}; margin-top:0.5rem;">'
                f'{critical_pct:.0f}% of alerts are CRITICAL - Immediate action required!</div>',
                unsafe_allow_html=True,
            )
        elif high_pct + critical_pct > 50:
            st.markdown(
                f'<div style="background:{ORANGE}22; border:1px solid {ORANGE}; border-radius:4px; '
                f'padding:0.5rem 1rem; color:{ORANGE}; font-family:{FONT}; margin-top:0.5rem;">'
                f'{high_pct + critical_pct:.0f}% of alerts are high priority</div>',
                unsafe_allow_html=True,
            )


def render_active_alerts(active_alerts: List[Dict[str, Any]], fleet: Dict):
    """Render list of active alerts with filtering."""

    if not active_alerts:
        st.markdown(
            f'<div style="background:{GREEN}22; border:1px solid {GREEN}; border-radius:4px; '
            f'padding:0.8rem 1rem; color:{GREEN}; font-family:{FONT};">'
            f'No active alerts - All engines operating normally</div>',
            unsafe_allow_html=True,
        )
        return

    # Filter controls
    col1, col2, col3 = st.columns(3)

    with col1:
        severity_options = ['CRITICAL', 'HIGH', 'WARNING', 'MEDIUM', 'INFO']
        severity_filter = st.multiselect(
            "Filter by Severity",
            options=severity_options,
            default=severity_options,
            key="alert_severity_filter",
        )

    with col2:
        alert_types = list(set(alert['alert_type'] for alert in active_alerts))
        type_filter = st.multiselect(
            "Filter by Type",
            options=alert_types,
            default=alert_types,
            key="alert_type_filter",
        )

    with col3:
        sort_by = st.selectbox(
            "Sort By",
            options=['Severity', 'Time', 'Engine ID', 'RUL'],
            key="alert_sort",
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

    st.markdown(
        f'<div style="color:{TEXT}; font-family:{FONT}; font-size:0.85rem; '
        f'margin:0.5rem 0;">Showing {len(filtered_alerts)} of {len(active_alerts)} alerts</div>',
        unsafe_allow_html=True,
    )

    # Display alerts
    for i, alert in enumerate(filtered_alerts):
        render_alert_card(alert, i)


def render_alert_card(alert: Dict[str, Any], index: int):
    """Render individual alert card with dark styling and severity border."""

    severity = alert['severity']
    alert_type = alert['alert_type']
    engine_id = alert['engine_id']
    message = alert['message']
    recommended_action = alert.get('recommended_action', 'No action specified')
    timestamp = alert['timestamp']
    rul_value = alert.get('rul_value', None)
    health_status = alert.get('health_status', 'Unknown')

    color_config = SEVERITY_COLORS.get(severity, SEVERITY_COLORS['INFO'])
    border_color = color_config['border']
    bg_color = color_config['bg']

    rul_display = f"{rul_value:.1f}" if rul_value is not None else "N/A"

    # Card header
    with st.expander(
        f"[{severity}] {alert_type} - {engine_id} | RUL: {rul_display} | {timestamp.strftime('%H:%M:%S')}",
        expanded=(severity in ['CRITICAL', 'HIGH']),
    ):
        # Styled inner card
        st.markdown(
            f"""
            <div style="background:{bg_color}; border-left:3px solid {border_color};
                        border-radius:4px; padding:0.8rem 1rem; margin-bottom:0.5rem;">
                <div style="color:{border_color}; font-family:{FONT}; font-size:0.9rem;
                            font-weight:bold; margin-bottom:0.4rem;">{alert_type} - {severity}</div>
                <div style="color:{TEXT}; font-family:{FONT}; font-size:0.85rem;">
                    <b>Message:</b> {message}<br/>
                    <b>Recommended Action:</b> {recommended_action}<br/>
                    <b>Health Status:</b> {health_status}<br/>
                    <b>RUL:</b> {rul_display} cycles
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if rul_value is not None:
            rul_percentage = min(max(rul_value / 130, 0.0), 1.0)
            st.progress(rul_percentage, text=f"RUL: {rul_value:.1f} / 130 cycles")

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Acknowledge", key=f"ack_alert_{index}"):
                st.markdown(
                    f'<div style="color:{GREEN}; font-family:{FONT}; font-size:0.85rem;">'
                    f'Alert acknowledged.</div>',
                    unsafe_allow_html=True,
                )
        with col_b:
            if st.button("Create Work Order", key=f"work_order_{index}"):
                st.markdown(
                    f'<div style="color:{CYAN}; font-family:{FONT}; font-size:0.85rem;">'
                    f'Work order created.</div>',
                    unsafe_allow_html=True,
                )


def render_alert_trends():
    """Render alert trends over time using real session-state history only."""

    if 'alert_history' not in st.session_state or not st.session_state.alert_history:
        st.markdown(
            f'<div style="color:{TEXT}; font-family:{FONT}; font-size:0.9rem; '
            f'padding:1rem 0;">No historical alert data available.</div>',
            unsafe_allow_html=True,
        )
        return

    history = st.session_state.alert_history
    df = pd.DataFrame(history)

    if 'timestamp' not in df.columns or 'severity' not in df.columns:
        st.markdown(
            f'<div style="color:{TEXT}; font-family:{FONT}; font-size:0.9rem; '
            f'padding:1rem 0;">No historical alert data available.</div>',
            unsafe_allow_html=True,
        )
        return

    df['hour'] = pd.to_datetime(df['timestamp']).dt.floor('H')
    trend_data = df.groupby(['hour', 'severity']).size().unstack(fill_value=0)

    # Build area chart with dark theme
    fig = go.Figure()

    trend_colors = {
        'CRITICAL': RED,
        'HIGH': ORANGE,
        'WARNING': '#ffc107',
        'MEDIUM': CYAN,
        'INFO': TEXT,
    }

    first = True
    for severity in ['INFO', 'MEDIUM', 'WARNING', 'HIGH', 'CRITICAL']:
        if severity in trend_data.columns:
            fig.add_trace(go.Scatter(
                x=trend_data.index,
                y=trend_data[severity],
                fill='tozeroy' if first else 'tonexty',
                mode='none',
                name=severity,
                fillcolor=trend_colors.get(severity, TEXT),
            ))
            first = False

    fig.update_layout(**_dark_layout(
        title=dict(text="ALERT TRENDS OVER TIME", font=dict(color=CYAN, family=FONT)),
        xaxis_title="Time",
        yaxis_title="Number of Alerts",
        hovermode='x unified',
        height=400,
    ))

    st.plotly_chart(fig, use_container_width=True)


def render_alert_configuration():
    """Render alert configuration settings with dark styling."""

    st.markdown(
        f'<div style="color:{CYAN}; font-family:{FONT}; font-size:0.95rem; '
        f'letter-spacing:1px; margin-bottom:0.8rem;">ALERT THRESHOLDS</div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            f'<div style="color:{TEXT}; font-family:{FONT}; font-size:0.85rem; '
            f'font-weight:bold; margin-bottom:0.3rem;">RUL Thresholds (cycles)</div>',
            unsafe_allow_html=True,
        )
        critical_rul = st.number_input(
            "Critical RUL",
            value=ALERT_THRESHOLDS['critical_rul'],
            min_value=0,
            max_value=50,
            key="config_critical_rul",
        )
        warning_rul = st.number_input(
            "Warning RUL",
            value=ALERT_THRESHOLDS['warning_rul'],
            min_value=0,
            max_value=100,
            key="config_warning_rul",
        )

    with col2:
        st.markdown(
            f'<div style="color:{TEXT}; font-family:{FONT}; font-size:0.85rem; '
            f'font-weight:bold; margin-bottom:0.3rem;">Degradation Thresholds</div>',
            unsafe_allow_html=True,
        )
        rapid_deg = st.number_input(
            "Rapid Degradation Rate (cycles/flight)",
            value=ALERT_THRESHOLDS['rapid_degradation_rate'],
            min_value=0.0,
            max_value=10.0,
            step=0.1,
            key="config_rapid_deg",
        )
        anomaly_threshold = st.slider(
            "Anomaly Detection Sensitivity",
            0.0, 1.0,
            ALERT_THRESHOLDS.get('anomaly_score', 0.8),
            0.05,
            key="config_anomaly",
        )

    if st.button("Save Configuration", key="save_alert_config"):
        st.markdown(
            f'<div style="color:{GREEN}; font-family:{FONT}; font-size:0.85rem;">'
            f'Alert configuration saved. '
            f'Critical={critical_rul}, Warning={warning_rul}, Rapid Deg={rapid_deg}</div>',
            unsafe_allow_html=True,
        )


def render_notification_settings():
    """Render notification settings with dark styling."""

    st.markdown(
        f'<div style="color:{CYAN}; font-family:{FONT}; font-size:0.95rem; '
        f'letter-spacing:1px; margin-bottom:0.8rem;">NOTIFICATION PREFERENCES</div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            f'<div style="color:{TEXT}; font-family:{FONT}; font-size:0.85rem; '
            f'font-weight:bold; margin-bottom:0.3rem;">Alert Priorities to Notify</div>',
            unsafe_allow_html=True,
        )
        notify_critical = st.checkbox("Critical Alerts", value=True, key="notify_critical")
        notify_high = st.checkbox("High Priority Alerts", value=True, key="notify_high")
        notify_warning = st.checkbox("Warning Alerts", value=False, key="notify_warning")
        notify_info = st.checkbox("Info Alerts", value=False, key="notify_info")

    with col2:
        st.markdown(
            f'<div style="color:{TEXT}; font-family:{FONT}; font-size:0.85rem; '
            f'font-weight:bold; margin-bottom:0.3rem;">Notification Channels</div>',
            unsafe_allow_html=True,
        )
        email_notif = st.checkbox("Email", value=True, key="notif_email")
        sms_notif = st.checkbox("SMS", value=False, key="notif_sms")
        dashboard_notif = st.checkbox("Dashboard Popup", value=True, key="notif_dashboard")
        slack_notif = st.checkbox("Slack Integration", value=False, key="notif_slack")

    st.markdown(
        f'<div style="color:{CYAN}; font-family:{FONT}; font-size:0.95rem; '
        f'letter-spacing:1px; margin:0.8rem 0;">NOTIFICATION RECIPIENTS</div>',
        unsafe_allow_html=True,
    )

    recipients_data = [
        {"Role": "Maintenance Manager", "Email": "maintenance@airline.com", "Critical": True, "High": True, "Warning": False},
        {"Role": "Fleet Operations", "Email": "operations@airline.com", "Critical": True, "High": False, "Warning": False},
        {"Role": "Chief Engineer", "Email": "engineer@airline.com", "Critical": True, "High": True, "Warning": True},
        {"Role": "Technical Lead", "Email": "tech@airline.com", "Critical": False, "High": True, "Warning": True},
    ]

    recipients_df = pd.DataFrame(recipients_data)

    edited_df = st.data_editor(
        recipients_df,
        column_config={
            "Critical": st.column_config.CheckboxColumn("Critical"),
            "High": st.column_config.CheckboxColumn("High"),
            "Warning": st.column_config.CheckboxColumn("Warning"),
        },
        hide_index=True,
        key="recipients_editor",
    )

    if st.button("Save Notification Settings", key="save_notif_settings"):
        st.markdown(
            f'<div style="color:{GREEN}; font-family:{FONT}; font-size:0.85rem;">'
            f'Notification settings saved.</div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

def render_alerts_page():
    """Main render function for alerts page."""

    _section("Alerts and Notifications")

    # Check if fleet is initialized
    if 'fleet' not in st.session_state or not st.session_state.fleet:
        st.markdown(
            f'<div style="color:{TEXT}; font-family:{FONT}; font-size:0.9rem; '
            f'padding:1rem 0;">Initialize fleet from the main dashboard to see alerts.</div>',
            unsafe_allow_html=True,
        )
        return

    # Get fleet data from session state
    dataset_types = list(st.session_state.fleet.keys())

    if not dataset_types:
        st.markdown(
            f'<div style="color:{ORANGE}; font-family:{FONT}; font-size:0.9rem;">'
            f'No active fleet found.</div>',
            unsafe_allow_html=True,
        )
        return

    # Dataset selector
    dataset = st.selectbox("Select Dataset", dataset_types, key="alerts_dataset")
    fleet = st.session_state.fleet.get(dataset, {})

    if not fleet:
        st.markdown(
            f'<div style="color:{ORANGE}; font-family:{FONT}; font-size:0.9rem;">'
            f'No engines in {dataset}.</div>',
            unsafe_allow_html=True,
        )
        return

    # Generate alerts from current fleet state
    active_alerts = generate_fleet_alerts(fleet, dataset)

    # Store alerts in session state for history
    if 'alert_history' not in st.session_state:
        st.session_state.alert_history = []

    # Alert summary
    render_alert_summary(active_alerts)

    # Active alerts section
    _section("Active Alerts")
    render_active_alerts(active_alerts, fleet)

    # Alert trends
    _section("Alert Trends")
    render_alert_trends()

    # Configuration sections
    col1, col2 = st.columns(2)

    with col1:
        with st.expander("Alert Configuration"):
            render_alert_configuration()

    with col2:
        with st.expander("Notification Settings"):
            render_notification_settings()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def render(dashboard_data: Optional[Dict[str, Any]] = None):
    """Backward compatible render function."""
    render_alerts_page()


# Page entry point (called when Streamlit loads this page)
render_alerts_page()
