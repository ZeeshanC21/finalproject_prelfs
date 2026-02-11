"""
Flight Operations Dashboard Page
Engine dispatch board, fleet readiness, and operational risk assessment
using real fleet data from session state.
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np

from core.dashboard_api import active_dataset, get_fleet, has_fleet
from config.settings import (
    DATASET_INFO,
    HEALTH_THRESHOLDS,
    MAINTENANCE_COSTS,
    get_display_name,
    get_dataset_best_model,
)
from algorithms.engine_algorithms import assess_route_risk

# ---------------------------------------------------------------------------
# Theme constants (Aviation Cockpit Dark UI)
# ---------------------------------------------------------------------------
BG = "#0f1923"
CYAN = "#00d4ff"
GREEN = "#00ff88"
ORANGE = "#ffa500"
RED = "#ff4444"
TEXT = "#7eb8da"
FONT = "Courier New"
GRID = "#1a3a5c"

DISPATCH_COLORS = {
    "CLEARED": GREEN,
    "RESTRICTED": ORANGE,
    "GROUNDED": RED,
}

STATUS_COLORS = {
    "Healthy": GREEN,
    "Warning": ORANGE,
    "Critical": RED,
}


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
        f'letter-spacing:2px; text-transform:uppercase; border-bottom:1px solid {GRID}; '
        f'padding-bottom:0.5rem; margin:1.5rem 0 1rem 0;">{title}</div>',
        unsafe_allow_html=True,
    )


def _hud_metric(label, value, delta=None, delta_type="neutral"):
    """Return HTML for a single HUD-style metric card."""
    colors = {"positive": GREEN, "negative": RED, "neutral": ORANGE}
    delta_html = (
        f'<div style="font-size:0.75rem; font-family:{FONT}; '
        f'color:{colors.get(delta_type, ORANGE)}">{delta}</div>'
        if delta
        else ""
    )
    return (
        f'<div style="background:linear-gradient(180deg,#0f1923,#131f2e); '
        f'border:1px solid {GRID}; border-radius:6px; padding:0.8rem; text-align:center;">'
        f'<div style="color:#5a8fa8; font-size:0.65rem; text-transform:uppercase; '
        f'letter-spacing:1.5px; font-family:{FONT};">{label}</div>'
        f'<div style="color:#e0f0ff; font-size:1.5rem; font-weight:bold; '
        f'font-family:{FONT}; margin:4px 0;">{value}</div>'
        f'{delta_html}</div>'
    )


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _build_fleet_df(fleet: dict) -> pd.DataFrame:
    """Convert fleet dict into a DataFrame with dispatch information.

    Uses the Algorithm 5 route risk assessment for dispatch decisions
    instead of simple health-status mapping.
    """
    rows = []
    for eid, eng in fleet.items():
        # Use unified route risk algorithm
        risk = assess_route_risk(eng, route_duration_hours=8.0)

        rows.append(
            {
                "engine_id": eng.engine_id,
                "label": f"ENG-{eng.engine_id:03d}",
                "current_rul": eng.current_rul,
                "current_cycle": eng.current_cycle,
                "health_status": eng.health_status,
                "degradation_rate": eng.degradation_rate,
                "total_flights": eng.total_flights,
                "anomaly_detected": eng.anomaly_detected,
                "operating_condition": eng.operating_condition,
                "last_maintenance_cycle": eng.last_maintenance_cycle,
                "dispatch_status": risk["dispatch_status"],
                "action": risk["recommendation"],
                "risk_score": risk["risk_score"],
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Section 1: Operations Summary
# ---------------------------------------------------------------------------

def _render_operations_summary(df: pd.DataFrame, dataset_type: str):
    _section("Operations Summary")

    total = len(df)
    grounded = (df["dispatch_status"] == "GROUNDED").sum()
    available = total - grounded
    readiness = (available / total * 100) if total > 0 else 0.0
    avg_rul = df["current_rul"].mean() if total > 0 else 0.0

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(_hud_metric("Total Engines", total), unsafe_allow_html=True)
    with c2:
        st.markdown(
            _hud_metric("Available", int(available), delta_type="positive"),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            _hud_metric(
                "Grounded",
                int(grounded),
                delta=f"{grounded} offline" if grounded > 0 else None,
                delta_type="negative" if grounded > 0 else "neutral",
            ),
            unsafe_allow_html=True,
        )
    with c4:
        readiness_type = (
            "positive" if readiness >= 90 else "negative" if readiness < 70 else "neutral"
        )
        st.markdown(
            _hud_metric("Fleet Readiness", f"{readiness:.1f}%", delta_type=readiness_type),
            unsafe_allow_html=True,
        )
    with c5:
        st.markdown(
            _hud_metric("Avg Fleet RUL", f"{avg_rul:.1f}", delta="cycles", delta_type="neutral"),
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Section 2: Engine Dispatch Board
# ---------------------------------------------------------------------------

def _render_dispatch_board(df: pd.DataFrame):
    _section("Engine Dispatch Board")

    sorted_df = df.sort_values("current_rul", ascending=True)

    # Build HTML table
    header_style = (
        f"color:{CYAN}; font-family:{FONT}; font-size:0.7rem; "
        f"text-transform:uppercase; letter-spacing:1px; padding:8px 10px; "
        f"border-bottom:1px solid {GRID}; text-align:left;"
    )
    cell_style = (
        f"font-family:{FONT}; font-size:0.8rem; padding:6px 10px; "
        f"border-bottom:1px solid #0d1520;"
    )

    rows_html = ""
    for _, row in sorted_df.iterrows():
        health_color = STATUS_COLORS.get(row["health_status"], TEXT)
        dispatch_color = DISPATCH_COLORS.get(row["dispatch_status"], TEXT)
        anomaly_marker = (
            f' <span style="color:{RED}; font-size:0.7rem;">[ANOMALY]</span>'
            if row["anomaly_detected"]
            else ""
        )

        rows_html += (
            f'<tr style="background:{BG};">'
            f'<td style="{cell_style} color:#e0f0ff; font-weight:bold;">{row["label"]}{anomaly_marker}</td>'
            f'<td style="{cell_style} color:{health_color}; font-weight:bold;">{row["health_status"]}</td>'
            f'<td style="{cell_style} color:{TEXT};">{row["current_rul"]:.1f}</td>'
            f'<td style="{cell_style} color:{dispatch_color}; font-weight:bold;">{row["dispatch_status"]}</td>'
            f'<td style="{cell_style} color:{TEXT}; font-size:0.75rem;">{row["action"]}</td>'
            f'</tr>'
        )

    table_html = (
        f'<div style="overflow-x:auto; border:1px solid {GRID}; border-radius:6px;">'
        f'<table style="width:100%; border-collapse:collapse; background:{BG};">'
        f'<thead><tr>'
        f'<th style="{header_style}">Engine</th>'
        f'<th style="{header_style}">Health</th>'
        f'<th style="{header_style}">RUL (cycles)</th>'
        f'<th style="{header_style}">Dispatch</th>'
        f'<th style="{header_style}">Recommendation</th>'
        f'</tr></thead>'
        f'<tbody>{rows_html}</tbody>'
        f'</table></div>'
    )

    st.markdown(table_html, unsafe_allow_html=True)

    # Legend
    legend_items = " | ".join(
        f'<span style="color:{c}; font-family:{FONT};">{s}</span>'
        for s, c in DISPATCH_COLORS.items()
    )
    st.markdown(
        f'<div style="margin-top:0.5rem; font-size:0.75rem; color:{TEXT}; '
        f'font-family:{FONT};">Dispatch legend: {legend_items}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Section 3: Fleet Readiness Charts
# ---------------------------------------------------------------------------

def _render_readiness_charts(df: pd.DataFrame):
    _section("Fleet Readiness")

    col_left, col_right = st.columns(2)

    # -- Donut chart: dispatch status counts --
    with col_left:
        counts = df["dispatch_status"].value_counts()
        labels = counts.index.tolist()
        values = counts.values.tolist()
        colors = [DISPATCH_COLORS.get(s, TEXT) for s in labels]

        fig = go.Figure(
            data=[
                go.Pie(
                    labels=labels,
                    values=values,
                    hole=0.55,
                    marker=dict(colors=colors, line=dict(color=BG, width=2)),
                    textfont=dict(color=TEXT, family=FONT),
                    textinfo="label+value+percent",
                )
            ]
        )
        fig.update_layout(
            **_dark_layout(
                title="Dispatch Status Distribution",
                height=420,
                showlegend=True,
            )
        )
        st.plotly_chart(fig, use_container_width=True)

    # -- Bar chart: engines sorted by RUL, colored by health --
    with col_right:
        sorted_df = df.sort_values("current_rul", ascending=True)
        bar_colors = [STATUS_COLORS.get(s, TEXT) for s in sorted_df["health_status"]]

        fig = go.Figure(
            data=[
                go.Bar(
                    x=sorted_df["label"],
                    y=sorted_df["current_rul"],
                    marker_color=bar_colors,
                    text=sorted_df["current_rul"].round(1),
                    textposition="outside",
                    textfont=dict(color=TEXT, family=FONT, size=9),
                )
            ]
        )

        # Threshold lines
        fig.add_hline(
            y=HEALTH_THRESHOLDS["HEALTHY"],
            line_dash="dash",
            line_color=GREEN,
            annotation_text=f"Healthy > {HEALTH_THRESHOLDS['HEALTHY']}",
            annotation_font=dict(color=GREEN, family=FONT, size=10),
        )
        fig.add_hline(
            y=HEALTH_THRESHOLDS["WARNING"],
            line_dash="dash",
            line_color=ORANGE,
            annotation_text=f"Warning > {HEALTH_THRESHOLDS['WARNING']}",
            annotation_font=dict(color=ORANGE, family=FONT, size=10),
        )

        fig.update_layout(
            **_dark_layout(
                title="Engines by Remaining Useful Life",
                xaxis_title="Engine",
                yaxis_title="RUL (cycles)",
                height=420,
            )
        )
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Section 4: Operational Risk Assessment
# ---------------------------------------------------------------------------

def _render_risk_assessment(df: pd.DataFrame):
    _section("Operational Risk Assessment")

    col_left, col_right = st.columns(2)

    # -- Scatter: cycle vs RUL colored by dispatch status --
    with col_left:
        fig = go.Figure()
        for status, color in DISPATCH_COLORS.items():
            subset = df[df["dispatch_status"] == status]
            if subset.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=subset["current_cycle"],
                    y=subset["current_rul"],
                    mode="markers",
                    name=status,
                    marker=dict(color=color, size=10, line=dict(width=1, color=BG)),
                    text=[
                        f"{r['label']}<br>"
                        f"Cycle: {int(r['current_cycle'])}<br>"
                        f"RUL: {r['current_rul']:.1f}<br>"
                        f"Deg Rate: {r['degradation_rate']:.4f}"
                        for _, r in subset.iterrows()
                    ],
                    hoverinfo="text",
                )
            )

        fig.add_hline(
            y=HEALTH_THRESHOLDS["WARNING"],
            line_dash="dot",
            line_color=ORANGE,
            annotation_text="Warning Threshold",
            annotation_font=dict(color=ORANGE, family=FONT, size=10),
        )

        fig.update_layout(
            **_dark_layout(
                title="Engine Cycle vs RUL (by Dispatch Status)",
                xaxis_title="Current Cycle",
                yaxis_title="RUL (cycles)",
                height=430,
            )
        )
        st.plotly_chart(fig, use_container_width=True)

    # -- Bar chart: risk scores sorted highest to lowest --
    with col_right:
        risk_sorted = df.sort_values("risk_score", ascending=False)
        bar_colors = [DISPATCH_COLORS.get(s, TEXT) for s in risk_sorted["dispatch_status"]]

        fig = go.Figure(
            data=[
                go.Bar(
                    x=risk_sorted["label"],
                    y=risk_sorted["risk_score"],
                    marker_color=bar_colors,
                    text=risk_sorted["risk_score"].apply(lambda v: f"{v:.4f}"),
                    textposition="outside",
                    textfont=dict(color=TEXT, family=FONT, size=9),
                )
            ]
        )

        # Average risk line
        avg_risk = df["risk_score"].mean()
        fig.add_hline(
            y=avg_risk,
            line_dash="dash",
            line_color=CYAN,
            annotation_text=f"Fleet Avg: {avg_risk:.4f}",
            annotation_font=dict(color=CYAN, family=FONT, size=10),
        )

        fig.update_layout(
            **_dark_layout(
                title="Operational Risk Score by Engine",
                xaxis_title="Engine",
                yaxis_title="Risk Score (deg_rate / RUL)",
                height=430,
            )
        )
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Section 5: Recommendations
# ---------------------------------------------------------------------------

def _render_recommendations(df: pd.DataFrame, dataset_type: str):
    _section("Operational Recommendations")

    total = len(df)
    grounded = int((df["dispatch_status"] == "GROUNDED").sum())
    restricted = int((df["dispatch_status"] == "RESTRICTED").sum())
    cleared = int((df["dispatch_status"] == "CLEARED").sum())
    readiness = (cleared + restricted) / total * 100 if total > 0 else 0.0
    anomaly_count = int(df["anomaly_detected"].sum())
    avg_rul = df["current_rul"].mean()

    recommendations = []

    # Grounded engines
    if grounded > 0:
        grounded_labels = ", ".join(
            df.loc[df["dispatch_status"] == "GROUNDED", "label"].tolist()
        )
        recommendations.append(
            {
                "priority": "HIGH",
                "color": RED,
                "text": (
                    f"{grounded} engine(s) grounded ({grounded_labels}) -- "
                    f"schedule maintenance immediately to restore fleet capacity."
                ),
            }
        )

    # Restricted engines
    if restricted > 0:
        restricted_labels = ", ".join(
            df.loc[df["dispatch_status"] == "RESTRICTED", "label"].tolist()
        )
        recommendations.append(
            {
                "priority": "MEDIUM",
                "color": ORANGE,
                "text": (
                    f"{restricted} engine(s) restricted to short routes ({restricted_labels}) -- "
                    f"plan preventive maintenance before they reach critical status."
                ),
            }
        )

    # Fleet readiness
    if readiness < 100:
        recommendations.append(
            {
                "priority": "MEDIUM",
                "color": ORANGE,
                "text": (
                    f"Fleet readiness at {readiness:.1f}% -- "
                    f"{grounded} engine(s) unavailable for dispatch."
                ),
            }
        )

    # Anomaly warnings
    if anomaly_count > 0:
        recommendations.append(
            {
                "priority": "HIGH",
                "color": RED,
                "text": (
                    f"{anomaly_count} engine(s) showing anomalous sensor behavior -- "
                    f"investigate sensor readings and consider pulling from service."
                ),
            }
        )

    # Low average RUL
    if avg_rul < HEALTH_THRESHOLDS["HEALTHY"]:
        recommendations.append(
            {
                "priority": "MEDIUM",
                "color": ORANGE,
                "text": (
                    f"Fleet average RUL is {avg_rul:.1f} cycles, below the healthy threshold "
                    f"of {HEALTH_THRESHOLDS['HEALTHY']} cycles -- consider scheduling fleet-wide "
                    f"maintenance rotation."
                ),
            }
        )

    # High-risk engines (top degradation rates)
    high_risk = df.nlargest(3, "risk_score")
    top_risk_labels = ", ".join(high_risk["label"].tolist())
    top_risk_val = high_risk["risk_score"].iloc[0] if len(high_risk) > 0 else 0
    if top_risk_val > 0.01:
        recommendations.append(
            {
                "priority": "MEDIUM",
                "color": ORANGE,
                "text": (
                    f"Highest risk engines: {top_risk_labels} -- "
                    f"prioritize monitoring and reduce operational load."
                ),
            }
        )

    # All clear
    if not recommendations:
        recommendations.append(
            {
                "priority": "INFO",
                "color": GREEN,
                "text": (
                    "All engines cleared for dispatch. Fleet readiness at 100%. "
                    "No immediate action required."
                ),
            }
        )

    # Render recommendation cards
    for rec in recommendations:
        st.markdown(
            f'<div style="background:linear-gradient(180deg,#0f1923,#131f2e); '
            f'border-left:4px solid {rec["color"]}; border:1px solid {GRID}; '
            f'border-left:4px solid {rec["color"]}; border-radius:4px; '
            f'padding:0.75rem 1rem; margin-bottom:0.5rem; font-family:{FONT};">'
            f'<span style="color:{rec["color"]}; font-size:0.7rem; font-weight:bold; '
            f'letter-spacing:1px;">[{rec["priority"]}]</span> '
            f'<span style="color:{TEXT}; font-size:0.85rem;">{rec["text"]}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Main page entry
# ---------------------------------------------------------------------------

def render(dashboard_data=None):
    """Top-level render called by the page router.

    Parameters
    ----------
    dashboard_data : dict, optional
        Legacy parameter kept for router compatibility. All data is sourced
        from real fleet session state.
    """
    st.markdown(
        f'<h2 style="color:{CYAN}; font-family:{FONT}; letter-spacing:3px; '
        f'margin-bottom:0;">FLIGHT OPERATIONS</h2>'
        f'<p style="color:{TEXT}; font-family:{FONT}; font-size:0.85rem; '
        f'margin-top:0;">Engine dispatch, fleet readiness, and operational risk</p>',
        unsafe_allow_html=True,
    )

    # --- Resolve active dataset ------------------------------------------------
    dataset_type = active_dataset()
    if not dataset_type:
        st.warning("No dataset selected. Please choose a dataset from the sidebar.")
        st.stop()

    if not has_fleet(dataset_type):
        st.warning(
            f"Fleet for {dataset_type} has not been initialized. "
            "Go to the main page and click Initialize Fleet."
        )
        st.stop()

    fleet = get_fleet(dataset_type)
    if not fleet:
        st.warning("Fleet is empty. Please initialize the fleet first.")
        st.stop()

    # --- Build DataFrame from real engine states --------------------------------
    df = _build_fleet_df(fleet)
    if df.empty:
        st.warning("No engine data available in the fleet.")
        st.stop()

    # --- Render sections -------------------------------------------------------
    _render_operations_summary(df, dataset_type)

    _render_dispatch_board(df)

    _render_readiness_charts(df)

    _render_risk_assessment(df)

    _render_recommendations(df, dataset_type)


# ---------------------------------------------------------------------------
# Page entry point (called when Streamlit loads this page)
# ---------------------------------------------------------------------------
render()
