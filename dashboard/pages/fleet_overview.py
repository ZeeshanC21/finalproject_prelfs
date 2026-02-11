"""
Fleet Overview Dashboard Page
Real-time fleet health monitoring using actual engine data from session state.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

from core.dashboard_api import active_dataset, get_fleet, has_fleet
from config.settings import DATASET_INFO, get_display_name, HEALTH_THRESHOLDS, SENSOR_INFO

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
        f'letter-spacing:2px; text-transform:uppercase; '
        f'border-bottom:1px solid {GRID}; padding-bottom:0.5rem; '
        f'margin:1.5rem 0 1rem 0;">{title}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _build_fleet_df(fleet: dict) -> pd.DataFrame:
    """Convert fleet dict[int, EngineState] into a DataFrame."""
    rows = []
    for eid, eng in fleet.items():
        rows.append(
            {
                "engine_id": eng.engine_id,
                "current_rul": eng.current_rul,
                "current_cycle": eng.current_cycle,
                "health_status": eng.health_status,
                "degradation_rate": eng.degradation_rate,
                "total_flights": eng.total_flights,
                "anomaly_detected": eng.anomaly_detected,
                "operating_condition": eng.operating_condition,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Section renderers
# ---------------------------------------------------------------------------

def _render_fleet_summary(df: pd.DataFrame, dataset_type: str):
    """Top-level KPI row."""
    _section("Fleet Summary")

    total = len(df)
    avg_rul = df["current_rul"].mean()
    healthy = (df["health_status"] == "Healthy").sum()
    warning = (df["health_status"] == "Warning").sum()
    critical = (df["health_status"] == "Critical").sum()
    anomalies = df["anomaly_detected"].sum()
    availability = (healthy / total * 100) if total > 0 else 0.0

    info = DATASET_INFO.get(dataset_type, {})
    ds_label = info.get("name", dataset_type)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        st.metric("Dataset", ds_label)
    with c2:
        st.metric("Engines", total)
    with c3:
        st.metric("Avg RUL", f"{avg_rul:.1f} cyc")
    with c4:
        st.metric("Availability", f"{availability:.1f}%")
    with c5:
        st.metric("Warnings", int(warning))
    with c6:
        st.metric("Critical", int(critical))


def _render_health_matrix(df: pd.DataFrame):
    """Grid of colored engine tiles showing health at a glance."""
    _section("Engine Health Matrix")

    n = len(df)
    cols_per_row = min(n, 10)

    sorted_df = df.sort_values("current_rul")

    html_cells = []
    for _, row in sorted_df.iterrows():
        color = STATUS_COLORS.get(row["health_status"], TEXT)
        border_color = RED if row["anomaly_detected"] else GRID
        html_cells.append(
            f'<div style="background:{BG}; border:2px solid {border_color}; '
            f'border-radius:6px; padding:0.5rem; text-align:center; '
            f'font-family:{FONT}; min-width:80px;">'
            f'<div style="color:{color}; font-size:0.85rem; font-weight:bold;">'
            f'E{int(row["engine_id"])}</div>'
            f'<div style="color:{TEXT}; font-size:0.75rem;">'
            f'RUL {row["current_rul"]:.0f}</div>'
            f'</div>'
        )

    grid_html = (
        '<div style="display:flex; flex-wrap:wrap; gap:0.5rem; '
        f'justify-content:flex-start;">'
        + "".join(html_cells)
        + "</div>"
    )
    st.markdown(grid_html, unsafe_allow_html=True)

    # Legend
    legend = " | ".join(
        f'<span style="color:{c}; font-family:{FONT};">{s}</span>'
        for s, c in STATUS_COLORS.items()
    )
    st.markdown(
        f'<div style="margin-top:0.5rem; font-size:0.8rem; color:{TEXT}; '
        f'font-family:{FONT};">Legend: {legend} &nbsp; '
        f'<span style="color:{RED};">Red border = anomaly detected</span></div>',
        unsafe_allow_html=True,
    )


def _render_rul_histogram(df: pd.DataFrame):
    """RUL distribution histogram with health threshold lines."""
    _section("RUL Distribution")

    fig = go.Figure()

    for status, color in STATUS_COLORS.items():
        subset = df[df["health_status"] == status]
        if len(subset) == 0:
            continue
        fig.add_trace(
            go.Histogram(
                x=subset["current_rul"],
                name=status,
                marker_color=color,
                opacity=0.75,
                nbinsx=20,
            )
        )

    # Threshold lines
    fig.add_vline(
        x=HEALTH_THRESHOLDS["HEALTHY"],
        line_dash="dash",
        line_color=GREEN,
        annotation_text=f"Healthy > {HEALTH_THRESHOLDS['HEALTHY']}",
        annotation_font=dict(color=GREEN, family=FONT, size=11),
    )
    fig.add_vline(
        x=HEALTH_THRESHOLDS["WARNING"],
        line_dash="dash",
        line_color=ORANGE,
        annotation_text=f"Warning > {HEALTH_THRESHOLDS['WARNING']}",
        annotation_font=dict(color=ORANGE, family=FONT, size=11),
    )

    fig.update_layout(
        **_dark_layout(
            title="RUL Distribution Across Fleet",
            xaxis_title="Remaining Useful Life (cycles)",
            yaxis_title="Number of Engines",
            barmode="overlay",
            height=400,
        )
    )

    st.plotly_chart(fig, use_container_width=True)


def _render_health_breakdown(df: pd.DataFrame):
    """Donut chart of health status counts."""
    _section("Health Status Breakdown")

    counts = df["health_status"].value_counts()
    labels = counts.index.tolist()
    values = counts.values.tolist()
    colors = [STATUS_COLORS.get(s, TEXT) for s in labels]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.5,
                marker=dict(colors=colors, line=dict(color=BG, width=2)),
                textfont=dict(color=TEXT, family=FONT),
                textinfo="label+value+percent",
            )
        ]
    )

    fig.update_layout(
        **_dark_layout(
            title="Health Status Distribution",
            height=400,
            showlegend=True,
        )
    )

    st.plotly_chart(fig, use_container_width=True)


def _render_engine_scatter(df: pd.DataFrame):
    """Scatter plot: current cycle vs RUL colored by health status."""
    _section("Engine Comparison")

    fig = go.Figure()

    for status, color in STATUS_COLORS.items():
        subset = df[df["health_status"] == status]
        if len(subset) == 0:
            continue
        fig.add_trace(
            go.Scatter(
                x=subset["current_cycle"],
                y=subset["current_rul"],
                mode="markers",
                name=status,
                marker=dict(
                    color=color,
                    size=10,
                    line=dict(width=1, color=BG),
                ),
                text=[
                    f"Engine {int(r.engine_id)}<br>"
                    f"Cycle: {int(r.current_cycle)}<br>"
                    f"RUL: {r.current_rul:.1f}<br>"
                    f"Deg Rate: {r.degradation_rate:.3f}"
                    for _, r in subset.iterrows()
                ],
                hoverinfo="text",
            )
        )

    # Critical threshold band
    fig.add_hline(
        y=HEALTH_THRESHOLDS["WARNING"],
        line_dash="dot",
        line_color=ORANGE,
        annotation_text="Warning Threshold",
        annotation_font=dict(color=ORANGE, family=FONT, size=10),
    )

    fig.update_layout(
        **_dark_layout(
            title="Current Cycle vs Remaining Useful Life",
            xaxis_title="Current Cycle",
            yaxis_title="RUL (cycles)",
            height=450,
        )
    )

    st.plotly_chart(fig, use_container_width=True)


def _render_degradation_analysis(df: pd.DataFrame):
    """Bar chart of degradation rates per engine, sorted fastest to slowest."""
    _section("Degradation Rate Analysis")

    sorted_df = df.sort_values("degradation_rate", ascending=False)

    colors = [STATUS_COLORS.get(s, TEXT) for s in sorted_df["health_status"]]

    fig = go.Figure(
        data=[
            go.Bar(
                x=[f"E{int(eid)}" for eid in sorted_df["engine_id"]],
                y=sorted_df["degradation_rate"],
                marker_color=colors,
                text=sorted_df["degradation_rate"].round(3),
                textposition="outside",
                textfont=dict(color=TEXT, family=FONT, size=10),
            )
        ]
    )

    # Fleet average line
    avg_rate = df["degradation_rate"].mean()
    fig.add_hline(
        y=avg_rate,
        line_dash="dash",
        line_color=CYAN,
        annotation_text=f"Fleet Avg: {avg_rate:.3f}",
        annotation_font=dict(color=CYAN, family=FONT, size=11),
    )

    fig.update_layout(
        **_dark_layout(
            title="Degradation Rate by Engine",
            xaxis_title="Engine",
            yaxis_title="Degradation Rate (RUL/cycle)",
            height=400,
        )
    )

    st.plotly_chart(fig, use_container_width=True)


def _render_detail_table(df: pd.DataFrame):
    """Sortable data table of all engines."""
    _section("Engine Detail Table")

    display = df.copy()
    display = display.sort_values("current_rul")
    display["current_rul"] = display["current_rul"].round(1)
    display["degradation_rate"] = display["degradation_rate"].round(4)
    display.rename(
        columns={
            "engine_id": "Engine",
            "current_rul": "RUL (cycles)",
            "current_cycle": "Cycle",
            "health_status": "Status",
            "degradation_rate": "Deg Rate",
            "total_flights": "Flights",
            "anomaly_detected": "Anomaly",
            "operating_condition": "Op Cond",
        },
        inplace=True,
    )

    st.dataframe(
        display,
        use_container_width=True,
        height=min(400, 40 + len(display) * 35),
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# Main page entry
# ---------------------------------------------------------------------------

def render():
    """Top-level render called by Streamlit page runner."""
    st.markdown(
        f'<h2 style="color:{CYAN}; font-family:{FONT}; letter-spacing:3px; '
        f'margin-bottom:0;">FLEET OVERVIEW</h2>'
        f'<p style="color:{TEXT}; font-family:{FONT}; font-size:0.85rem; '
        f'margin-top:0;">Real-time fleet health monitoring</p>',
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
    _render_fleet_summary(df, dataset_type)

    _render_health_matrix(df)

    col_left, col_right = st.columns(2)
    with col_left:
        _render_rul_histogram(df)
    with col_right:
        _render_health_breakdown(df)

    _render_engine_scatter(df)

    _render_degradation_analysis(df)

    _render_detail_table(df)


# ---------------------------------------------------------------------------
# Page entry point (called when Streamlit loads this page)
# ---------------------------------------------------------------------------
render()
