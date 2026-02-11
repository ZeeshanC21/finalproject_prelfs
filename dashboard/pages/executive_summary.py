"""
pages/executive_summary.py - Executive Summary Page

Data-driven executive dashboard that pulls REAL fleet state from session state
via dashboard_api. All KPIs, costs, and recommendations are calculated from
actual fleet health distribution -- nothing is hardcoded.

Aviation cockpit dark theme (#0f1923 backgrounds, #00d4ff accents, monospace).
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
from typing import Dict, Any, Optional

from core.dashboard_api import (
    active_dataset, get_fleet, has_fleet, get_model_manager,
    get_simulator, ensure_models_loaded, run_ensemble_prediction_for_engine,
)
from config.settings import (
    DATASET_INFO,
    get_display_name,
    MAINTENANCE_COSTS,
    get_dataset_best_model,
    MODEL_DISPLAY_NAMES,
)
from algorithms.engine_algorithms import (
    compute_fleet_health,
    record_prediction,
    compute_prediction_accuracy,
    compute_fleet_prediction_summary,
)

# ============================================================================
# COST CONSTANTS (per-engine, single occurrence)
# ============================================================================

COST_CRITICAL = MAINTENANCE_COSTS.get("EMERGENCY", 10_000)   # $10,000
COST_WARNING = MAINTENANCE_COSTS.get("SCHEDULED", 5_000)     # $5,000
COST_HEALTHY = MAINTENANCE_COSTS.get("INSPECTION", 500)      # $500


# ============================================================================
# THEME HELPERS
# ============================================================================

_DARK_BG = "#0f1923"
_PANEL_BG = "#131f2e"
_BORDER = "#1a3a5c"
_CYAN = "#00d4ff"
_TEXT = "#7eb8da"
_TEXT_LIGHT = "#e0f0ff"
_GREEN = "#00ff88"
_AMBER = "#ffa500"
_RED = "#ff4444"
_FONT = "'Courier New', monospace"


def _plotly_dark_layout(title: str = "", height: int = 350) -> dict:
    """Consistent dark Plotly layout matching the cockpit theme."""
    return dict(
        title=dict(text=title, font=dict(color=_CYAN, family="Courier New", size=14)),
        paper_bgcolor=_DARK_BG,
        plot_bgcolor=_DARK_BG,
        font=dict(color=_TEXT, family="Courier New"),
        height=height,
        xaxis=dict(gridcolor=_BORDER, zerolinecolor=_BORDER),
        yaxis=dict(gridcolor=_BORDER, zerolinecolor=_BORDER),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=_TEXT)),
        margin=dict(l=40, r=20, t=50, b=40),
    )


def _hud_metric(label: str, value: str, delta: str = "", delta_type: str = "neutral") -> str:
    """Return HTML for a single HUD metric card."""
    delta_html = ""
    if delta:
        delta_html = f'<div class="delta {delta_type}">{delta}</div>'
    return f"""
    <div style="
        background: linear-gradient(180deg, {_DARK_BG} 0%, {_PANEL_BG} 100%);
        border: 1px solid {_BORDER};
        border-radius: 6px;
        padding: 1rem;
        text-align: center;
        position: relative;
        overflow: hidden;
    ">
        <div style="position:absolute;top:0;left:0;right:0;height:2px;
             background:linear-gradient(90deg,transparent,{_CYAN},transparent);"></div>
        <div style="color:#5a8fa8;font-size:0.7rem;text-transform:uppercase;
             letter-spacing:1.5px;font-family:{_FONT};">{label}</div>
        <div style="color:{_TEXT_LIGHT};font-size:1.8rem;font-weight:bold;
             font-family:{_FONT};margin:4px 0;">{value}</div>
        <div style="font-size:0.75rem;font-family:{_FONT};
             color:{'#00ff88' if delta_type=='positive' else '#ff4444' if delta_type=='negative' else '#ffa500'};">
             {delta}</div>
    </div>
    """


def _section(title: str):
    """Render a cockpit-style section header."""
    st.markdown(
        f'<div style="color:{_CYAN};font-family:{_FONT};font-size:1.1rem;'
        f'letter-spacing:2px;text-transform:uppercase;border-bottom:1px solid {_BORDER};'
        f'padding-bottom:0.5rem;margin:1.5rem 0 1rem 0;">{title}</div>',
        unsafe_allow_html=True,
    )


def _insight_card(title: str, body: str, border_color: str):
    """Render a bordered insight / recommendation card."""
    st.markdown(
        f"""<div style="border-left:4px solid {border_color};padding:1rem;
        margin:0.5rem 0;background:{_PANEL_BG};border-radius:0 6px 6px 0;
        font-family:{_FONT};">
            <div style="color:{_CYAN};font-size:0.85rem;font-weight:bold;
                 margin-bottom:4px;letter-spacing:1px;">{title}</div>
            <div style="color:{_TEXT};font-size:0.8rem;">{body}</div>
        </div>""",
        unsafe_allow_html=True,
    )


# ============================================================================
# FLEET DATA HELPERS
# ============================================================================

def _safe_attr(obj, key, default=None):
    """Get attribute or dict key safely."""
    try:
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)
    except Exception:
        return default


def _fleet_stats(fleet: Dict[int, Any]) -> Dict[str, Any]:
    """Compute all fleet-level statistics from live engine objects."""
    total = len(fleet)
    if total == 0:
        return {}

    healthy = warning = critical = 0
    rul_values = []
    cycle_values = []
    deg_rates = []
    anomaly_count = 0

    for eng in fleet.values():
        status = _safe_attr(eng, "health_status", "Healthy")
        if status == "Healthy":
            healthy += 1
        elif status == "Warning":
            warning += 1
        else:
            critical += 1

        rul = float(_safe_attr(eng, "current_rul", 0))
        rul_values.append(rul)
        cycle_values.append(int(_safe_attr(eng, "current_cycle", 0)))
        deg_rates.append(float(_safe_attr(eng, "degradation_rate", 0)))
        if _safe_attr(eng, "anomaly_detected", False):
            anomaly_count += 1

    # Cost estimates (per-engine, one-time snapshot)
    cost_critical = critical * COST_CRITICAL
    cost_warning = warning * COST_WARNING
    cost_healthy = healthy * COST_HEALTHY
    total_cost = cost_critical + cost_warning + cost_healthy

    return dict(
        total=total,
        healthy=healthy,
        warning=warning,
        critical=critical,
        rul_values=np.array(rul_values),
        avg_rul=float(np.mean(rul_values)),
        min_rul=float(np.min(rul_values)),
        max_rul=float(np.max(rul_values)),
        std_rul=float(np.std(rul_values)),
        avg_cycle=float(np.mean(cycle_values)),
        avg_deg_rate=float(np.mean(deg_rates)),
        anomaly_count=anomaly_count,
        availability=healthy / total,
        health_score=(1.0 - critical / total) * 100,
        cost_critical=cost_critical,
        cost_warning=cost_warning,
        cost_healthy=cost_healthy,
        total_cost=total_cost,
    )


# ============================================================================
# PAGE SECTIONS
# ============================================================================

def render_kpis(stats: Dict[str, Any], dataset_type: str):
    """Top-level KPI cards computed from live fleet data."""
    _section("KEY PERFORMANCE INDICATORS")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        score = stats["health_score"]
        score_type = "positive" if score >= 80 else ("neutral" if score >= 60 else "negative")
        st.markdown(
            _hud_metric("FLEET HEALTH SCORE", f"{score:.1f}%",
                        f"{stats['healthy']}/{stats['total']} engines healthy", score_type),
            unsafe_allow_html=True,
        )

    with col2:
        avail = stats["availability"] * 100
        avail_type = "positive" if avail >= 90 else ("neutral" if avail >= 70 else "negative")
        st.markdown(
            _hud_metric("FLEET AVAILABILITY", f"{avail:.1f}%",
                        f"{stats['healthy']} operational", avail_type),
            unsafe_allow_html=True,
        )

    with col3:
        total_cost = stats["total_cost"]
        cost_str = f"${total_cost:,.0f}"
        cost_type = "positive" if stats["critical"] == 0 else "negative"
        st.markdown(
            _hud_metric("EST. MAINTENANCE COST", cost_str,
                        f"{stats['critical']} emergency actions", cost_type),
            unsafe_allow_html=True,
        )

    with col4:
        ds_info = DATASET_INFO.get(dataset_type, {})
        best_rmse = ds_info.get("best_rmse", None)
        best_model = get_dataset_best_model(dataset_type, display=True)
        if best_rmse is not None:
            rmse_type = "positive" if best_rmse < 18 else ("neutral" if best_rmse < 25 else "negative")
            st.markdown(
                _hud_metric("BEST MODEL RMSE", f"{best_rmse:.1f}", best_model, rmse_type),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                _hud_metric("BEST MODEL RMSE", "N/A", "no model info", "neutral"),
                unsafe_allow_html=True,
            )

    # Second row: operational detail
    st.markdown("")  # spacer
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(_hud_metric("TOTAL ENGINES", str(stats["total"])), unsafe_allow_html=True)
    with c2:
        pct = stats["critical"] / stats["total"] * 100
        st.markdown(
            _hud_metric("CRITICAL", str(stats["critical"]), f"{pct:.1f}% of fleet", "negative" if stats["critical"] else "positive"),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            _hud_metric("AVG RUL", f"{stats['avg_rul']:.0f}", "cycles"),
            unsafe_allow_html=True,
        )
    with c4:
        min_type = "negative" if stats["min_rul"] < 30 else ("neutral" if stats["min_rul"] < 80 else "positive")
        st.markdown(
            _hud_metric("MIN RUL", f"{stats['min_rul']:.0f}", "lowest engine", min_type),
            unsafe_allow_html=True,
        )
    with c5:
        st.markdown(
            _hud_metric("ANOMALIES", str(stats["anomaly_count"]),
                        "engines flagged", "negative" if stats["anomaly_count"] else "positive"),
            unsafe_allow_html=True,
        )


def render_fleet_health(stats: Dict[str, Any], fleet: Dict[int, Any]):
    """Fleet health distribution charts built from real data."""
    _section("FLEET HEALTH OVERVIEW")

    col1, col2 = st.columns(2)

    with col1:
        # Donut chart of status distribution
        labels = []
        values = []
        colors = []
        for status, count, color in [
            ("Healthy", stats["healthy"], _GREEN),
            ("Warning", stats["warning"], _AMBER),
            ("Critical", stats["critical"], _RED),
        ]:
            if count > 0:
                labels.append(status)
                values.append(count)
                colors.append(color)

        fig = go.Figure(data=[go.Pie(
            labels=labels,
            values=values,
            hole=0.55,
            marker=dict(colors=colors),
            textfont=dict(color="white", family="Courier New"),
            textinfo="label+value",
        )])
        layout = _plotly_dark_layout("HEALTH STATUS DISTRIBUTION", 340)
        layout["annotations"] = [
            dict(text=str(stats["total"]), x=0.5, y=0.5,
                 font_size=28, font_color=_CYAN, font_family="Courier New",
                 showarrow=False)
        ]
        fig.update_layout(**layout)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # RUL histogram from real values
        rul_arr = stats["rul_values"]
        bin_colors = []
        # We'll color the histogram bars by status zones
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=rul_arr,
            nbinsx=15,
            marker_color=_CYAN,
            opacity=0.8,
        ))
        fig.add_vline(x=80, line_dash="dash", line_color=_AMBER,
                      annotation_text="WARNING", annotation_font_color=_AMBER,
                      annotation_font_size=10)
        fig.add_vline(x=30, line_dash="dash", line_color=_RED,
                      annotation_text="CRITICAL", annotation_font_color=_RED,
                      annotation_font_size=10)
        layout = _plotly_dark_layout("RUL DISTRIBUTION (CYCLES)", 340)
        layout["xaxis"]["title"] = dict(text="Remaining Useful Life", font=dict(color=_TEXT))
        layout["yaxis"]["title"] = dict(text="Engine Count", font=dict(color=_TEXT))
        fig.update_layout(**layout)
        st.plotly_chart(fig, use_container_width=True)


def render_cost_analysis(stats: Dict[str, Any], dataset_type: str):
    """Cost breakdown and projections derived entirely from fleet status counts."""
    _section("COST ANALYSIS")

    col1, col2 = st.columns(2)

    with col1:
        # Horizontal bar: cost by category
        categories = ["Emergency (Critical)", "Scheduled (Warning)", "Inspection (Healthy)"]
        costs = [stats["cost_critical"], stats["cost_warning"], stats["cost_healthy"]]
        counts = [stats["critical"], stats["warning"], stats["healthy"]]
        bar_colors = [_RED, _AMBER, _GREEN]

        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=categories,
            x=costs,
            orientation="h",
            marker_color=bar_colors,
            text=[f"${c:,.0f}  ({n} eng)" for c, n in zip(costs, counts)],
            textposition="auto",
            textfont=dict(color=_TEXT_LIGHT, family="Courier New", size=11),
        ))
        layout = _plotly_dark_layout("ESTIMATED MAINTENANCE COSTS BY CATEGORY", 340)
        layout["xaxis"]["title"] = dict(text="Cost (USD)", font=dict(color=_TEXT))
        fig.update_layout(**layout)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Cost summary metrics
        st.markdown(
            f"""<div style="background:{_PANEL_BG};border:1px solid {_BORDER};
            border-radius:6px;padding:1.2rem;font-family:{_FONT};margin-top:0.5rem;">
                <div style="color:{_CYAN};font-size:0.8rem;letter-spacing:2px;
                     margin-bottom:1rem;text-transform:uppercase;">COST BREAKDOWN</div>
                <table style="width:100%;color:{_TEXT};font-size:0.85rem;">
                    <tr>
                        <td style="padding:6px 0;">Emergency Maintenance ({stats['critical']} engines x ${COST_CRITICAL:,})</td>
                        <td style="text-align:right;color:{_RED};font-weight:bold;">${stats['cost_critical']:,}</td>
                    </tr>
                    <tr>
                        <td style="padding:6px 0;">Scheduled Maintenance ({stats['warning']} engines x ${COST_WARNING:,})</td>
                        <td style="text-align:right;color:{_AMBER};font-weight:bold;">${stats['cost_warning']:,}</td>
                    </tr>
                    <tr>
                        <td style="padding:6px 0;">Routine Inspection ({stats['healthy']} engines x ${COST_HEALTHY:,})</td>
                        <td style="text-align:right;color:{_GREEN};font-weight:bold;">${stats['cost_healthy']:,}</td>
                    </tr>
                    <tr style="border-top:1px solid {_BORDER};">
                        <td style="padding:10px 0;font-weight:bold;color:{_CYAN};">TOTAL ESTIMATED COST</td>
                        <td style="text-align:right;font-weight:bold;color:{_TEXT_LIGHT};font-size:1.1rem;">
                            ${stats['total_cost']:,}</td>
                    </tr>
                </table>
            </div>""",
            unsafe_allow_html=True,
        )

        # Potential savings note
        if stats["critical"] > 0:
            saved_if_predicted = stats["critical"] * (COST_CRITICAL - COST_WARNING)
            st.markdown(
                f"""<div style="background:#ff444411;border:1px solid #ff444444;
                border-radius:6px;padding:0.8rem;margin-top:0.8rem;font-family:{_FONT};
                font-size:0.8rem;color:{_RED};">
                    If all {stats['critical']} critical engine(s) had been caught at Warning stage,
                    estimated savings: <b>${saved_if_predicted:,}</b>
                </div>""",
                unsafe_allow_html=True,
            )


def render_model_performance(dataset_type: str):
    """Model performance summary from DATASET_INFO (real trained model metrics)."""
    _section("MODEL PERFORMANCE")

    ds_info = DATASET_INFO.get(dataset_type, {})
    model_perf = ds_info.get("model_performance", {})

    if not model_perf:
        st.info("No model performance data available for this dataset.")
        return

    col1, col2 = st.columns(2)

    with col1:
        # Bar chart: RMSE by model
        models = []
        rmse_vals = []
        r2_vals = []
        bar_colors = []
        best_model_key = ds_info.get("best_model", "")

        for model_key, metrics in sorted(model_perf.items(), key=lambda x: x[1].get("rank", 99)):
            display_name = MODEL_DISPLAY_NAMES.get(model_key, model_key)
            models.append(display_name)
            rmse_vals.append(metrics.get("rmse", 0))
            r2_vals.append(metrics.get("r2", 0))
            bar_colors.append(_CYAN if model_key == best_model_key else _BORDER)

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=models,
            y=rmse_vals,
            marker_color=bar_colors,
            text=[f"{r:.1f}" for r in rmse_vals],
            textposition="outside",
            textfont=dict(color=_TEXT, family="Courier New", size=11),
        ))
        layout = _plotly_dark_layout("RMSE BY MODEL (LOWER IS BETTER)", 360)
        layout["yaxis"]["title"] = dict(text="RMSE (cycles)", font=dict(color=_TEXT))
        fig.update_layout(**layout)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # R-squared comparison
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=models,
            y=r2_vals,
            marker_color=[_GREEN if v >= 0.8 else _AMBER if v >= 0.7 else _RED for v in r2_vals],
            text=[f"{r:.3f}" for r in r2_vals],
            textposition="outside",
            textfont=dict(color=_TEXT, family="Courier New", size=11),
        ))
        layout = _plotly_dark_layout("R-SQUARED BY MODEL (HIGHER IS BETTER)", 360)
        layout["yaxis"]["title"] = dict(text="R\u00b2", font=dict(color=_TEXT))
        layout["yaxis"]["range"] = [0, 1.05]
        fig.update_layout(**layout)
        st.plotly_chart(fig, use_container_width=True)

    # Summary table
    rows = []
    for model_key, metrics in sorted(model_perf.items(), key=lambda x: x[1].get("rank", 99)):
        rows.append({
            "Rank": metrics.get("rank", "-"),
            "Model": MODEL_DISPLAY_NAMES.get(model_key, model_key),
            "RMSE": f"{metrics.get('rmse', 0):.3f}",
            "MAE": f"{metrics.get('mae', 0):.3f}",
            "R\u00b2": f"{metrics.get('r2', 0):.3f}",
            "Ensemble Weight": f"{metrics.get('weight', 0):.0%}",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_recommendations(stats: Dict[str, Any], dataset_type: str):
    """Strategic recommendations generated from the actual fleet state."""
    _section("STRATEGIC RECOMMENDATIONS")

    col1, col2 = st.columns(2)

    # ---- Left column: situational insights based on real numbers ----
    with col1:
        st.markdown(
            f'<div style="color:{_CYAN};font-family:{_FONT};font-size:0.85rem;'
            f'letter-spacing:1.5px;margin-bottom:0.5rem;">FLEET INSIGHTS</div>',
            unsafe_allow_html=True,
        )

        # Insight 1: critical engines
        if stats["critical"] > 0:
            _insight_card(
                "IMMEDIATE ACTION REQUIRED",
                f"{stats['critical']} engine(s) in CRITICAL state (RUL below 30 cycles). "
                f"Schedule emergency maintenance to avoid unplanned downtime. "
                f"Estimated emergency cost: ${stats['cost_critical']:,}.",
                _RED,
            )

        # Insight 2: warning engines
        if stats["warning"] > 0:
            _insight_card(
                "SCHEDULED MAINTENANCE ADVISED",
                f"{stats['warning']} engine(s) in WARNING state (RUL 30-80 cycles). "
                f"Plan scheduled maintenance windows to prevent escalation to critical. "
                f"Estimated cost if addressed now: ${stats['cost_warning']:,}.",
                _AMBER,
            )

        # Insight 3: fleet availability
        avail = stats["availability"] * 100
        if avail >= 90:
            _insight_card(
                "FLEET AVAILABILITY STRONG",
                f"Fleet availability is {avail:.1f}% ({stats['healthy']}/{stats['total']} engines operational). "
                f"Current posture supports normal operations.",
                _GREEN,
            )
        elif avail >= 70:
            _insight_card(
                "FLEET AVAILABILITY DEGRADED",
                f"Fleet availability has dropped to {avail:.1f}%. "
                f"Consider accelerating maintenance on warning engines to restore capacity.",
                _AMBER,
            )
        else:
            _insight_card(
                "FLEET AVAILABILITY CRITICAL",
                f"Fleet availability is only {avail:.1f}%. "
                f"Multiple engines are non-operational. Prioritise maintenance triage immediately.",
                _RED,
            )

        # Insight 4: RUL spread
        if stats["std_rul"] > 30:
            _insight_card(
                "HIGH RUL VARIANCE",
                f"RUL standard deviation is {stats['std_rul']:.1f} cycles, indicating uneven "
                f"wear across the fleet (range {stats['min_rul']:.0f} - {stats['max_rul']:.0f}). "
                f"Consider staggering flight assignments to balance degradation.",
                _AMBER,
            )

        # Insight 5: anomalies
        if stats["anomaly_count"] > 0:
            _insight_card(
                "ANOMALIES DETECTED",
                f"{stats['anomaly_count']} engine(s) have triggered anomaly flags. "
                f"Investigate sensor data for these engines before next dispatch.",
                _RED,
            )

    # ---- Right column: strategic recommendations ----
    with col2:
        st.markdown(
            f'<div style="color:{_CYAN};font-family:{_FONT};font-size:0.85rem;'
            f'letter-spacing:1.5px;margin-bottom:0.5rem;">RECOMMENDED ACTIONS</div>',
            unsafe_allow_html=True,
        )

        ds_info = DATASET_INFO.get(dataset_type, {})
        best_model = get_dataset_best_model(dataset_type, display=True)
        best_rmse = ds_info.get("best_rmse", None)

        # Always-relevant recommendations
        priority_num = 1

        if stats["critical"] > 0:
            _insight_card(
                f"PRIORITY {priority_num}: GROUND CRITICAL ENGINES",
                f"Remove {stats['critical']} critical engine(s) from service and initiate "
                f"emergency maintenance. Cost: ${stats['cost_critical']:,}.",
                _RED,
            )
            priority_num += 1

        if stats["warning"] > 0:
            _insight_card(
                f"PRIORITY {priority_num}: SCHEDULE WARNING MAINTENANCE",
                f"Plan maintenance for {stats['warning']} warning engine(s) within the next "
                f"maintenance window to prevent escalation. Proactive cost: ${stats['cost_warning']:,} "
                f"vs ${stats['warning'] * COST_CRITICAL:,} if they reach critical.",
                _AMBER,
            )
            priority_num += 1

        if best_rmse is not None:
            quality = "high" if best_rmse < 18 else ("moderate" if best_rmse < 25 else "limited")
            _insight_card(
                f"PRIORITY {priority_num}: LEVERAGE PREDICTION MODELS",
                f"Best model ({best_model}) achieves RMSE {best_rmse:.1f} cycles "
                f"({quality} accuracy). Run ensemble predictions on warning engines "
                f"to refine maintenance timing and reduce unnecessary early interventions.",
                _CYAN,
            )
            priority_num += 1

        # Cost optimisation note
        if stats["total"] > 0:
            _insight_card(
                f"PRIORITY {priority_num}: OPTIMISE MAINTENANCE SPEND",
                f"Current estimated fleet maintenance cost is ${stats['total_cost']:,}. "
                f"Shifting maintenance from reactive (emergency) to predictive (scheduled) "
                f"can reduce per-engine cost from ${COST_CRITICAL:,} to ${COST_WARNING:,} "
                f"-- a {((COST_CRITICAL - COST_WARNING) / COST_CRITICAL * 100):.0f}% saving per engine.",
                _GREEN,
            )
            priority_num += 1

        # Dataset-specific recommendation
        fault_types = ds_info.get("fault_types", [])
        if len(fault_types) > 1:
            _insight_card(
                f"PRIORITY {priority_num}: MULTI-FAULT MONITORING",
                f"Dataset {dataset_type} covers {len(fault_types)} fault modes "
                f"({', '.join(fault_types)}). Ensure maintenance inspections address "
                f"all degradation pathways, not just the primary failure mode.",
                _CYAN,
            )
        conditions = ds_info.get("conditions", 1)
        if conditions > 1:
            _insight_card(
                f"PRIORITY {priority_num}: OPERATING CONDITION AWARENESS",
                f"Dataset {dataset_type} spans {conditions} operating conditions "
                f"({ds_info.get('condition_desc', '')}). Engine wear profiles vary "
                f"significantly across conditions -- factor this into scheduling.",
                _CYAN,
            )


# ============================================================================
# MODEL VALIDATION (LIVE PREDICTIONS vs SIMULATED RUL)
# ============================================================================

def render_model_validation(fleet: Dict[int, Any], dataset_type: str):
    """
    Run live ensemble predictions on fleet engines and compare against
    the simulated (ground-truth) RUL.  This demonstrates that the trained
    models genuinely work on real C-MAPSS data.
    """
    _section("LIVE MODEL VALIDATION")

    mm = get_model_manager()
    sim = get_simulator(dataset_type)

    if mm is None or sim is None:
        st.markdown(
            f'<div style="color:{_TEXT};font-family:{_FONT};font-size:0.85rem;">'
            f'Load models and initialize fleet to see live validation results.</div>',
            unsafe_allow_html=True,
        )
        return

    if st.button("Run Live Validation on All Engines", key="run_validation", type="primary"):
        results = []
        progress = st.progress(0)
        engine_ids = list(fleet.keys())

        for i, eid in enumerate(engine_ids):
            engine = fleet[eid]
            try:
                # Need at least a few cycles for meaningful prediction
                if engine.current_index < 5:
                    continue

                sensor_df = sim.create_sensor_dataframe(engine, sequence_length=50)
                pred = mm.predict_ensemble(
                    sensor_df, dataset_type,
                    sequence_length=50,
                    actual_rul=engine.current_rul,
                )

                actual_rul = engine.current_rul
                predicted_rul = pred.ensemble_rul
                error = predicted_rul - actual_rul

                results.append({
                    'Engine': f"ENG-{eid:03d}",
                    'Actual RUL': round(actual_rul, 1),
                    'Predicted RUL': round(predicted_rul, 1),
                    'Error': round(error, 1),
                    'Abs Error': round(abs(error), 1),
                    'Confidence': f"{pred.ensemble_confidence * 100:.0f}%",
                    'Agreement': f"{pred.model_agreement * 100:.0f}%",
                    'Best Model': pred.best_model,
                })

                # Record for accuracy tracking
                record_prediction(
                    st.session_state, eid, predicted_rul, actual_rul,
                    dataset_type, "ensemble", pred.ensemble_confidence,
                )
                # Also record individual model predictions
                for ip in pred.individual_predictions:
                    record_prediction(
                        st.session_state, eid, ip.predicted_rul, actual_rul,
                        dataset_type, ip.model_name, ip.confidence,
                    )

            except Exception as e:
                st.caption(f"Engine {eid}: {e}")

            progress.progress((i + 1) / len(engine_ids))

        if not results:
            st.warning("No predictions could be generated. Run some flight cycles first.")
            return

        st.session_state['last_validation'] = results

    # Display results (from session state so they persist)
    results = st.session_state.get('last_validation', [])
    if not results:
        st.markdown(
            f'<div style="color:{_TEXT};font-family:{_FONT};font-size:0.85rem;">'
            f'Click the button above to run ensemble predictions on all fleet engines '
            f'and compare against simulated RUL.</div>',
            unsafe_allow_html=True,
        )
        return

    df = pd.DataFrame(results)

    # Accuracy metrics
    errors = np.array([r['Error'] for r in results])
    abs_errors = np.array([r['Abs Error'] for r in results])
    actuals = np.array([r['Actual RUL'] for r in results])
    preds = np.array([r['Predicted RUL'] for r in results])

    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(abs_errors))
    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((actuals - np.mean(actuals)) ** 2)
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-6)) if ss_tot > 1e-6 else 0.0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        rmse_type = "positive" if rmse < 20 else ("neutral" if rmse < 30 else "negative")
        st.markdown(_hud_metric("LIVE RMSE", f"{rmse:.1f}", "cycles", rmse_type), unsafe_allow_html=True)
    with c2:
        st.markdown(_hud_metric("LIVE MAE", f"{mae:.1f}", "cycles"), unsafe_allow_html=True)
    with c3:
        r2_type = "positive" if r2 > 0.7 else ("neutral" if r2 > 0.4 else "negative")
        st.markdown(_hud_metric("LIVE R\u00b2", f"{r2:.3f}", "", r2_type), unsafe_allow_html=True)
    with c4:
        st.markdown(_hud_metric("ENGINES TESTED", str(len(results)), ""), unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        # Scatter: predicted vs actual
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=actuals, y=preds,
            mode='markers',
            marker=dict(color=_CYAN, size=10, line=dict(width=1, color=_DARK_BG)),
            text=[r['Engine'] for r in results],
            hoverinfo='text+x+y',
            name='Engines',
        ))
        # Perfect prediction line
        line_range = [0, max(max(actuals), max(preds)) + 10]
        fig.add_trace(go.Scatter(
            x=line_range, y=line_range,
            mode='lines',
            line=dict(color=_GREEN, dash='dash', width=1),
            name='Perfect Prediction',
        ))
        fig.update_layout(**_plotly_dark_layout("PREDICTED vs ACTUAL RUL", 380))
        fig.update_layout(
            xaxis_title="Actual RUL (cycles)",
            yaxis_title="Predicted RUL (cycles)",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Bar chart: per-engine error
        bar_colors = [_GREEN if abs(e) < 10 else _AMBER if abs(e) < 20 else _RED
                      for e in errors]
        fig = go.Figure(data=[go.Bar(
            x=[r['Engine'] for r in results],
            y=abs_errors,
            marker_color=bar_colors,
            text=[f"{e:.1f}" for e in abs_errors],
            textposition='outside',
            textfont=dict(color=_TEXT, family="Courier New", size=9),
        )])
        fig.update_layout(**_plotly_dark_layout("PREDICTION ERROR PER ENGINE", 380))
        fig.update_layout(yaxis_title="Absolute Error (cycles)")
        st.plotly_chart(fig, use_container_width=True)

    # Results table
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Show accumulated accuracy from prediction history
    accuracy = compute_prediction_accuracy(st.session_state)
    if accuracy.get('has_data'):
        _insight_card(
            "ACCUMULATED PREDICTION ACCURACY",
            f"Over {accuracy['n_predictions']} predictions: "
            f"RMSE = {accuracy['rmse']:.1f}, "
            f"MAE = {accuracy['mae']:.1f}, "
            f"R\u00b2 = {accuracy['r2']:.3f}. "
            f"Mean bias = {accuracy['mean_error']:+.1f} cycles.",
            _CYAN,
        )


# ============================================================================
# MAIN RENDER ENTRY POINT
# ============================================================================

def render(dashboard_data: Dict[str, Any]):
    """Render the executive summary page.

    ``dashboard_data`` is accepted for interface compatibility with the
    multi-page router, but this page pulls all data from session state
    via the dashboard_api so that metrics are always live.
    """

    # Determine active dataset
    dataset_type = active_dataset()
    if dataset_type is None:
        dataset_type = "FD001"

    # Page title
    st.markdown(
        f"""<div style="color:{_CYAN};font-family:{_FONT};font-size:1.5rem;
        letter-spacing:3px;text-transform:uppercase;text-align:center;
        margin-bottom:0.3rem;">EXECUTIVE SUMMARY</div>
        <div style="color:#5a8fa8;font-family:{_FONT};font-size:0.75rem;
        text-align:center;letter-spacing:2px;margin-bottom:1.5rem;">
        DATASET {dataset_type} | {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}
        </div>""",
        unsafe_allow_html=True,
    )

    # Check for initialised fleet
    if not has_fleet(dataset_type):
        st.markdown(
            f"""<div style="background:{_PANEL_BG};border:1px solid {_BORDER};
            border-radius:6px;padding:2rem;text-align:center;font-family:{_FONT};
            margin:2rem 0;">
                <div style="color:{_CYAN};font-size:1.1rem;margin-bottom:0.5rem;
                     letter-spacing:2px;">NO FLEET INITIALISED</div>
                <div style="color:{_TEXT};font-size:0.85rem;">
                    Use the sidebar to select a dataset and initialise the fleet.<br/>
                    Once engines are running, this page will show live KPIs,
                    cost analysis, model performance, and strategic recommendations.
                </div>
            </div>""",
            unsafe_allow_html=True,
        )

        # Still show model performance even without fleet
        render_model_performance(dataset_type)
        return

    # Fetch live fleet data
    fleet = get_fleet(dataset_type)
    stats = _fleet_stats(fleet)

    if not stats:
        st.warning("Fleet data is empty. Re-initialise the fleet from the sidebar.")
        return

    # Render all sections
    render_kpis(stats, dataset_type)
    render_fleet_health(stats, fleet)
    render_cost_analysis(stats, dataset_type)
    render_model_performance(dataset_type)
    render_model_validation(fleet, dataset_type)
    render_recommendations(stats, dataset_type)

    # Footer timestamp
    st.markdown(
        f"""<div style="background:#0d1b2a;border-top:1px solid {_BORDER};
        padding:1rem;text-align:center;color:#5a8fa8;font-family:{_FONT};
        font-size:0.7rem;letter-spacing:1px;margin-top:2rem;">
        EXECUTIVE SUMMARY GENERATED {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |
        FLEETGUARD PREDICTIVE MAINTENANCE SYSTEM
        </div>""",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page entry point (called when Streamlit loads this page)
# ---------------------------------------------------------------------------
render({})
