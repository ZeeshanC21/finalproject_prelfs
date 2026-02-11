"""
pages/system_performance.py - Model Performance Analytics

Model performance monitoring and cross-dataset analysis for the
predictive maintenance system. Uses real training metrics from DATASET_INFO.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from typing import Dict, Any

from config.settings import (
    DATASET_INFO, DATASETS, MODEL_TYPES, MODEL_DISPLAY_NAMES,
    get_display_name, get_dataset_best_model,
)
from core.dashboard_api import active_dataset, get_fleet, has_fleet, get_model_manager
from algorithms.engine_algorithms import compute_prediction_accuracy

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
BORDER = "#1a3a5c"

MODEL_COLORS = {
    "lstm_autoencoder": CYAN,
    "gru_lstm": GREEN,
    "multi_branch": ORANGE,
    "resnet_lstm": RED,
}


def _section(title: str):
    """Render a themed section header."""
    st.markdown(
        f'<div style="color:{CYAN}; font-family:{FONT}; font-size:1.1rem; '
        f'letter-spacing:2px; text-transform:uppercase; border-bottom:1px solid {BORDER}; '
        f'padding-bottom:0.5rem; margin:1.5rem 0 1rem 0;">{title}</div>',
        unsafe_allow_html=True,
    )


def _dark_layout(**overrides) -> dict:
    """Return a base Plotly layout dict with the cockpit dark theme."""
    base = dict(
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(family=FONT, color=TEXT),
        margin=dict(l=50, r=30, t=40, b=40),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
    )
    base.update(overrides)
    return base


# ===================================================================
# Main render
# ===================================================================

def render(dashboard_data: Dict[str, Any]):
    """Render the Model Performance Analytics page."""

    st.markdown(
        f'<h2 style="color:{CYAN}; font-family:{FONT}; letter-spacing:3px;">'
        f'MODEL PERFORMANCE ANALYTICS</h2>',
        unsafe_allow_html=True,
    )

    # --- Section 1: Model Performance Comparison ---
    _render_model_performance_comparison()

    # --- Section 2: Cross-Dataset Analysis ---
    _render_cross_dataset_analysis()

    # --- Section 3: Model Architecture Details ---
    _render_architecture_details()

    # --- Section 4: Prediction Quality ---
    _render_prediction_quality()


# ===================================================================
# Section 1 - Model Performance Comparison
# ===================================================================

def _render_model_performance_comparison():
    _section("Model Performance Comparison")

    dataset = st.selectbox(
        "Select Dataset",
        DATASETS,
        index=0,
        key="perf_dataset_select",
    )

    info = DATASET_INFO.get(dataset, {})
    perf = info.get("model_performance", {})
    if not perf:
        st.warning(f"No performance data available for {dataset}.")
        return

    # Build dataframe
    rows = []
    for model_key, metrics in perf.items():
        rows.append(
            {
                "Model": get_display_name(dataset, model_key),
                "model_key": model_key,
                "RMSE": metrics.get("rmse", 0),
                "MAE": metrics.get("mae", 0),
                "R2": metrics.get("r2", 0),
                "Weight": metrics.get("weight", 0),
                "Rank": metrics.get("rank", 0),
            }
        )
    df = pd.DataFrame(rows).sort_values("Rank")

    # --- KPI row ---
    best_model_display = get_dataset_best_model(dataset, display=True)
    best_rmse = info.get("best_rmse", 0)
    best_r2 = df.loc[df["Rank"] == 1, "R2"].values[0] if len(df) else 0
    avg_r2 = df["R2"].mean()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Best Model", best_model_display)
    with c2:
        st.metric("Best RMSE", f"{best_rmse:.3f}")
    with c3:
        st.metric("Best R\u00b2", f"{best_r2:.3f}")
    with c4:
        st.metric("Avg R\u00b2", f"{avg_r2:.3f}")

    # --- RMSE / MAE grouped bar chart ---
    fig_bar = go.Figure()

    bar_colors_rmse = [MODEL_COLORS.get(k, CYAN) for k in df["model_key"]]
    bar_colors_mae = [
        f"rgba({int(c[1:3],16)},{int(c[3:5],16)},{int(c[5:7],16)},0.55)"
        for c in bar_colors_rmse
    ]

    fig_bar.add_trace(go.Bar(
        x=df["Model"], y=df["RMSE"], name="RMSE",
        marker_color=bar_colors_rmse,
        text=df["RMSE"].round(2), textposition="outside",
        textfont=dict(color=TEXT, family=FONT),
    ))
    fig_bar.add_trace(go.Bar(
        x=df["Model"], y=df["MAE"], name="MAE",
        marker_color=bar_colors_mae,
        text=df["MAE"].round(2), textposition="outside",
        textfont=dict(color=TEXT, family=FONT),
    ))

    fig_bar.update_layout(
        **_dark_layout(
            barmode="group",
            height=420,
            title=dict(text=f"RMSE & MAE Comparison  //  {dataset}", font=dict(color=CYAN, family=FONT)),
            legend=dict(font=dict(color=TEXT, family=FONT)),
            yaxis_title="Error (cycles)",
        )
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # --- R2 horizontal bar chart ---
    fig_r2 = go.Figure()
    colors_r2 = [MODEL_COLORS.get(k, CYAN) for k in df["model_key"]]

    fig_r2.add_trace(go.Bar(
        y=df["Model"], x=df["R2"], orientation="h",
        marker_color=colors_r2,
        text=df["R2"].round(3), textposition="inside",
        textfont=dict(color="#0f1923", family=FONT, size=13),
    ))
    fig_r2.update_layout(
        **_dark_layout(
            height=300,
            title=dict(text=f"R\u00b2 Score Comparison  //  {dataset}", font=dict(color=CYAN, family=FONT)),
            xaxis_title="R\u00b2",
            xaxis=dict(range=[0, 1], gridcolor=BORDER, zerolinecolor=BORDER),
            yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
        )
    )
    st.plotly_chart(fig_r2, use_container_width=True)


# ===================================================================
# Section 2 - Cross-Dataset Analysis
# ===================================================================

def _render_cross_dataset_analysis():
    _section("Cross-Dataset Analysis")

    table_rows = []
    for ds in DATASETS:
        info = DATASET_INFO.get(ds, {})
        best_key = info.get("best_model", "")
        best_display = get_display_name(ds, best_key)
        best_rmse = info.get("best_rmse", 0)
        conditions = info.get("conditions", 0)
        faults = info.get("faults", 0)
        fault_types = ", ".join(info.get("fault_types", []))
        train_n = info.get("train_trajectories", 0)
        test_n = info.get("test_trajectories", 0)

        # Best R2 for the winning model
        best_r2 = info.get("model_performance", {}).get(best_key, {}).get("r2", 0)

        table_rows.append(
            {
                "Dataset": ds,
                "Best Model": best_display,
                "RMSE": f"{best_rmse:.3f}",
                "R\u00b2": f"{best_r2:.3f}",
                "Conditions": conditions,
                "Fault Modes": faults,
                "Fault Types": fault_types,
                "Train / Test": f"{train_n} / {test_n}",
            }
        )

    df_cross = pd.DataFrame(table_rows)
    st.dataframe(df_cross, use_container_width=True, hide_index=True)

    # Radar chart: best RMSE per dataset for each model
    fig_radar = go.Figure()

    for model_key in MODEL_TYPES:
        rmse_vals = []
        for ds in DATASETS:
            m = DATASET_INFO.get(ds, {}).get("model_performance", {}).get(model_key, {})
            rmse_vals.append(m.get("rmse", 0))

        display = MODEL_DISPLAY_NAMES.get(model_key, model_key)
        color = MODEL_COLORS.get(model_key, CYAN)

        fig_radar.add_trace(go.Scatterpolar(
            r=rmse_vals,
            theta=DATASETS,
            fill="toself",
            name=display,
            line=dict(color=color),
            fillcolor=f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.12)",
        ))

    fig_radar.update_layout(
        **_dark_layout(
            height=460,
            title=dict(text="RMSE Across All Datasets  //  Radar", font=dict(color=CYAN, family=FONT)),
            polar=dict(
                bgcolor=BG,
                radialaxis=dict(visible=True, color=TEXT, gridcolor=BORDER),
                angularaxis=dict(color=TEXT, gridcolor=BORDER),
            ),
            legend=dict(font=dict(color=TEXT, family=FONT)),
        )
    )
    st.plotly_chart(fig_radar, use_container_width=True)


# ===================================================================
# Section 3 - Model Architecture Details
# ===================================================================

def _render_architecture_details():
    _section("Model Architecture Details")

    dataset = st.selectbox(
        "Dataset for Architecture View",
        DATASETS,
        index=0,
        key="arch_dataset_select",
    )

    info = DATASET_INFO.get(dataset, {})
    perf = info.get("model_performance", {})
    if not perf:
        st.info("No model data for this dataset.")
        return

    rows = []
    for model_key in MODEL_TYPES:
        m = perf.get(model_key, {})
        rows.append(
            {
                "Rank": m.get("rank", "-"),
                "Model": get_display_name(dataset, model_key),
                "Architecture Key": model_key,
                "RMSE": m.get("rmse", 0),
                "MAE": m.get("mae", 0),
                "R\u00b2": m.get("r2", 0),
                "Ensemble Weight": f"{m.get('weight', 0) * 100:.0f}%",
            }
        )
    rows.sort(key=lambda r: r["Rank"] if isinstance(r["Rank"], int) else 99)
    df_arch = pd.DataFrame(rows)
    st.dataframe(df_arch, use_container_width=True, hide_index=True)

    # Ensemble weight donut chart
    labels = [get_display_name(dataset, k) for k in MODEL_TYPES]
    weights = [perf.get(k, {}).get("weight", 0) for k in MODEL_TYPES]
    colors = [MODEL_COLORS.get(k, CYAN) for k in MODEL_TYPES]

    fig_donut = go.Figure(go.Pie(
        labels=labels,
        values=weights,
        hole=0.55,
        marker=dict(colors=colors, line=dict(color=BG, width=2)),
        textfont=dict(family=FONT, color=TEXT),
        textinfo="label+percent",
    ))
    fig_donut.update_layout(
        **_dark_layout(
            height=380,
            title=dict(
                text=f"Ensemble Weight Distribution  //  {dataset}",
                font=dict(color=CYAN, family=FONT),
            ),
            legend=dict(font=dict(color=TEXT, family=FONT)),
            showlegend=True,
        )
    )
    st.plotly_chart(fig_donut, use_container_width=True)


# ===================================================================
# Section 4 - Prediction Quality
# ===================================================================

def _render_prediction_quality():
    _section("Prediction Quality")

    ds = active_dataset()
    if ds is None:
        ds = "FD001"

    fleet_ready = has_fleet(ds)
    mm = get_model_manager()

    if not fleet_ready or mm is None:
        st.markdown(
            f'<p style="color:{TEXT}; font-family:{FONT};">'
            f'Initialize a fleet and load models to view live prediction quality metrics. '
            f'Showing static training metrics for <b>{ds}</b> below.</p>',
            unsafe_allow_html=True,
        )
        _show_static_quality(ds)
        return

    # Fleet is live -- derive quality from fleet engines
    fleet = get_fleet(ds)
    if not fleet:
        _show_static_quality(ds)
        return

    rul_values = []
    for eid, engine in fleet.items():
        if hasattr(engine, "current_rul"):
            rul_values.append(engine.current_rul)

    if not rul_values:
        _show_static_quality(ds)
        return

    rul_arr = np.array(rul_values, dtype=float)
    mean_rul = float(np.mean(rul_arr))
    std_rul = float(np.std(rul_arr))
    min_rul = float(np.min(rul_arr))
    max_rul = float(np.max(rul_arr))

    # Data quality heuristic based on RUL spread vs mean
    cv = std_rul / mean_rul if mean_rul > 0 else 1.0
    quality_score = max(0.0, min(1.0, 1.0 - cv))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Fleet Engines", len(rul_values))
    with c2:
        st.metric("Mean RUL", f"{mean_rul:.1f}")
    with c3:
        st.metric("RUL Spread", f"{min_rul:.0f} - {max_rul:.0f}")
    with c4:
        color = GREEN if quality_score > 0.7 else ORANGE if quality_score > 0.4 else RED
        st.metric("Data Quality Score", f"{quality_score:.2f}")

    # Gauge for quality score
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=quality_score * 100,
        number=dict(suffix="%", font=dict(color=TEXT, family=FONT)),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor=TEXT, tickfont=dict(color=TEXT, family=FONT)),
            bar=dict(color=CYAN),
            bgcolor=BORDER,
            steps=[
                dict(range=[0, 40], color=RED),
                dict(range=[40, 70], color=ORANGE),
                dict(range=[70, 100], color=GREEN),
            ],
            threshold=dict(line=dict(color=TEXT, width=2), thickness=0.75, value=quality_score * 100),
        ),
        title=dict(text="Prediction Data Quality", font=dict(color=CYAN, family=FONT)),
    ))
    fig_gauge.update_layout(**_dark_layout(height=320))
    st.plotly_chart(fig_gauge, use_container_width=True)

    # Show accumulated prediction accuracy from Algorithm 5 tracking
    accuracy = compute_prediction_accuracy(st.session_state)
    if accuracy.get('has_data'):
        _section("Live Prediction Accuracy (from Validation Runs)")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Predictions", accuracy['n_predictions'])
        with c2:
            st.metric("Live RMSE", f"{accuracy['rmse']:.1f}")
        with c3:
            st.metric("Live MAE", f"{accuracy['mae']:.1f}")
        with c4:
            st.metric("Live R\u00b2", f"{accuracy['r2']:.3f}")

        # Per-model breakdown
        model_data = accuracy.get('model_metrics', {})
        if model_data:
            rows = []
            for model_name, metrics in model_data.items():
                rows.append({
                    'Model': model_name,
                    'Predictions': metrics['count'],
                    'RMSE': f"{metrics['rmse']:.1f}",
                    'MAE': f"{metrics['mae']:.1f}",
                    'Mean Bias': f"{metrics['mean_error']:+.1f}",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _show_static_quality(dataset: str):
    """Display static quality summary from DATASET_INFO when fleet is not live."""
    info = DATASET_INFO.get(dataset, {})
    perf = info.get("model_performance", {})
    if not perf:
        return

    r2_vals = [m.get("r2", 0) for m in perf.values()]
    rmse_vals = [m.get("rmse", 0) for m in perf.values()]
    avg_r2 = float(np.mean(r2_vals))
    avg_rmse = float(np.mean(rmse_vals))
    best_rmse = info.get("best_rmse", 0)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Models Trained", len(perf))
    with c2:
        st.metric("Avg R\u00b2", f"{avg_r2:.3f}")
    with c3:
        st.metric("Avg RMSE", f"{avg_rmse:.2f}")
    with c4:
        st.metric("Best RMSE", f"{best_rmse:.3f}")

    # Small bar comparing RMSE across models
    models = [get_display_name(dataset, k) for k in perf]
    rmses = [perf[k].get("rmse", 0) for k in perf]
    colors = [MODEL_COLORS.get(k, CYAN) for k in perf]

    fig = go.Figure(go.Bar(
        x=models, y=rmses,
        marker_color=colors,
        text=[f"{v:.1f}" for v in rmses], textposition="outside",
        textfont=dict(color=TEXT, family=FONT),
    ))
    fig.update_layout(
        **_dark_layout(
            height=320,
            title=dict(text=f"Training RMSE  //  {dataset}", font=dict(color=CYAN, family=FONT)),
            yaxis_title="RMSE (cycles)",
        )
    )
    st.plotly_chart(fig, use_container_width=True)


# ===================================================================
# Standalone entry point
# ===================================================================

# Page entry point (called when Streamlit loads this page)
render({})
