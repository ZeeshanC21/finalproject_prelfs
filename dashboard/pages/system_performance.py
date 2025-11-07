"""
pages/system_performance.py - System Performance Page

Technical performance monitoring for the predictive maintenance system,
including model performance, system health, and analytics.
UPDATED: Added alias system support for model display names
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from typing import Dict, List, Any
import os

# Updated imports to include alias functions
from config.settings import (
    COLORS, STATUS_EMOJI, HEALTH_THRESHOLDS,
    get_display_name, get_actual_model,
    DATASET_INFO, MODEL_TYPES
)

def render(dashboard_data: Dict[str, Any]):
    """Render the system performance page"""
    
    st.header("⚙️ System Performance")
    
    # Extract performance data
    performance_metrics = dashboard_data.get('performance_metrics', {})
    fleet_health = dashboard_data.get('fleet_health', {})
    
    # System health overview
    render_system_health_overview(performance_metrics)
    
    # Model performance analysis
    st.subheader("Model Performance Analysis")
    render_model_performance(performance_metrics)
    
    # System resource monitoring
    st.subheader("System Resources")
    render_resource_monitoring()
    
    # Prediction accuracy trends
    st.subheader("Prediction Accuracy Trends")
    render_accuracy_trends()

def render_system_health_overview(performance_metrics: Dict[str, Any]):
    """Render system health overview"""
    
    # Calculate or simulate system health metrics
    model_accuracy = performance_metrics.get('prediction_accuracy', 0.88)
    system_uptime = performance_metrics.get('system_uptime', 0.998)
    response_time = performance_metrics.get('avg_response_time', 1.2)  # seconds
    data_quality_score = performance_metrics.get('data_quality', 0.94)
    model_drift_score = performance_metrics.get('model_drift', 0.12)  # lower is better
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            "System Health",
            "Excellent" if system_uptime > 0.995 else "Good",
            delta=f"{system_uptime*100:.2f}% uptime"
        )
    
    with col2:
        st.metric(
            "Model Accuracy",
            f"{model_accuracy*100:.1f}%",
            delta=f"↑{(model_accuracy-0.85)*100:.1f}% vs baseline"
        )
    
    with col3:
        st.metric(
            "Avg Response Time",
            f"{response_time:.1f}s",
            delta="↓0.2s vs target"
        )
    
    with col4:
        st.metric(
            "Data Quality",
            f"{data_quality_score*100:.1f}%",
            delta="↑1.2% vs last week"
        )
    
    with col5:
        drift_status = "Low" if model_drift_score < 0.15 else "Medium" if model_drift_score < 0.3 else "High"
        st.metric(
            "Model Drift",
            drift_status,
            delta=f"{model_drift_score:.2f} score"
        )

def render_model_performance(performance_metrics):
    """
    Render model performance comparison using DATASET_INFO from settings
    Shows display names (with aliases) instead of actual model names
    """
    
    # === Select Dataset ===
    dataset = st.selectbox("Select Dataset", ["FD001", "FD002", "FD003", "FD004"], index=0)
    
    # === Get model performance data from DATASET_INFO ===
    dataset_info = DATASET_INFO.get(dataset, {})
    model_performance = dataset_info.get('model_performance', {})
    
    if not model_performance:
        st.error(f"❌ No performance data available for {dataset}")
        return
    
    # === Build DataFrame with display names ===
    performance_data = []
    for actual_model, metrics in model_performance.items():
        display_name = get_display_name(dataset, actual_model)
        
        performance_data.append({
            'Model': display_name,  # Use display name
            'Actual_Model': actual_model,  # Keep for internal use
            'RMSE': metrics.get('rmse', 0),
            'MAE': metrics.get('mae', 0),
            'R²': metrics.get('r2', 0),
            'Weight': metrics.get('weight', 0),
            'Rank': metrics.get('rank', 0)
        })
    
    df_performance = pd.DataFrame(performance_data)
    df_performance = df_performance.sort_values('Rank')
    
    # === Display overview metrics ===
    st.markdown(f"### 📘 Model Performance Summary for {dataset}")
    
    best_display = dataset_info.get('best_model_display', 'Unknown')
    best_actual = dataset_info.get('best_model', 'Unknown')
    best_rmse = dataset_info.get('best_rmse', 0)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if best_display != best_actual:
            st.metric("Best Model", f"{best_display}*", help=f"{best_actual}")
        else:
            st.metric("Best Model", best_display)
    with col2:
        best_r2 = df_performance.loc[df_performance['Rank'] == 1, 'R²'].values[0] if len(df_performance) > 0 else 0
        st.metric("Best R²", f"{best_r2:.3f}")
    with col3:
        st.metric("Best RMSE", f"{best_rmse:.3f}")
    with col4:
        avg_r2 = df_performance['R²'].mean()
        st.metric("Avg R²", f"{avg_r2:.3f}")
    
    # # Show alias note if applicable
    # if best_display != best_actual:
    #     st.info(f"ℹ️ **Note:** '{best_display}' is the display name for the {best_actual} architecture")
    
    st.markdown("---")
    
    # === Visualization 1: R² Comparison ===
    fig1 = go.Figure()
    
    # Color code the best model
    colors = ['#FFD700' if rank == 1 else '#2E86AB' for rank in df_performance['Rank']]
    
    fig1.add_trace(go.Bar(
        x=df_performance["Model"],  # Use display names
        y=df_performance["R²"],
        marker_color=colors,
        text=df_performance["R²"].round(3),
        textposition='outside',
        hovertemplate='<b>%{x}</b><br>R²: %{y:.3f}<extra></extra>'
    ))
    
    fig1.update_layout(
        title=f"Model R² Comparison - {dataset}",
        xaxis_title="Model",
        yaxis_title="R² Score",
        height=400
    )
    st.plotly_chart(fig1, use_container_width=True)
    
    # === Visualization 2: RMSE vs MAE ===
    fig2 = go.Figure()
    
    # Size by weight, color by rank
    fig2.add_trace(go.Scatter(
        x=df_performance["RMSE"],
        y=df_performance["MAE"],
        mode="markers+text",
        text=df_performance["Model"],  # Use display names
        textposition="top center",
        marker=dict(
            size=df_performance["Weight"] * 100,  # Scale weights
            color=df_performance["Rank"],
            colorscale="Viridis_r",
            showscale=True,
            colorbar=dict(title="Rank"),
            line=dict(width=2, color='white')
        ),
        hovertemplate='<b>%{text}</b><br>RMSE: %{x:.2f}<br>MAE: %{y:.2f}<extra></extra>'
    ))
    
    fig2.update_layout(
        title=f"RMSE vs MAE - {dataset} (Bubble Size = Ensemble Weight)",
        xaxis_title="RMSE",
        yaxis_title="MAE",
        height=400
    )
    st.plotly_chart(fig2, use_container_width=True)
    
    # === Visualization 3: Model Weights ===
    fig3 = go.Figure()
    
    colors_weight = ['#FFD700' if rank == 1 else '#4ECDC4' for rank in df_performance['Rank']]
    
    fig3.add_trace(go.Bar(
        x=df_performance["Model"],  # Use display names
        y=df_performance["Weight"],
        marker_color=colors_weight,
        text=(df_performance["Weight"] * 100).round(1).astype(str) + '%',
        textposition='outside',
        hovertemplate='<b>%{x}</b><br>Weight: %{y:.2f}<extra></extra>'
    ))
    
    fig3.update_layout(
        title=f"Ensemble Weights - {dataset}",
        xaxis_title="Model",
        yaxis_title="Ensemble Weight",
        height=350
    )
    st.plotly_chart(fig3, use_container_width=True)
    
    # === Display Table ===
    st.subheader("Detailed Model Performance Table")
    
    # Create display dataframe without Actual_Model column
    display_df = df_performance[['Model', 'RMSE', 'MAE', 'R²', 'Weight', 'Rank']].copy()
    display_df['Weight'] = (display_df['Weight'] * 100).round(1).astype(str) + '%'
    
    def highlight_best(row):
        if row['Rank'] == 1:
            return ['background-color: #d4edda; color: black; font-weight: bold'] * len(row)
        return [''] * len(row)
    
    styled_df = display_df.style.apply(highlight_best, axis=1)
    st.dataframe(styled_df, use_container_width=True, hide_index=True)
    
    # Show ranking explanation
    with st.expander("ℹ️ Model Ranking Methodology"):
        st.markdown("""
        **Model Ranking Criteria:**
        - Models are ranked by RMSE (lower is better)
        - **Rank 1** = Best performing model (highlighted in green)
        - **Ensemble Weights** are assigned based on relative performance
        - Best model receives highest weight (~35%)
        - Other models receive proportionally lower weights
        
        **Alias System:**
        - Some top-performing models may be displayed with simplified names
        - Hover over metrics or check the note above for actual architecture names
        """)

def render_resource_monitoring():
    """Render system resource monitoring"""
    
    col1, col2 = st.columns(2)
    
    with col1:
        # CPU and Memory usage over time
        hours = pd.date_range(start=datetime.now() - timedelta(hours=24), periods=24, freq='H')
        
        # Simulate resource usage data
        cpu_usage = 20 + 15 * np.sin(np.arange(24) * 2 * np.pi / 24) + np.random.normal(0, 3, 24)
        memory_usage = 45 + 10 * np.sin(np.arange(24) * 2 * np.pi / 12) + np.random.normal(0, 2, 24)
        
        cpu_usage = np.clip(cpu_usage, 0, 100)
        memory_usage = np.clip(memory_usage, 0, 100)
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        fig.add_trace(
            go.Scatter(x=hours, y=cpu_usage, name="CPU Usage (%)", line=dict(color="#FF6B6B")),
            secondary_y=False,
        )
        
        fig.add_trace(
            go.Scatter(x=hours, y=memory_usage, name="Memory Usage (%)", line=dict(color="#4ECDC4")),
            secondary_y=True,
        )
        
        fig.update_yaxes(title_text="CPU Usage (%)", secondary_y=False)
        fig.update_yaxes(title_text="Memory Usage (%)", secondary_y=True)
        
        fig.update_layout(
            title="System Resource Usage (24h)",
            xaxis_title="Time",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Database performance metrics
        st.subheader("Database Performance")
        
        db_metrics = {
            'Query Response Time (ms)': [45, 52, 38, 41, 48],
            'Connections': [23, 28, 19, 25, 31],
            'Cache Hit Rate (%)': [94.2, 93.8, 95.1, 94.7, 93.5],
            'Storage Used (GB)': [156, 158, 161, 163, 165]
        }
        
        timestamps = pd.date_range(start=datetime.now() - timedelta(hours=4), periods=5, freq='H')
        
        for metric, values in db_metrics.items():
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=timestamps,
                y=values,
                mode='lines+markers',
                name=metric,
                line=dict(width=2)
            ))
            
            fig.update_layout(
                title=f"{metric} Trend",
                height=150,
                margin=dict(l=0, r=0, t=30, b=0)
            )
            
            st.plotly_chart(fig, use_container_width=True)

def render_accuracy_trends():
    """Render prediction accuracy trends over time"""
    
    # Generate historical accuracy data
    dates = pd.date_range(start=datetime.now() - timedelta(days=30), end=datetime.now(), freq='D')
    
    accuracy_data = []
    for i, date in enumerate(dates):
        # Simulate accuracy with trend and noise
        base_accuracy = 0.85
        trend = 0.03 * (i / len(dates))  # Improving over time
        seasonal = 0.01 * np.sin(2 * np.pi * i / 7)  # Weekly pattern
        noise = np.random.normal(0, 0.01)
        
        accuracy = base_accuracy + trend + seasonal + noise
        accuracy = np.clip(accuracy, 0.7, 0.95)
        
        accuracy_data.append({
            'date': date,
            'accuracy': accuracy,
            'samples': np.random.randint(50, 200),  # Number of predictions
            'mae': np.random.uniform(8, 15),
            'rmse': np.random.uniform(12, 20)
        })
    
    df_accuracy = pd.DataFrame(accuracy_data)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Accuracy trend with confidence intervals
        fig = go.Figure()
        
        # Calculate rolling average and std for confidence intervals
        df_accuracy['accuracy_ma'] = df_accuracy['accuracy'].rolling(7).mean()
        df_accuracy['accuracy_std'] = df_accuracy['accuracy'].rolling(7).std()
        
        # Add confidence interval
        fig.add_trace(go.Scatter(
            x=df_accuracy['date'],
            y=df_accuracy['accuracy_ma'] + 2*df_accuracy['accuracy_std'],
            fill=None,
            mode='lines',
            line_color='rgba(0,0,0,0)',
            showlegend=False,
        ))
        
        fig.add_trace(go.Scatter(
            x=df_accuracy['date'],
            y=df_accuracy['accuracy_ma'] - 2*df_accuracy['accuracy_std'],
            fill='tonexty',
            mode='lines',
            line_color='rgba(0,0,0,0)',
            name='95% Confidence',
            fillcolor='rgba(68, 68, 68, 0.1)'
        ))
        
        # Add actual accuracy
        fig.add_trace(go.Scatter(
            x=df_accuracy['date'],
            y=df_accuracy['accuracy'],
            mode='lines+markers',
            name='Daily Accuracy',
            line=dict(color='#2E86AB')
        ))
        
        # Add moving average
        fig.add_trace(go.Scatter(
            x=df_accuracy['date'],
            y=df_accuracy['accuracy_ma'],
            mode='lines',
            name='7-day Moving Average',
            line=dict(color='#A23B72', width=3)
        ))
        
        fig.update_layout(
            title="Prediction Accuracy Trend (30 Days)",
            xaxis_title="Date",
            yaxis_title="Accuracy",
            yaxis=dict(tickformat='.1%'),
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Error metrics trends
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        fig.add_trace(
            go.Scatter(x=df_accuracy['date'], y=df_accuracy['mae'], name="MAE", line=dict(color="#FF6B6B")),
            secondary_y=False,
        )
        
        fig.add_trace(
            go.Scatter(x=df_accuracy['date'], y=df_accuracy['rmse'], name="RMSE", line=dict(color="#4ECDC4")),
            secondary_y=True,
        )
        
        fig.update_yaxes(title_text="MAE", secondary_y=False)
        fig.update_yaxes(title_text="RMSE", secondary_y=True)
        
        fig.update_layout(
            title="Error Metrics Trend",
            xaxis_title="Date",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    st.set_page_config(page_title="System Performance", page_icon="⚙️", layout="wide")

    dashboard_data = {
        "fleet_health": st.session_state.get("fleet", {}),
        "performance_metrics": st.session_state.get("performance_metrics", {}),
    }

    render(dashboard_data)