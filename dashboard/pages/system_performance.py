"""
pages/system_performance.py - System Performance Page

Technical performance monitoring for the predictive maintenance system,
including model performance, system health, and analytics.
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
import pandas as pd
import plotly.graph_objects as go

from config.settings import config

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
    
    # # System diagnostics
    # st.subheader("System Diagnostics")
    # render_system_diagnostics()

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
    """Render model performance comparison using comparison_summary_FD00X.csv files"""

    # st.subheader("Model Performance Analysis")

    # === Select Dataset ===
    dataset = st.selectbox("Select Dataset", ["FD001", "FD002", "FD003", "FD004"], index=0)

    # === Locate the correct comparison summary file ===
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    summary_path = os.path.join(base_dir, "outputs", f"comparison_summary_{dataset}.csv")

    if not os.path.exists(summary_path):
        st.error(f"❌ Comparison summary not found: {summary_path}")
        return

    # === Load the CSV ===
    df_performance = pd.read_csv(summary_path)

    # Normalize column names
    df_performance.columns = [c.strip().replace("±", "_").replace(" ", "_") for c in df_performance.columns]

    # Clean numeric columns
    numeric_cols = ["RMSE", "MAE", "R²", "NASA_Score", "Acc_10", "Acc_20", "R²_Final", "Pearson", "Training_Time"]
    for col in numeric_cols:
        if col in df_performance.columns:
            df_performance[col] = df_performance[col].astype(str).str.replace("%", "", regex=False)
            df_performance[col] = pd.to_numeric(df_performance[col], errors="coerce")

    # === Display overview metrics ===
    st.markdown(f"### 📘 Model Performance Summary for {dataset}")

    best_model_row = df_performance.loc[df_performance["R²"].idxmax()]
    best_model = best_model_row["Architecture"]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Best Model", best_model)
    with col2:
        st.metric("Best R²", f"{best_model_row['R²']:.3f}")
    with col3:
        st.metric("Lowest RMSE", f"{df_performance['RMSE'].min():.3f}")
    with col4:
        st.metric("Avg Accuracy (±20%)", f"{df_performance['Acc_20'].mean():.2f}%")

    st.markdown("---")

    # === Visualization 1: R² Comparison ===
    fig1 = go.Figure()
    fig1.add_trace(go.Bar(
        x=df_performance["Architecture"],
        y=df_performance["R²"],
        marker_color="#2E86AB",
        text=df_performance["R²"].round(3),
        textposition='outside'
    ))
    fig1.update_layout(
        title="Model R² Comparison",
        xaxis_title="Model Architecture",
        yaxis_title="R² Score",
        height=400
    )
    st.plotly_chart(fig1, use_container_width=True)

    # === Visualization 2: RMSE vs Accuracy (±20%) ===
    if "RMSE" in df_performance.columns and "Acc_20" in df_performance.columns:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=df_performance["RMSE"],
            y=df_performance["Acc_20"],
            mode="markers+text",
            text=df_performance["Architecture"],
            textposition="top center",
            marker=dict(
                size=df_performance["NASA_Score"] * 2 if "NASA_Score" in df_performance.columns else 20,
                color=df_performance["MAE"],
                colorscale="Viridis_r",
                showscale=True,
                colorbar=dict(title="MAE")
            )
        ))
        fig2.update_layout(
            title="RMSE vs Accuracy (±20%) — Bubble = NASA Score",
            xaxis_title="RMSE",
            yaxis_title="Accuracy ±20 (%)",
            height=400
        )
        st.plotly_chart(fig2, use_container_width=True)

    # === Display Table ===
    st.subheader("Detailed Model Performance Table")

    def highlight_best(col):
        if col.name in ["R²", "Acc_20", "Acc_10"]:
            max_val = col.max()
            return ['background-color: #d4edda;color:black' if v == max_val else '' for v in col]
        elif col.name in ["RMSE", "MAE"]:
            min_val = col.min()
            return ['background-color: #d4edda;color:black' if v == min_val else '' for v in col]
        return [''] * len(col)

    styled_df = df_performance.style.apply(highlight_best)
    st.dataframe(styled_df, use_container_width=True, hide_index=True)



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

# def render_system_diagnostics():
#     """Render system diagnostics and health checks"""
    
#     col1, col2 = st.columns(2)
    
#     with col1:
#         st.subheader("System Health Checks")
        
#         # Define health checks
#         health_checks = [
#             {'Component': 'Model Loading', 'Status': 'Healthy', 'Last Check': '2 min ago', 'Response Time': '0.8s'},
#             {'Component': 'Database Connection', 'Status': 'Healthy', 'Last Check': '1 min ago', 'Response Time': '0.05s'},
#             {'Component': 'Data Pipeline', 'Status': 'Healthy', 'Last Check': '5 min ago', 'Response Time': '2.1s'},
#             {'Component': 'Alert System', 'Status': 'Healthy', 'Last Check': '3 min ago', 'Response Time': '0.3s'},
#             {'Component': 'API Endpoints', 'Status': 'Warning', 'Last Check': '1 min ago', 'Response Time': '1.8s'},
#             {'Component': 'File Storage', 'Status': 'Healthy', 'Last Check': '4 min ago', 'Response Time': '0.4s'},
#         ]
        
#         df_health = pd.DataFrame(health_checks)
        
#         # Style based on status
#         def style_status(status):
#             if status == 'Healthy':
#                 return 'background-color: #d4edda; color: #155724'
#             elif status == 'Warning':
#                 return 'background-color: #fff3cd; color: #856404'
#             elif status == 'Critical':
#                 return 'background-color: #f8d7da; color: #721c24'
#             return ''
        
#         styled_df = df_health.style.applymap(style_status, subset=['Status'])
#         st.dataframe(styled_df, use_container_width=True, hide_index=True)
        
#         # System logs
#         st.subheader("Recent System Logs")
        
#         log_entries = [
#             {'Timestamp': '2024-09-27 10:45:23', 'Level': 'INFO', 'Message': 'Model ensemble prediction completed successfully'},
#             {'Timestamp': '2024-09-27 10:44:15', 'Level': 'INFO', 'Message': 'Dashboard data refresh completed'},
#             {'Timestamp': '2024-09-27 10:43:02', 'Level': 'WARNING', 'Message': 'API response time exceeded threshold (1.8s)'},
#             {'Timestamp': '2024-09-27 10:42:18', 'Level': 'INFO', 'Message': 'Fleet health assessment updated'},
#             {'Timestamp': '2024-09-27 10:41:33', 'Level': 'INFO', 'Message': 'New RUL predictions generated for 68 engines'},
#         ]
        
#         for log in log_entries:
#             level = log['Level']
#             if level == 'ERROR':
#                 st.error(f"**{log['Timestamp']}** - {log['Message']}")
#             elif level == 'WARNING':
#                 st.warning(f"**{log['Timestamp']}** - {log['Message']}")
#             else:
#                 st.info(f"**{log['Timestamp']}** - {log['Message']}")
    
#     with col2:
#         st.subheader("Model Drift Detection")
        
#         # Generate drift detection data
#         model_names = ['Ensemble', 'Transformer', 'CNN-LSTM', 'ResNet-LSTM', 'LSTM']
#         drift_scores = np.random.uniform(0.05, 0.25, len(model_names))
        
#         # Create drift monitoring chart
#         fig = go.Figure()
        
#         colors = ['#4CAF50' if score < 0.15 else '#FFB300' if score < 0.25 else '#FF4444' for score in drift_scores]
        
#         fig.add_trace(go.Bar(
#             x=model_names,
#             y=drift_scores,
#             marker_color=colors,
#             text=[f'{score:.3f}' for score in drift_scores],
#             textposition='outside'
#         ))
        
#         # Add threshold lines
#         fig.add_hline(y=0.15, line_dash="dash", line_color="orange", 
#                      annotation_text="Warning Threshold")
#         fig.add_hline(y=0.25, line_dash="dash", line_color="red", 
#                      annotation_text="Critical Threshold")
        
#         fig.update_layout(
#             title="Model Drift Scores",
#             xaxis_title="Model",
#             yaxis_title="Drift Score",
#             height=300
#         )
        
#         st.plotly_chart(fig, use_container_width=True)
        
#         # Performance degradation alerts
#         st.subheader("Performance Alerts")
        
#         performance_alerts = [
#             {'Alert': 'Model drift detected in LSTM model', 'Severity': 'Medium', 'Time': '1 hour ago'},
#             {'Alert': 'API response time increasing', 'Severity': 'Low', 'Time': '15 minutes ago'},
#             {'Alert': 'Database connection pool 80% utilized', 'Severity': 'Medium', 'Time': '30 minutes ago'},
#         ]
        
#         for alert in performance_alerts:
#             severity = alert['Severity']
#             if severity == 'High':
#                 st.error(f"🔴 **{alert['Alert']}** - {alert['Time']}")
#             elif severity == 'Medium':
#                 st.warning(f"🟡 **{alert['Alert']}** - {alert['Time']}")
#             else:
#                 st.info(f"🔵 **{alert['Alert']}** - {alert['Time']}")
        
#         # System recommendations
#         st.subheader("System Recommendations")
        
#         recommendations = [
#             "Consider retraining LSTM model due to drift",
#             "Optimize API endpoints for better response time",
#             "Schedule database maintenance during low-usage period",
#             "Update model ensemble weights based on recent performance"
#         ]
        
#         for i, rec in enumerate(recommendations, 1):
#             st.markdown(f"{i}. {rec}")

if __name__ == "__main__":
    st.set_page_config(page_title="System Performance", page_icon="⚙️", layout="wide")

dashboard_data = {
    "fleet_health": st.session_state.get("fleet", {}),
    "performance_metrics": st.session_state.get("performance_metrics", {}),
}

render(dashboard_data)