"""
components/visualization.py - Visualization Components

Chart and visualization components for the aircraft engine predictive maintenance dashboard.
Provides reusable plotting functions and interactive visualizations.
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple

from config.settings import config

def create_rul_distribution_chart(rul_values: List[float], title: str = "RUL Distribution") -> go.Figure:
    """Create RUL distribution histogram"""
    
    fig = go.Figure()
    
    # Create histogram with color coding based on RUL ranges
    colors = []
    for rul in rul_values:
        if rul < 20:
            colors.append('#FF4444')  # Critical
        elif rul < 50:
            colors.append('#FFB300')  # Warning
        else:
            colors.append('#4CAF50')  # Healthy
    
    fig.add_trace(go.Histogram(
        x=rul_values,
        nbinsx=20,
        marker=dict(
            color=colors,
            opacity=0.7
        ),
        name='RUL Distribution'
    ))
    
    # Add threshold lines
    fig.add_vline(x=20, line_dash="dash", line_color="red", 
                  annotation_text="Critical Threshold")
    fig.add_vline(x=50, line_dash="dash", line_color="orange", 
                  annotation_text="Warning Threshold")
    
    fig.update_layout(
        title=title,
        xaxis_title="Remaining Useful Life (cycles)",
        yaxis_title="Number of Engines",
        showlegend=False,
        height=400
    )
    
    return fig

def create_health_status_pie_chart(status_counts: Dict[str, int], title: str = "Fleet Health Status") -> go.Figure:
    """Create health status pie chart"""
    
    color_scheme = config.get_color_scheme()
    colors = [color_scheme.get(status.lower(), '#9E9E9E') for status in status_counts.keys()]
    
    fig = go.Figure(data=[go.Pie(
        labels=list(status_counts.keys()),
        values=list(status_counts.values()),
        hole=0.4,
        marker=dict(colors=colors),
        textinfo='label+percent+value',
        textposition='outside'
    )])
    
    fig.update_layout(
        title=title,
        showlegend=True,
        height=400
    )
    
    return fig

def create_rul_trend_chart(engine_data: Dict[str, List], engine_id: str) -> go.Figure:
    """Create RUL trend chart for a specific engine"""
    
    dates = engine_data.get('dates', [])
    rul_values = engine_data.get('rul_values', [])
    confidence_values = engine_data.get('confidence_values', [])
    
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    # RUL trend line
    fig.add_trace(
        go.Scatter(
            x=dates, 
            y=rul_values, 
            mode='lines+markers',
            name='Predicted RUL',
            line=dict(color='#2E86AB', width=3),
            marker=dict(size=6)
        ),
        secondary_y=False
    )
    
    # Confidence area
    if confidence_values:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=confidence_values,
                mode='lines',
                name='Confidence',
                line=dict(color='#A23B72', width=2),
                yaxis='y2'
            ),
            secondary_y=True
        )
    
    # Add threshold lines
    fig.add_hline(y=20, line_dash="dash", line_color="red", 
                  annotation_text="Critical Threshold")
    fig.add_hline(y=50, line_dash="dash", line_color="orange", 
                  annotation_text="Warning Threshold")
    
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="RUL (cycles)", secondary_y=False)
    fig.update_yaxes(title_text="Confidence", secondary_y=True)
    
    fig.update_layout(
        title=f"RUL Trend Analysis - Engine {engine_id}",
        height=400
    )
    
    return fig

def create_model_performance_comparison(performance_data: List[Dict[str, Any]]) -> go.Figure:
    """Create model performance comparison chart"""
    
    df = pd.DataFrame(performance_data)
    
    fig = go.Figure()
    
    # Add bars for each metric
    metrics = ['Accuracy (%)', 'RMSE', 'Inference Time (ms)']
    colors = ['#2E86AB', '#A23B72', '#F18F01']
    
    for i, metric in enumerate(metrics):
        if metric in df.columns:
            # Normalize RMSE and Inference Time for better comparison (inverse)
            if metric in ['RMSE', 'Inference Time (ms)']:
                values = 100 / df[metric]  # Inverse for better visualization
                name = f"{metric} (Inverse)"
            else:
                values = df[metric]
                name = metric
            
            fig.add_trace(go.Bar(
                name=name,
                x=df['Model'],
                y=values,
                marker_color=colors[i],
                opacity=0.8
            ))
    
    fig.update_layout(
        title="Model Performance Comparison",
        xaxis_title="Model Architecture",
        yaxis_title="Performance Score",
        barmode='group',
        height=400
    )
    
    return fig

def create_fleet_overview_dashboard(fleet_health: Dict[str, Any]) -> go.Figure:
    """Create comprehensive fleet overview dashboard"""
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Health Status Distribution', 'RUL Distribution', 
                       'Engine Criticality', 'Maintenance Priority'),
        specs=[[{"type": "pie"}, {"type": "histogram"}],
               [{"type": "bar"}, {"type": "scatter"}]]
    )
    
    # Health status pie chart
    health_counts = {}
    rul_values = []
    priority_scores = []
    engine_ids = []
    
    for engine_id, engine_data in fleet_health.items():
        status = engine_data.get('health_status', 'UNKNOWN')
        health_counts[status] = health_counts.get(status, 0) + 1
        
        rul_pred = engine_data.get('rul_prediction', {})
        if isinstance(rul_pred, dict):
            rul = rul_pred.get('predicted_rul', 0)
        else:
            rul = rul_pred if rul_pred else 0
        rul_values.append(rul)
        
        priority = engine_data.get('maintenance_priority', 0)
        priority_scores.append(priority)
        engine_ids.append(engine_id)
    
    # Add pie chart
    fig.add_trace(
        go.Pie(labels=list(health_counts.keys()), values=list(health_counts.values())),
        row=1, col=1
    )
    
    # Add RUL histogram
    fig.add_trace(
        go.Histogram(x=rul_values, nbinsx=15, name="RUL Distribution"),
        row=1, col=2
    )
    
    # Add criticality bar chart
    critical_engines = [(eid, rul) for eid, rul in zip(engine_ids, rul_values) if rul < 50]
    critical_engines.sort(key=lambda x: x[1])  # Sort by RUL
    
    if critical_engines:
        fig.add_trace(
            go.Bar(x=[ce[0] for ce in critical_engines[:10]], 
                   y=[ce[1] for ce in critical_engines[:10]], 
                   name="Critical Engines"),
            row=2, col=1
        )
    
    # Add priority scatter plot
    colors = ['red' if rul < 20 else 'orange' if rul < 50 else 'green' for rul in rul_values]
    
    fig.add_trace(
        go.Scatter(x=rul_values, y=priority_scores, mode='markers',
                  marker=dict(color=colors, size=8),
                  text=engine_ids, name="Engine Priority"),
        row=2, col=2
    )
    
    fig.update_layout(height=800, showlegend=False)
    
    return fig

def create_alert_trends_chart(alert_history: List[Dict[str, Any]], days: int = 30) -> go.Figure:
    """Create alert trends chart"""
    
    # Generate trend data
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    date_range = pd.date_range(start=start_date, end=end_date, freq='D')
    
    # Initialize data structure
    trend_data = {date: {'CRITICAL': 0, 'WARNING': 0, 'CAUTION': 0, 'INFO': 0} 
                 for date in date_range}
    
    # Count alerts by date and severity
    for alert in alert_history:
        alert_date = alert.get('timestamp')
        if isinstance(alert_date, str):
            alert_date = datetime.fromisoformat(alert_date)
        
        if alert_date and start_date <= alert_date <= end_date:
            date_key = alert_date.date()
            severity = alert.get('severity', 'INFO')
            
            for date in date_range:
                if date.date() == date_key:
                    trend_data[date][severity] += 1
                    break
    
    fig = go.Figure()
    
    colors = {'CRITICAL': '#FF4444', 'WARNING': '#FFB300', 'CAUTION': '#FFA726', 'INFO': '#2196F3'}
    
    for severity in ['INFO', 'CAUTION', 'WARNING', 'CRITICAL']:
        values = [trend_data[date][severity] for date in date_range]
        
        fig.add_trace(go.Scatter(
            x=date_range,
            y=values,
            fill='tonexty' if severity != 'INFO' else 'tozeroy',
            mode='none',
            name=severity,
            fillcolor=colors[severity],
            line=dict(color=colors[severity])
        ))
    
    fig.update_layout(
        title=f"Alert Trends - Last {days} Days",
        xaxis_title="Date",
        yaxis_title="Number of Alerts",
        hovermode='x unified',
        height=400
    )
    
    return fig

def create_maintenance_gantt_chart(maintenance_schedule: List[Dict[str, Any]]) -> go.Figure:
    """Create Gantt chart for maintenance scheduling"""
    
    if not maintenance_schedule:
        # Create empty chart
        fig = go.Figure()
        fig.update_layout(
            title="Maintenance Schedule",
            xaxis_title="Timeline",
            yaxis_title="Engines",
            height=400
        )
        return fig
    
    df = pd.DataFrame(maintenance_schedule)
    
    # Color mapping for maintenance types
    maintenance_colors = {
        'A-Check': '#4CAF50',
        'B-Check': '#FFB300', 
        'C-Check': '#FF9800',
        'D-Check': '#FF5722',
        'Engine Change': '#F44336',
        'Borescope': '#9C27B0',
        'Performance Restore': '#3F51B5'
    }
    
    fig = go.Figure()
    
    for i, row in df.iterrows():
        start_date = row.get('scheduled_date', datetime.now())
        if isinstance(start_date, str):
            start_date = datetime.fromisoformat(start_date)
        
        duration = row.get('estimated_duration', 24)  # hours
        end_date = start_date + timedelta(hours=duration)
        
        maintenance_type = row.get('maintenance_type', 'Unknown')
        color = maintenance_colors.get(maintenance_type, '#9E9E9E')
        
        fig.add_trace(go.Scatter(
            x=[start_date, end_date, end_date, start_date, start_date],
            y=[i, i, i+0.8, i+0.8, i],
            fill='toself',
            fillcolor=color,
            line=dict(color=color, width=0),
            mode='lines',
            name=f"{row.get('engine_id', 'Unknown')} - {maintenance_type}",
            text=f"{maintenance_type}<br>Duration: {duration}h",
            hovertemplate='%{text}<extra></extra>'
        ))
    
    fig.update_layout(
        title="Maintenance Schedule",
        xaxis_title="Timeline",
        yaxis_title="Maintenance Items",
        height=max(400, len(df) * 40),
        showlegend=False
    )
    
    return fig

def create_sensor_monitoring_chart(sensor_data: Dict[str, List], sensors: List[str]) -> go.Figure:
    """Create real-time sensor monitoring chart"""
    
    fig = make_subplots(
        rows=len(sensors), cols=1,
        subplot_titles=sensors,
        shared_xaxes=True,
        vertical_spacing=0.02
    )
    
    timestamps = sensor_data.get('timestamps', [])
    
    for i, sensor in enumerate(sensors):
        values = sensor_data.get(sensor, [])
        
        if values:
            fig.add_trace(
                go.Scatter(
                    x=timestamps,
                    y=values,
                    mode='lines',
                    name=sensor,
                    line=dict(width=2),
                    showlegend=False
                ),
                row=i+1, col=1
            )
    
    fig.update_layout(
        title="Real-Time Sensor Monitoring",
        height=len(sensors) * 150,
        showlegend=False
    )
    
    return fig

def create_prediction_confidence_chart(predictions: Dict[str, Any]) -> go.Figure:
    """Create prediction confidence visualization"""
    
    model_types = list(predictions.keys())
    rul_predictions = [predictions[model].get('predicted_rul', 0) for model in model_types]
    confidences = [predictions[model].get('confidence', 0) for model in model_types]
    
    fig = go.Figure()
    
    # Scatter plot with bubble size based on confidence
    fig.add_trace(go.Scatter(
        x=model_types,
        y=rul_predictions,
        mode='markers',
        marker=dict(
            size=[c*50 for c in confidences],  # Scale confidence for visibility
            color=confidences,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Confidence"),
            sizemode='diameter',
            sizemin=10
        ),
        text=[f"Confidence: {c:.2f}" for c in confidences],
        hovertemplate='%{x}<br>RUL: %{y}<br>%{text}<extra></extra>'
    ))
    
    fig.update_layout(
        title="Model Predictions with Confidence Levels",
        xaxis_title="Model Type",
        yaxis_title="Predicted RUL (cycles)",
        height=400
    )
    
    return fig

def create_cost_savings_chart(cost_data: Dict[str, List]) -> go.Figure:
    """Create cost savings trend chart"""
    
    months = cost_data.get('months', [])
    baseline_costs = cost_data.get('baseline_costs', [])
    actual_costs = cost_data.get('actual_costs', [])
    savings = cost_data.get('savings', [])
    
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    # Cost comparison bars
    fig.add_trace(
        go.Bar(name='Baseline Costs', x=months, y=baseline_costs, 
               marker_color='#FF6B6B', opacity=0.7),
        secondary_y=False
    )
    
    fig.add_trace(
        go.Bar(name='Actual Costs', x=months, y=actual_costs, 
               marker_color='#4ECDC4', opacity=0.7),
        secondary_y=False
    )
    
    # Savings line
    fig.add_trace(
        go.Scatter(x=months, y=savings, mode='lines+markers',
                  name='Monthly Savings', line=dict(color='#45B7D1', width=3)),
        secondary_y=True
    )
    
    fig.update_xaxes(title_text="Month")
    fig.update_yaxes(title_text="Cost (Million USD)", secondary_y=False)
    fig.update_yaxes(title_text="Savings (Million USD)", secondary_y=True)
    
    fig.update_layout(
        title="Cost Savings Analysis",
        height=400,
        barmode='group'
    )
    
    return fig

def create_engine_health_heatmap(fleet_health: Dict[str, Any]) -> go.Figure:
    """Create engine health status heatmap"""
    
    # Prepare data for heatmap
    engine_ids = list(fleet_health.keys())
    datasets = list(set(engine_data.get('dataset_type', 'Unknown') 
                       for engine_data in fleet_health.values()))
    
    # Create matrix for heatmap
    health_matrix = []
    health_text = []
    
    for dataset in datasets:
        dataset_engines = [eid for eid, data in fleet_health.items() 
                          if data.get('dataset_type', 'Unknown') == dataset]
        
        row_values = []
        row_text = []
        
        for engine_id in dataset_engines[:10]:  # Limit to 10 engines per dataset
            engine_data = fleet_health[engine_id]
            health_status = engine_data.get('health_status', 'UNKNOWN')
            
            rul_pred = engine_data.get('rul_prediction', {})
            if isinstance(rul_pred, dict):
                rul = rul_pred.get('predicted_rul', 0)
            else:
                rul = rul_pred if rul_pred else 0
            
            # Convert health status to numeric value
            health_value = {'CRITICAL': 0, 'WARNING': 1, 'CAUTION': 2, 'HEALTHY': 3}.get(health_status, 1)
            
            row_values.append(health_value)
            row_text.append(f"{engine_id}<br>Status: {health_status}<br>RUL: {rul:.0f}")
        
        if row_values:
            health_matrix.append(row_values)
            health_text.append(row_text)
    
    if health_matrix:
        fig = go.Figure(data=go.Heatmap(
            z=health_matrix,
            text=health_text,
            texttemplate='%{text}',
            textfont={"size": 10},
            colorscale=[[0, '#FF4444'], [0.33, '#FFB300'], [0.67, '#FFA726'], [1, '#4CAF50']],
            showscale=True,
            colorbar=dict(
                tickvals=[0, 1, 2, 3],
                ticktext=['Critical', 'Warning', 'Caution', 'Healthy'],
                title="Health Status"
            )
        ))
        
        fig.update_layout(
            title="Fleet Health Status Heatmap",
            xaxis_title="Engines",
            yaxis_title="Dataset Type",
            height=400
        )
    else:
        fig = go.Figure()
        fig.update_layout(title="No fleet health data available")
    
    return fig

def create_performance_radar_chart(performance_metrics: Dict[str, float]) -> go.Figure:
    """Create radar chart for system performance metrics"""
    
    metrics = list(performance_metrics.keys())
    values = list(performance_metrics.values())
    
    # Normalize values to 0-100 scale for better visualization
    normalized_values = []
    for metric, value in performance_metrics.items():
        if 'accuracy' in metric.lower() or 'efficiency' in metric.lower():
            normalized_values.append(value * 100)
        elif 'time' in metric.lower():
            normalized_values.append(max(0, 100 - value * 20))  # Inverse for response time
        else:
            normalized_values.append(value * 100)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=normalized_values,
        theta=metrics,
        fill='toself',
        name='Current Performance',
        fillcolor='rgba(46, 134, 171, 0.3)',
        line=dict(color='#2E86AB', width=2)
    ))
    
    # Add target performance line
    target_values = [90] * len(metrics)  # 90% target for all metrics
    
    fig.add_trace(go.Scatterpolar(
        r=target_values,
        theta=metrics,
        mode='lines',
        name='Target Performance',
        line=dict(color='#FF6B6B', width=2, dash='dash')
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )
        ),
        title="System Performance Overview",
        height=400
    )
    
    return fig

def create_interactive_fleet_map(fleet_locations: List[Dict[str, Any]]) -> go.Figure:
    """Create interactive map showing fleet locations and health status"""
    
    # Sample locations if none provided
    if not fleet_locations:
        fleet_locations = [
            {'engine_id': 'ENG_001', 'lat': 40.7128, 'lon': -74.0060, 'location': 'JFK Airport', 'health': 'HEALTHY'},
            {'engine_id': 'ENG_002', 'lat': 34.0522, 'lon': -118.2437, 'location': 'LAX Airport', 'health': 'WARNING'},
            {'engine_id': 'ENG_003', 'lat': 51.4700, 'lon': -0.4543, 'location': 'LHR Airport', 'health': 'CRITICAL'},
            {'engine_id': 'ENG_004', 'lat': 35.6762, 'lon': 139.6503, 'location': 'NRT Airport', 'health': 'HEALTHY'},
            {'engine_id': 'ENG_005', 'lat': 25.2532, 'lon': 55.3657, 'location': 'DXB Airport', 'health': 'CAUTION'}
        ]
    
    # Color mapping for health status
    color_map = {'HEALTHY': 'green', 'WARNING': 'orange', 'CAUTION': 'yellow', 'CRITICAL': 'red'}
    
    df = pd.DataFrame(fleet_locations)
    df['color'] = df['health'].map(color_map)
    df['size'] = df['health'].map({'CRITICAL': 15, 'WARNING': 12, 'CAUTION': 10, 'HEALTHY': 8})
    
    fig = go.Figure()
    
    for health_status in df['health'].unique():
        status_df = df[df['health'] == health_status]
        
        fig.add_trace(go.Scattermapbox(
            lat=status_df['lat'],
            lon=status_df['lon'],
            mode='markers',
            marker=dict(
                size=status_df['size'],
                color=status_df['color']
            ),
            text=status_df['engine_id'],
            hovertemplate='<b>%{text}</b><br>Location: %{customdata}<br>Status: ' + health_status + '<extra></extra>',
            customdata=status_df['location'],
            name=health_status
        ))
    
    fig.update_layout(
        mapbox=dict(
            style='open-street-map',
            center=dict(lat=40, lon=0),
            zoom=1
        ),
        title="Fleet Geographic Distribution",
        height=500
    )
    
    return fig

def create_maintenance_cost_breakdown(cost_breakdown: Dict[str, float]) -> go.Figure:
    """Create maintenance cost breakdown chart"""
    
    categories = list(cost_breakdown.keys())
    costs = list(cost_breakdown.values())
    
    # Create sunburst chart for hierarchical cost breakdown
    fig = go.Figure(go.Sunburst(
        labels=categories,
        parents=[''] * len(categories),
        values=costs,
        branchvalues="total",
        hovertemplate='<b>%{label}</b><br>Cost: $%{value:,.0f}<extra></extra>'
    ))
    
    fig.update_layout(
        title="Maintenance Cost Breakdown",
        height=400
    )
    
    return fig

# Utility functions for chart generation
def get_color_palette(n_colors: int) -> List[str]:
    """Get a color palette for charts"""
    base_colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#4CAF50', '#FFB300', '#9C27B0']
    return base_colors[:n_colors] if n_colors <= len(base_colors) else base_colors * (n_colors // len(base_colors) + 1)

def format_hover_template(base_template: str, additional_fields: Dict[str, str]) -> str:
    """Format hover template with additional fields"""
    template = base_template
    for field, value in additional_fields.items():
        template += f"<br>{field}: {value}"
    template += "<extra></extra>"
    return template

def apply_theme_styling(fig: go.Figure, theme: str = 'light') -> go.Figure:
    """Apply theme styling to figure"""
    if theme == 'dark':
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='white'
        )
    return fig