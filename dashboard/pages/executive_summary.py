"""
pages/executive_summary.py - Executive Summary Page

High-level executive dashboard showing key metrics, financial impact,
and strategic insights for aircraft engine fleet management.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from typing import Dict, List, Any

from config.settings import (
    COLORS, STATUS_EMOJI, HEALTH_THRESHOLDS,
    KPI_DEFINITIONS
)

def render(dashboard_data: Dict[str, Any]):
    """Render the executive summary page"""
    
    st.header("📊 Executive Summary")
    
    # Key performance indicators
    render_kpi_section(dashboard_data)
    
    # Fleet health overview
    st.subheader("Fleet Health Overview")
    render_fleet_health_overview(dashboard_data)
    
    # Financial impact analysis
    st.subheader("Financial Impact & ROI")
    render_financial_analysis(dashboard_data)
    
    # Strategic insights
    st.subheader("Strategic Insights & Recommendations")
    render_strategic_insights(dashboard_data)

def render_kpi_section(dashboard_data: Dict[str, Any]):
    """Render key performance indicators"""
    
    fleet_health = dashboard_data.get('fleet_health', {})
    fleet_metrics = dashboard_data.get('fleet_metrics', {})
    
    # Calculate KPIs
    total_engines = len(fleet_health)
    critical_engines = sum(1 for engine in fleet_health.values() 
                          if engine.get('health_status') == 'CRITICAL')
    
    # Get or simulate metrics
    availability = fleet_metrics.get('fleet_availability', 0.95)
    cost_savings = fleet_metrics.get('cost_savings_mtd', 0.12)
    prediction_accuracy = fleet_metrics.get('prediction_accuracy', 0.88)
    maintenance_efficiency = fleet_metrics.get('maintenance_efficiency', 0.85)
    
    # Calculate additional metrics
    fleet_health_score = (1 - critical_engines / max(total_engines, 1)) * 100
    mttr = 4.2  # Mean Time To Repair (hours) - simulated
    mtbf = 720  # Mean Time Between Failures (hours) - simulated
    
    # Display KPIs in columns
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Fleet Health Score",
            value=f"{fleet_health_score:.1f}%",
            delta=f"↑2.3% vs last month"
        )
    
    with col2:
        st.metric(
            label="Fleet Availability",
            value=f"{availability*100:.1f}%",
            delta=f"↑{(availability-0.93)*100:.1f}% vs target"
        )
    
    with col3:
        st.metric(
            label="Cost Savings MTD",
            value=f"${cost_savings*1000000:.1f}M",
            delta=f"↑{cost_savings*100:.1f}% improvement"
        )
    
    with col4:
        st.metric(
            label="Prediction Accuracy",
            value=f"{prediction_accuracy*100:.1f}%",
            delta=f"↑{(prediction_accuracy-0.85)*100:.1f}% vs baseline"
        )
    
    # Additional operational metrics
    st.markdown("---")
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Engines", total_engines)
    
    with col2:
        st.metric("Critical Engines", critical_engines, 
                 delta=f"{critical_engines/max(total_engines,1)*100:.1f}%")
    
    with col3:
        st.metric("MTTR", f"{mttr:.1f}h", delta="↓0.5h")
    
    with col4:
        st.metric("MTBF", f"{mtbf:.0f}h", delta="↑48h")
    
    with col5:
        maintenance_cost_avoidance = cost_savings * 1.5
        st.metric("Maintenance Cost Avoidance", 
                 f"${maintenance_cost_avoidance:.1f}M")

def render_fleet_health_overview(dashboard_data: Dict[str, Any]):
    """Render fleet health overview charts"""
    
    fleet_health = dashboard_data.get('fleet_health', {})
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Health status distribution
        status_counts = {}
        for engine in fleet_health.values():
            status = engine.get('health_status', 'UNKNOWN')
            status_counts[status] = status_counts.get(status, 0) + 1
        
        # Add sample data if empty
        if not status_counts:
            status_counts = {'HEALTHY': 45, 'WARNING': 12, 'CRITICAL': 3, 'CAUTION': 8}
        
        # Create pie chart
        fig = go.Figure(data=[go.Pie(
            labels=list(status_counts.keys()),
            values=list(status_counts.values()),
            hole=0.4,
            marker_colors=['#4CAF50', '#FFB300', '#FF4444', '#FFA726'],
            textinfo='label+percent'
        )])
        
        fig.update_layout(
            title="Fleet Health Distribution",
            showlegend=True,
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # RUL distribution histogram
        rul_values = []
        for engine in fleet_health.values():
            rul_pred = engine.get('rul_prediction', {})
            if isinstance(rul_pred, dict):
                rul = rul_pred.get('predicted_rul', 0)
            else:
                rul = rul_pred if rul_pred else 0
            rul_values.append(rul)
        
        # Generate sample data if empty
        if not rul_values or all(v == 0 for v in rul_values):
            rul_values = np.random.exponential(60, 68).tolist()  # Sample RUL distribution
        
        fig = go.Figure(data=[go.Histogram(
            x=rul_values,
            nbinsx=20,
            marker_color='#2196F3',
            opacity=0.7
        )])
        
        fig.update_layout(
            title="RUL Distribution (Cycles)",
            xaxis_title="Remaining Useful Life",
            yaxis_title="Number of Engines",
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)

def render_financial_analysis(dashboard_data: Dict[str, Any]):
    """Render financial impact analysis"""
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Cost savings breakdown
        st.subheader("Cost Impact Analysis")
        
        # Simulate financial metrics
        baseline_maintenance_cost = 2.4  # Million USD per month
        current_maintenance_cost = 2.1   # Million USD per month
        avoided_unscheduled_maintenance = 0.8  # Million USD
        fuel_savings = 0.3  # Million USD
        
        savings_data = {
            'Category': [
                'Scheduled Maintenance Optimization',
                'Avoided Unscheduled Maintenance', 
                'Fuel Efficiency Improvements',
                'Extended Component Life',
                'Reduced AOG Events'
            ],
            'Savings (M USD)': [0.3, 0.8, 0.3, 0.4, 0.6]
        }
        
        df = pd.DataFrame(savings_data)
        
        fig = go.Figure(data=[go.Bar(
            y=df['Category'],
            x=df['Savings (M USD)'],
            orientation='h',
            marker_color='#4CAF50'
        )])
        
        fig.update_layout(
            title="Monthly Cost Savings Breakdown",
            xaxis_title="Savings (Million USD)",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # ROI analysis over time
        st.subheader("ROI Trend Analysis")
        
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
        roi_cumulative = [8, 15, 23, 32, 41, 48]  # Cumulative ROI percentage
        monthly_savings = [0.5, 1.2, 1.8, 2.1, 2.4, 2.4]  # Monthly savings
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        # Add ROI line
        fig.add_trace(
            go.Scatter(x=months, y=roi_cumulative, name="Cumulative ROI (%)", 
                      line=dict(color="#FF6B6B", width=3)),
            secondary_y=False,
        )
        
        # Add savings bars
        fig.add_trace(
            go.Bar(x=months, y=monthly_savings, name="Monthly Savings (M USD)",
                   marker_color="#4ECDC4", opacity=0.7),
            secondary_y=True,
        )
        
        fig.update_xaxes(title_text="Month")
        fig.update_yaxes(title_text="ROI (%)", secondary_y=False)
        fig.update_yaxes(title_text="Savings (M USD)", secondary_y=True)
        
        fig.update_layout(title="ROI & Savings Trend", height=400)
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Financial summary table
    st.subheader("Financial Summary")
    
    financial_summary = pd.DataFrame({
        'Metric': [
            'Total System Investment',
            'Monthly Operational Savings', 
            'Annual Projected Savings',
            'Payback Period',
            'Current ROI',
            'Projected 3-Year ROI'
        ],
        'Value': [
            '$1.2M',
            '$2.4M', 
            '$28.8M',
            '6 months',
            '48%',
            '180%'
        ],
        'Status': [
            'Completed',
            'On Track',
            'Projected',
            'Achieved',
            'Current',
            'Forecast'
        ]
    })
    
    st.dataframe(financial_summary, use_container_width=True, hide_index=True)

def render_strategic_insights(dashboard_data: Dict[str, Any]):
    """Render strategic insights and recommendations"""
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Key Insights")
        
        insights = [
            {
                'title': 'Predictive Accuracy Improvement',
                'description': 'ML models show 88% accuracy, 15% improvement over baseline',
                'impact': 'High',
                'trend': 'up'
            },
            {
                'title': 'Maintenance Cost Reduction',
                'description': '12% reduction in unscheduled maintenance events',
                'impact': 'High', 
                'trend': 'up'
            },
            {
                'title': 'Fleet Availability Increase',
                'description': 'Overall fleet availability improved to 95.2%',
                'impact': 'Medium',
                'trend': 'up'
            },
            {
                'title': 'Component Life Extension',
                'description': 'Average component life extended by 8%',
                'impact': 'Medium',
                'trend': 'up'
            }
        ]
        
        for insight in insights:
            trend_icon = "📈" if insight['trend'] == 'up' else "📉"
            impact_color = "#4CAF50" if insight['impact'] == 'High' else "#FFB300"
            
            st.markdown(f"""
            <div style="border-left: 4px solid {impact_color}; padding: 1rem; margin: 0.5rem 0; background-color:#000201;">
                <h5>{trend_icon} {insight['title']}</h5>
                <p>{insight['description']}</p>
                <small><strong>Impact:</strong> {insight['impact']}</small>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        st.subheader("Strategic Recommendations")
        
        recommendations = [
            {
                'priority': 'High',
                'title': 'Expand to Additional Aircraft Types',
                'description': 'Scale predictive maintenance to narrow-body fleet',
                'timeline': 'Q3 2024',
                'investment': '$500K'
            },
            {
                'priority': 'High', 
                'title': 'Integrate Weather Data',
                'description': 'Incorporate weather patterns into prediction models',
                'timeline': 'Q4 2024',
                'investment': '$200K'
            },
            {
                'priority': 'Medium',
                'title': 'Supplier Integration',
                'description': 'Connect with OEM data streams for enhanced accuracy',
                'timeline': 'Q1 2025',
                'investment': '$150K'
            },
            {
                'priority': 'Medium',
                'title': 'Mobile Operations App',
                'description': 'Develop mobile app for maintenance technicians',
                'timeline': 'Q2 2025', 
                'investment': '$300K'
            }
        ]
        
        for rec in recommendations:
            priority_color = "#FF4444" if rec['priority'] == 'High' else "#FFB300"
            
            st.markdown(f"""
            <div style="border: 1px solid {priority_color}; padding: 1rem; margin: 0.5rem 0; border-radius: 8px;">
                <h6 style="color: {priority_color};">{rec['priority']} Priority: {rec['title']}</h6>
                <p>{rec['description']}</p>
                <small><strong>Timeline:</strong> {rec['timeline']} | <strong>Investment:</strong> {rec['investment']}</small>
            </div>
            """, unsafe_allow_html=True)
    
    # Executive action items
    st.subheader("Executive Action Items")
    
    action_items = pd.DataFrame({
        'Action Item': [
            'Approve Q4 budget for weather data integration',
            'Review supplier partnership proposals',
            'Schedule board presentation on ROI achievements', 
            'Initiate narrow-body fleet expansion planning'
        ],
        'Owner': [
            'CFO',
            'Chief Procurement Officer',
            'CTO',
            'VP Operations'
        ],
        'Due Date': [
            '2024-09-15',
            '2024-09-30',
            '2024-10-15',
            '2024-11-01'
        ],
        'Status': [
            'Pending',
            'In Progress',
            'Pending',
            'Not Started'
        ]
    })
    
    # Color code status
    def style_status(status):
        if status == 'Completed':
            return 'background-color: #4CAF50; color: white'
        elif status == 'In Progress':
            return 'background-color: #FFB300; color: white'
        elif status == 'Pending':
            return 'background-color: #FF9800; color: white'
        else:
            return 'background-color: #f5f5f5'
    
    st.dataframe(
        action_items.style.applymap(style_status, subset=['Status']),
        use_container_width=True,
        hide_index=True
    )

if __name__ == "main":
    st.set_page_config(page_title="Executive Summary",page_icon="📊",layout='wide')
    render({"fleet_health":{},"fleet_metrics":{}})
else:
    # When loaded by multipage system
    render({"fleet_health": {}, "fleet_metrics": {}})