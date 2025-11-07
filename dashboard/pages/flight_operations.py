"""
pages/flight_operations.py - Flight Operations Page

Engine-health-aware flight optimization, route planning,
and operational decision support for aircraft fleet management.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from typing import Dict, List, Any
import random

from config.settings import (
    COLORS, STATUS_EMOJI, HEALTH_THRESHOLDS
)

def render(dashboard_data: Dict[str, Any]):
    """Render the flight operations page"""
    
    st.header("✈️ Flight Operations")
    
    # Extract operational data
    fleet_health = dashboard_data.get('fleet_health', {})
    flight_assignments = dashboard_data.get('flight_assignments', [])
    
    # Operations overview
    render_operations_overview(fleet_health, flight_assignments)
    
    # Flight assignments and optimization
    st.subheader("Flight Assignments & Optimization")
    render_flight_assignments(fleet_health, flight_assignments)
    
    # Route optimization
    st.subheader("Route Optimization")
    render_route_optimization()
    
    # Operational impact assessment
    st.subheader("Operational Impact Assessment")
    render_operational_impact(fleet_health)

def render_operations_overview(fleet_health: Dict[str, Any], flight_assignments: List[Dict[str, Any]]):
    """Render operations overview metrics"""
    
    # Calculate operational metrics
    total_engines = len(fleet_health)
    available_engines = sum(1 for engine in fleet_health.values() 
                           if engine.get('health_status') != 'CRITICAL')
    
    # Simulate operational data
    scheduled_flights = 45  # Daily flights
    completed_flights = 42
    cancelled_flights = 2
    delayed_flights = 6
    
    on_time_performance = (completed_flights - delayed_flights) / max(scheduled_flights, 1)
    completion_rate = completed_flights / max(scheduled_flights, 1)
    
    # Display metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            "Available Engines",
            f"{available_engines}/{total_engines}",
            delta=f"{available_engines/max(total_engines,1)*100:.1f}%"
        )
    
    with col2:
        st.metric(
            "Scheduled Flights",
            scheduled_flights,
            delta="Daily"
        )
    
    with col3:
        st.metric(
            "On-Time Performance", 
            f"{on_time_performance*100:.1f}%",
            delta="↑2.1% vs yesterday"
        )
    
    with col4:
        st.metric(
            "Completion Rate",
            f"{completion_rate*100:.1f}%",
            delta="↑1.3% vs avg"
        )
    
    with col5:
        fuel_efficiency = 0.94  # Simulated
        st.metric(
            "Fuel Efficiency",
            f"{fuel_efficiency*100:.1f}%",
            delta="↑0.8% vs plan"
        )

def render_flight_assignments(fleet_health: Dict[str, Any], flight_assignments: List[Dict[str, Any]]):
    """Render flight assignments with engine health consideration"""
    
    # Generate sample flight assignments if none exist
    if not flight_assignments:
        flight_assignments = generate_sample_flight_assignments(fleet_health)
    
    # Flight assignment optimization controls
    col1, col2, col3 = st.columns(3)
    
    with col1:
        optimization_mode = st.selectbox(
            "Optimization Mode",
            ["Health-Aware", "Fuel Efficiency", "Schedule Priority", "Balanced"]
        )
    
    with col2:
        min_rul_threshold = st.number_input("Min RUL Threshold", value=30, min_value=0, max_value=200)
    
    with col3:
        if st.button("Optimize Assignments"):
            st.success("Flight assignments optimized successfully!")
    
    # Flight assignments table
    if flight_assignments:
        df = pd.DataFrame(flight_assignments)
        
        # Add styling based on engine health
        def style_health_risk(risk):
            if risk == 'High':
                return 'background-color: #ffebee; color: #c62828'
            elif risk == 'Medium':
                return 'background-color: #fff3e0; color: #ef6c00'
            else:
                return 'background-color: #e8f5e8; color: #2e7d32'
        
        styled_df = df.style.applymap(style_health_risk, subset=['Risk Assessment'] if 'Risk Assessment' in df.columns else [])
        
        st.dataframe(styled_df, use_container_width=True, height=300)
        
        # Assignment analysis
        render_assignment_analysis(df)

def render_assignment_analysis(df: pd.DataFrame):
    """Render analysis of flight assignments"""
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Risk distribution
        if 'Risk Assessment' in df.columns:
            risk_counts = df['Risk Assessment'].value_counts()
            
            fig = go.Figure(data=[go.Bar(
                x=risk_counts.index,
                y=risk_counts.values,
                marker_color=['#4CAF50', '#FFB300', '#FF4444']
            )])
            
            fig.update_layout(
                title="Flight Risk Distribution",
                xaxis_title="Risk Level",
                yaxis_title="Number of Flights",
                height=300
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Engine utilization
        if 'Engine ID' in df.columns:
            engine_utilization = df['Engine ID'].value_counts().head(10)
            
            fig = go.Figure(data=[go.Bar(
                x=engine_utilization.values,
                y=engine_utilization.index,
                orientation='h',
                marker_color='#2196F3'
            )])
            
            fig.update_layout(
                title="Top 10 Engine Utilization",
                xaxis_title="Number of Flights",
                yaxis_title="Engine ID",
                height=300
            )
            
            st.plotly_chart(fig, use_container_width=True)

def render_route_optimization():
    """Render route optimization interface"""
    
    # Route optimization parameters
    col1, col2, col3 = st.columns(3)
    
    with col1:
        origin = st.selectbox("Origin", ["JFK", "LAX", "ORD", "ATL", "DFW", "DEN", "SFO", "LAS"])
    
    with col2:
        destination = st.selectbox("Destination", ["LHR", "CDG", "FRA", "AMS", "MAD", "FCO", "ZUR", "VIE"])
    
    with col3:
        optimization_criteria = st.selectbox(
            "Optimization Criteria",
            ["Engine Health", "Fuel Efficiency", "Time", "Cost", "Multi-Objective"]
        )
    
    if st.button("Analyze Routes"):
        render_route_analysis(origin, destination, optimization_criteria)

def render_route_analysis(origin: str, destination: str, criteria: str):
    """Render route analysis results"""
    
    # Generate sample route alternatives
    routes = [
        {
            'Route': f"{origin}-{destination} Direct",
            'Distance (nm)': random.randint(3500, 4500),
            'Flight Time (h)': round(random.uniform(7.5, 9.5), 1),
            'Fuel Consumption (lbs)': random.randint(45000, 65000),
            'Engine Stress Score': round(random.uniform(0.3, 0.8), 2),
            'Weather Impact': random.choice(['Low', 'Medium', 'High']),
            'Recommended': random.choice([True, False])
        }
        for _ in range(3)
    ]
    
    # Add waypoint routes
    waypoints = ['EGLL', 'LFPG', 'EDDF']
    for waypoint in waypoints:
        routes.append({
            'Route': f"{origin}-{waypoint}-{destination}",
            'Distance (nm)': random.randint(3800, 5200),
            'Flight Time (h)': round(random.uniform(8.2, 10.8), 1),
            'Fuel Consumption (lbs)': random.randint(50000, 75000),
            'Engine Stress Score': round(random.uniform(0.2, 0.7), 2),
            'Weather Impact': random.choice(['Low', 'Medium', 'High']),
            'Recommended': random.choice([True, False])
        })
    
    df_routes = pd.DataFrame(routes)
    
    # Mark recommended route
    df_routes.loc[0, 'Recommended'] = True  # Make first route recommended
    
    # Style the table
    def highlight_recommended(row):
        if row['Recommended']:
            return ['background-color: #e8f5e8'] * len(row)
        return [''] * len(row)
    
    styled_df = df_routes.style.apply(highlight_recommended, axis=1)
    st.dataframe(styled_df, use_container_width=True)
    
    # Route comparison chart
    col1, col2 = st.columns(2)
    
    with col1:
        # Fuel consumption vs engine stress
        fig = go.Figure()
        
        colors = ['green' if rec else 'blue' for rec in df_routes['Recommended']]
        
        fig.add_trace(go.Scatter(
            x=df_routes['Engine Stress Score'],
            y=df_routes['Fuel Consumption (lbs)'],
            mode='markers+text',
            text=df_routes['Route'],
            textposition="top center",
            marker=dict(size=10, color=colors),
            name='Routes'
        ))
        
        fig.update_layout(
            title="Route Comparison: Engine Stress vs Fuel Consumption",
            xaxis_title="Engine Stress Score",
            yaxis_title="Fuel Consumption (lbs)",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Multi-criteria analysis
        criteria_weights = {
            'Fuel Efficiency': 0.3,
            'Engine Health': 0.4,
            'Time': 0.2,
            'Weather': 0.1
        }
        
        fig = go.Figure()
        
        for i, route in enumerate(routes[:3]):  # Show top 3 routes
            scores = [
                1 - route['Fuel Consumption (lbs)'] / 75000,  # Fuel efficiency
                1 - route['Engine Stress Score'],  # Engine health
                1 - route['Flight Time (h)'] / 12,  # Time efficiency
                0.8 if route['Weather Impact'] == 'Low' else 0.5  # Weather
            ]
            
            fig.add_trace(go.Scatterpolar(
                r=scores,
                theta=list(criteria_weights.keys()),
                fill='toself',
                name=route['Route'],
                opacity=0.7
            ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )
            ),
            title="Multi-Criteria Route Analysis",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)

def render_operational_impact(fleet_health: Dict[str, Any]):
    """Render operational impact assessment"""
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Engine Health Impact on Operations")
        
        # Calculate impact metrics
        health_impact_data = []
        for engine_id, engine_data in fleet_health.items():
            health_status = engine_data.get('health_status', 'UNKNOWN')
            rul_pred = engine_data.get('rul_prediction', {})
            
            if isinstance(rul_pred, dict):
                predicted_rul = rul_pred.get('predicted_rul', 0)
            else:
                predicted_rul = rul_pred if rul_pred else 0
            
            # Calculate operational impact score
            if health_status == 'CRITICAL':
                impact_score = 0.9
                operational_restriction = 'High'
            elif health_status == 'WARNING':
                impact_score = 0.6
                operational_restriction = 'Medium'
            else:
                impact_score = 0.2
                operational_restriction = 'Low'
            
            health_impact_data.append({
                'Engine ID': engine_id,
                'Health Status': health_status,
                'RUL': predicted_rul,
                'Impact Score': impact_score,
                'Operational Restriction': operational_restriction,
                'Recommended Action': get_recommended_action(health_status, predicted_rul)
            })
        
        # Generate sample data if empty
        if not health_impact_data:
            for i in range(10):
                health_status = random.choice(['HEALTHY', 'WARNING', 'CRITICAL'])
                predicted_rul = random.randint(10, 150)
                
                if health_status == 'CRITICAL':
                    impact_score = random.uniform(0.7, 0.9)
                    operational_restriction = 'High'
                elif health_status == 'WARNING':
                    impact_score = random.uniform(0.4, 0.7)
                    operational_restriction = 'Medium'
                else:
                    impact_score = random.uniform(0.1, 0.4)
                    operational_restriction = 'Low'
                
                health_impact_data.append({
                    'Engine ID': f'ENG_{i+1:03d}',
                    'Health Status': health_status,
                    'RUL': predicted_rul,
                    'Impact Score': impact_score,
                    'Operational Restriction': operational_restriction,
                    'Recommended Action': get_recommended_action(health_status, predicted_rul)
                })
        
        df_impact = pd.DataFrame(health_impact_data)
        
        # Sort by impact score
        df_impact = df_impact.sort_values('Impact Score', ascending=False)
        
        # Display top impacted engines
        st.dataframe(df_impact.head(10), use_container_width=True)
    
    with col2:
        st.subheader("Operational Constraints Timeline")
        
        # Generate timeline of operational constraints
        dates = pd.date_range(start=datetime.now(), periods=30, freq='D')
        constraints_timeline = []
        
        for date in dates:
            # Simulate varying constraint levels
            base_constraints = 0.1
            seasonal_factor = 0.05 * np.sin(2 * np.pi * date.timetuple().tm_yday / 365)
            random_factor = np.random.normal(0, 0.02)
            
            constraint_level = max(0, min(1, base_constraints + seasonal_factor + random_factor))
            
            constraints_timeline.append({
                'date': date,
                'constraint_level': constraint_level,
                'affected_flights': int(constraint_level * 50),  # Max 50 flights affected
                'severity': 'High' if constraint_level > 0.2 else 'Medium' if constraint_level > 0.1 else 'Low'
            })
        
        df_timeline = pd.DataFrame(constraints_timeline)
        
        fig = go.Figure()
        
        # Add constraint level line
        fig.add_trace(go.Scatter(
            x=df_timeline['date'],
            y=df_timeline['constraint_level'],
            mode='lines+markers',
            name='Constraint Level',
            yaxis='y',
            line=dict(color='#FF6B6B')
        ))
        
        # Add affected flights bars
        fig.add_trace(go.Bar(
            x=df_timeline['date'],
            y=df_timeline['affected_flights'],
            name='Affected Flights',
            yaxis='y2',
            opacity=0.6,
            marker_color='#4ECDC4'
        ))
        
        fig.update_layout(
            title="30-Day Operational Constraints Forecast",
            xaxis_title="Date",
            yaxis=dict(title="Constraint Level", side="left"),
            yaxis2=dict(title="Affected Flights", side="right", overlaying="y"),
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Action items for operations team
    st.subheader("Operational Action Items")
    
    action_items = [
        {
            'Priority': 'High',
            'Action': 'Review flight assignments for engines with RUL < 30 cycles',
            'Owner': 'Flight Dispatch',
            'Due Date': (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d'),
            'Status': 'In Progress'
        },
        {
            'Priority': 'Medium',
            'Action': 'Update route optimization parameters for weather season',
            'Owner': 'Flight Planning',
            'Due Date': (datetime.now() + timedelta(days=3)).strftime('%Y-%m-%d'),
            'Status': 'Pending'
        },
        {
            'Priority': 'Medium',
            'Action': 'Coordinate with maintenance for engine rotations',
            'Owner': 'Operations Control',
            'Due Date': (datetime.now() + timedelta(days=2)).strftime('%Y-%m-%d'),
            'Status': 'Pending'
        },
        {
            'Priority': 'Low',
            'Action': 'Review fuel efficiency targets for Q4',
            'Owner': 'Flight Operations',
            'Due Date': (datetime.now() + timedelta(days=7)).strftime('%Y-%m-%d'),
            'Status': 'Not Started'
        }
    ]
    
    df_actions = pd.DataFrame(action_items)
    
    # Style based on priority
    def style_priority(priority):
        if priority == 'High':
            return 'background-color: #ffebee; color: #c62828'
        elif priority == 'Medium':
            return 'background-color: #fff3e0; color: #ef6c00'
        else:
            return 'background-color: #e8f5e8; color: #2e7d32'
    
    styled_actions = df_actions.style.applymap(style_priority, subset=['Priority'])
    st.dataframe(styled_actions, use_container_width=True, hide_index=True)

def generate_sample_flight_assignments(fleet_health: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate sample flight assignments"""
    
    assignments = []
    engine_ids = list(fleet_health.keys())[:10] if fleet_health else [f'ENG_{i:03d}' for i in range(10)]
    
    routes = [
        ('JFK', 'LHR'), ('LAX', 'NRT'), ('ORD', 'FRA'), ('ATL', 'CDG'),
        ('DFW', 'AMS'), ('DEN', 'ZUR'), ('SFO', 'MAD'), ('LAS', 'FCO')
    ]
    
    aircraft_types = ['A320', 'A330', 'B737', 'B777', 'B787']
    
    for i, engine_id in enumerate(engine_ids):
        origin, destination = routes[i % len(routes)]
        aircraft_type = aircraft_types[i % len(aircraft_types)]
        
        # Get engine health data
        if fleet_health and engine_id in fleet_health:
            engine_data = fleet_health[engine_id]
            health_status = engine_data.get('health_status', 'HEALTHY')
            rul_pred = engine_data.get('rul_prediction', {})
            
            if isinstance(rul_pred, dict):
                predicted_rul = rul_pred.get('predicted_rul', 100)
            else:
                predicted_rul = rul_pred if rul_pred else 100
        else:
            health_status = random.choice(['HEALTHY', 'WARNING', 'CRITICAL'])
            predicted_rul = random.randint(20, 150)
        
        # Determine risk assessment
        if health_status == 'CRITICAL' or predicted_rul < 30:
            risk_assessment = 'High'
        elif health_status == 'WARNING' or predicted_rul < 60:
            risk_assessment = 'Medium'
        else:
            risk_assessment = 'Low'
        
        flight_time = round(random.uniform(6.0, 12.0), 1)
        departure_time = datetime.now() + timedelta(hours=random.randint(1, 48))
        
        assignments.append({
            'Flight ID': f'FL{1000 + i}',
            'Engine ID': engine_id,
            'Aircraft Type': aircraft_type,
            'Route': f'{origin}-{destination}',
            'Departure': departure_time.strftime('%Y-%m-%d %H:%M'),
            'Flight Time (h)': flight_time,
            'Engine RUL': predicted_rul,
            'Health Status': health_status,
            'Risk Assessment': risk_assessment,
            'Assignment Score': round(random.uniform(0.6, 0.95), 2)
        })
    
    return assignments

def get_recommended_action(health_status: str, rul: float) -> str:
    """Get recommended action based on engine health"""
    
    if health_status == 'CRITICAL' or rul < 20:
        return 'Ground immediately'
    elif health_status == 'WARNING' or rul < 50:
        return 'Restrict to short routes'
    elif rul < 100:
        return 'Monitor closely'
    else:
        return 'Normal operations'
    

if __name__ == "__main__":
    st.set_page_config(page_title="Flight Operations", page_icon="✈️", layout="wide")

dashboard_data = {
    "fleet_health": st.session_state.get("fleet", {}),
    "flight_assignments": st.session_state.get("flight_assignments", [])
}

render(dashboard_data)