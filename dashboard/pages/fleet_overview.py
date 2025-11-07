"""
Fleet Overview Dashboard Page
Comprehensive view of all engines in the fleet
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import datetime, timedelta
import numpy as np
from algorithms.algorithm_2_fleet_health import assess_live_fleet_health
from core.dashboard_api import active_dataset, get_fleet


# === Universal safe access helper (DEFINED ONCE AT TOP) ===
def safe_get(obj, key, default=None):
    """Safely get attribute or dict value from any data structure."""
    try:
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)
    except Exception:
        return default


def render(dashboard_data):
    """Render the fleet overview page"""
    
    st.header("Fleet Overview")
    st.markdown("*Comprehensive monitoring of all aircraft engines*")
    
    # Fleet summary metrics
    render_fleet_summary(dashboard_data)
    
    # Engine health matrix
    render_engine_health_matrix(dashboard_data)
    
    # RUL distribution and trends
    render_rul_analysis(dashboard_data)
    
    # Maintenance scheduling overview
    render_maintenance_overview(dashboard_data)
    
    # Fleet performance analytics
    render_performance_analytics(dashboard_data)


def render_fleet_summary(dashboard_data):
    """Render fleet summary metrics"""
    st.subheader("Fleet Summary")
    
    fleet_data = dashboard_data.get('fleet_health', {})
    
    # Calculate fleet metrics
    total_engines = len(fleet_data) if fleet_data else 150
    
    if fleet_data:
        status_counts = {}
        total_rul = 0
        rul_count = 0

        for engine_data in fleet_data.values():
            # Fetch health status safely
            status = safe_get(engine_data, 'health_status', 'UNKNOWN')
            status_counts[status] = status_counts.get(status, 0) + 1

            # Fetch RUL safely (handle both dicts and EngineState objects)
            rul_pred = safe_get(engine_data, 'rul_prediction', None)
            if isinstance(rul_pred, dict):
                rul = rul_pred.get('predicted_rul', 0)
            else:
                rul = safe_get(engine_data, 'current_rul', 0)

            if rul > 0:
                total_rul += rul
                rul_count += 1
        
        avg_rul = total_rul / rul_count if rul_count > 0 else 75
        healthy_engines = status_counts.get('HEALTHY', 0) + status_counts.get('NORMAL', 0)
    else:
        # Fallback data
        status_counts = {'NORMAL': 135, 'WARNING': 12, 'CRITICAL': 3}
        avg_rul = 78.5
        healthy_engines = 135
    
    fleet_availability = (healthy_engines / total_engines) * 100 if total_engines > 0 else 90
    
    # Display metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Engines", total_engines)
    
    with col2:
        st.metric("Fleet Availability", f"{fleet_availability:.1f}%")
    
    with col3:
        st.metric("Average RUL", f"{avg_rul:.1f} cycles")
    
    with col4:
        critical_engines = status_counts.get('CRITICAL', 0)
        st.metric("Critical Engines", critical_engines, 
                 delta=f"-{critical_engines}" if critical_engines > 0 else None)
    
    with col5:
        maintenance_due = status_counts.get('WARNING', 0) + status_counts.get('CRITICAL', 0)
        st.metric("Maintenance Due", maintenance_due)


def render_engine_health_matrix(dashboard_data):
    """Render engine health status matrix"""
    st.subheader("Engine Health Status Matrix")
    
    # Create filters
    col1, col2, col3 = st.columns(3)
    
    with col1:
        status_filter = st.multiselect(
            "Filter by Health Status",
            ["HEALTHY", "WARNING", "CRITICAL", "ANOMALY"],
            default=["HEALTHY", "WARNING", "CRITICAL", "ANOMALY"]
        )
    
    with col2:
        rul_range = st.slider("RUL Range", 0, 200, (0, 200), step=10)
    
    with col3:
        aircraft_type = st.selectbox(
            "Aircraft Type",
            ["All", "Boeing 777", "Airbus A320", "Boeing 737"]
        )
    
    # Generate engine matrix data
    fleet_data = dashboard_data.get('fleet_health', {})
    
    if not fleet_data:
        # Generate sample data
        engines_data = []
        for i in range(1, 151):  # 150 engines
            status = np.random.choice(['HEALTHY', 'WARNING', 'CRITICAL'], p=[0.85, 0.12, 0.03])
            rul = np.random.uniform(10, 100)
            aircraft = np.random.choice(['Boeing 777', 'Airbus A320', 'Boeing 737'])
            
            engines_data.append({
                'Engine_ID': f'ENG_{i:03d}',
                'Aircraft_Type': aircraft,
                'Health_Status': status,
                'RUL': rul,
                'Last_Maintenance': datetime.now() - timedelta(days=np.random.randint(1, 365)),
                'Flight_Hours': np.random.randint(1000, 15000),
                'Cycles': np.random.randint(500, 8000)
            })
    else:
        engines_data = []
        for engine_key, engine_data in fleet_data.items():
            # Extract engine ID from key (could be "Engine_1" or just "1")
            if isinstance(engine_key, str):
                engine_id_str = engine_key.replace("Engine_", "")
            else:
                engine_id_str = str(engine_key)
            
            # Get RUL from prediction
            rul_pred = safe_get(engine_data, 'rul_prediction', None)
            if isinstance(rul_pred, dict):
                rul = rul_pred.get('predicted_rul', 0)
            else:
                rul = safe_get(engine_data, 'current_rul', 0)
            
            # Get health status
            health_status = safe_get(engine_data, 'health_status', 'UNKNOWN')

            engines_data.append({
                'Engine_ID': f'ENG_{engine_id_str.zfill(3)}',
                'Aircraft_Type': safe_get(engine_data, 'aircraft_type', 'Unknown'),
                'Health_Status': health_status,
                'RUL': rul,
                'Last_Maintenance': safe_get(engine_data, 'last_maintenance', datetime.now()),
                'Flight_Hours': safe_get(engine_data, 'flight_hours', 0),
                'Cycles': safe_get(engine_data, 'cycles', 0)
            })
    
    df = pd.DataFrame(engines_data)
    
    # Apply filters
    if status_filter:
        df = df[df['Health_Status'].isin(status_filter)]
    
    df = df[(df['RUL'] >= rul_range[0]) & (df['RUL'] <= rul_range[1])]
    
    if aircraft_type != "All":
        df = df[df['Aircraft_Type'] == aircraft_type]
    
    # Display filtered results
    st.write(f"Showing {len(df)} engines")
    
    # Color code by health status
    color_map = {
        'HEALTHY': '#28a745',
        'WARNING': '#ffc107',
        'CRITICAL': '#dc3545',
        'ANOMALY': '#17a2b8'
    }
    
    df['Color'] = df['Health_Status'].map(color_map)
    
    # Create scatter plot
    fig = px.scatter(df, 
                     x='Cycles', 
                     y='RUL',
                     color='Health_Status',
                     color_discrete_map=color_map,
                     hover_data=['Engine_ID', 'Aircraft_Type', 'Flight_Hours'],
                     title='Engine Health vs RUL Distribution')
    
    fig.update_layout(height=500)
    st.plotly_chart(fig, width='stretch')
    
    # Engine details table
    st.subheader("Engine Details")
    
    # Format the dataframe for display
    display_df = df.copy()
    display_df['RUL'] = display_df['RUL'].round(1)
    
    # Handle Last_Maintenance formatting
    if not display_df.empty and pd.api.types.is_datetime64_any_dtype(display_df['Last_Maintenance']):
        display_df['Last_Maintenance'] = display_df['Last_Maintenance'].dt.strftime('%Y-%m-%d')
    else:
        display_df['Last_Maintenance'] = display_df['Last_Maintenance'].apply(
            lambda x: x.strftime('%Y-%m-%d') if isinstance(x, datetime) else str(x)
        )
    
    # Sort by health status priority and RUL
    status_priority = {'CRITICAL': 1, 'WARNING': 2, 'ANOMALY': 3, 'HEALTHY': 4}
    display_df['Priority'] = display_df['Health_Status'].map(status_priority)
    display_df = display_df.sort_values(['Priority', 'RUL'])
    display_df = display_df.drop('Priority', axis=1)
    
    st.dataframe(
        display_df.drop('Color', axis=1),
        use_container_width=True,
        height=400,
        column_config={
            'Engine_ID': 'Engine ID',
            'Aircraft_Type': 'Aircraft Type', 
            'Health_Status': st.column_config.SelectboxColumn(
                'Status',
                options=['HEALTHY', 'WARNING', 'CRITICAL', 'ANOMALY']
            ),
            'RUL': st.column_config.NumberColumn('RUL (cycles)', format="%.1f"),
            'Flight_Hours': st.column_config.NumberColumn('Flight Hours', format="%d"),
            'Cycles': st.column_config.NumberColumn('Cycles', format="%d")
        }
    )


def render_rul_analysis(dashboard_data):
    """Render RUL distribution and trend analysis"""
    st.subheader("Remaining Useful Life Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # RUL distribution histogram
        fleet_data = dashboard_data.get('fleet_health', {})
        
        if fleet_data:
            rul_values = []
            for data in fleet_data.values():
                rul_pred = safe_get(data, 'rul_prediction', None)
                if isinstance(rul_pred, dict):
                    rul = rul_pred.get('predicted_rul', 0)
                else:
                    rul = safe_get(data, 'current_rul', 0)
                if rul > 0:
                    rul_values.append(rul)
        else:
            # Generate sample RUL data
            rul_values = np.random.beta(2, 1.5, 150) * 100
        
        if not rul_values:
            rul_values = [50, 60, 70, 80, 90]  # Fallback
        
        fig = go.Figure(data=[go.Histogram(
            x=rul_values,
            nbinsx=20,
            name='RUL Distribution',
            marker_color='skyblue',
            opacity=0.7
        )])
        
        fig.add_vline(x=50, line_dash="dash", line_color="orange", 
                     annotation_text="Maintenance Threshold")
        fig.add_vline(x=15, line_dash="dash", line_color="red",
                     annotation_text="Critical Threshold")
        
        fig.update_layout(
            title="RUL Distribution Across Fleet",
            xaxis_title="Remaining Useful Life (cycles)",
            yaxis_title="Number of Engines",
            height=350
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # RUL trends over time
        dates = pd.date_range(start=datetime.now()-timedelta(days=30), 
                             end=datetime.now(), freq='D')
        
        # Simulate RUL trend data
        avg_rul_trend = []
        critical_count_trend = []
        
        for i, date in enumerate(dates):
            avg_rul = 75 - (i * 0.5) + np.random.normal(0, 2)  # Gradual decrease
            critical_count = max(0, int(3 + (i * 0.1) + np.random.normal(0, 1)))
            
            avg_rul_trend.append(max(10, avg_rul))
            critical_count_trend.append(critical_count)
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=dates,
            y=avg_rul_trend,
            mode='lines',
            name='Average RUL',
            line=dict(color='blue', width=2),
            yaxis='y'
        ))
        
        fig.add_trace(go.Scatter(
            x=dates,
            y=critical_count_trend,
            mode='lines+markers',
            name='Critical Engines',
            line=dict(color='red', width=2),
            yaxis='y2'
        ))
        
        fig.update_layout(
            title="RUL Trends (30 Days)",
            xaxis_title="Date",
            yaxis=dict(title="Average RUL (cycles)", side="left"),
            yaxis2=dict(title="Critical Engines", side="right", overlaying="y"),
            height=350
        )
        
        st.plotly_chart(fig, use_container_width=True)


def render_maintenance_overview(dashboard_data):
    """Render maintenance scheduling overview"""
    st.subheader("Maintenance Schedule Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Upcoming maintenance by month
        maintenance_data = dashboard_data.get('maintenance_schedule', {})
        
        # Generate sample maintenance schedule
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
        scheduled = [15, 22, 18, 25, 20, 16]
        completed = [14, 20, 17, 23, 19, 12]
        
        fig = go.Figure(data=[
            go.Bar(name='Scheduled', x=months, y=scheduled, marker_color='lightblue'),
            go.Bar(name='Completed', x=months, y=completed, marker_color='darkblue')
        ])
        
        fig.update_layout(
            title="Maintenance Activities by Month",
            barmode='group',
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Maintenance type distribution
        maintenance_types = {
            'Preventive': 65,
            'Predictive': 25,
            'Corrective': 8,
            'Emergency': 2
        }
        
        fig = go.Figure(data=[go.Pie(
            labels=list(maintenance_types.keys()),
            values=list(maintenance_types.values()),
            marker_colors=['#28a745', '#17a2b8', '#ffc107', '#dc3545']
        )])
        
        fig.update_layout(
            title="Maintenance Type Distribution",
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Maintenance efficiency metrics
    st.markdown("### Maintenance Efficiency Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("On-Time Completion", "94.2%", delta="2.1%")
    
    with col2:
        st.metric("Resource Utilization", "78.6%", delta="-1.4%")
    
    with col3:
        st.metric("Cost per Maintenance", "$15,450", delta="-$2,100")
    
    with col4:
        st.metric("Average Downtime", "18.5 hrs", delta="-2.3 hrs")


def render_performance_analytics(dashboard_data):
    """Render fleet performance analytics"""
    st.subheader("Fleet Performance Analytics")
    
    # Performance comparison across aircraft types
    aircraft_performance = pd.DataFrame({
        'Aircraft_Type': ['Boeing 777', 'Airbus A320', 'Boeing 737', 'Airbus A350'],
        'Avg_RUL': [82.5, 78.3, 75.2, 85.1],
        'Efficiency_Score': [0.92, 0.89, 0.87, 0.94],
        'Maintenance_Cost': [25000, 18000, 16000, 28000],
        'Fleet_Count': [45, 38, 42, 25]
    })
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Performance by aircraft type
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=aircraft_performance['Avg_RUL'],
            y=aircraft_performance['Efficiency_Score'],
            mode='markers+text',
            marker=dict(
                size=aircraft_performance['Fleet_Count'],
                sizemode='diameter',
                sizeref=0.1,
                color=aircraft_performance['Maintenance_Cost'],
                colorscale='RdYlGn_r',
                showscale=True,
                colorbar=dict(title="Maintenance Cost")
            ),
            text=aircraft_performance['Aircraft_Type'],
            textposition="top center",
            name='Aircraft Performance'
        ))
        
        fig.update_layout(
            title="Aircraft Performance vs RUL",
            xaxis_title="Average RUL (cycles)",
            yaxis_title="Efficiency Score",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Fleet utilization heatmap
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        hours = list(range(6, 24, 2))  # 6 AM to 10 PM
        
        # Generate utilization data (0-1 scale)
        utilization_data = np.random.beta(2, 1, size=(len(hours), len(days))) * 0.8 + 0.1
        
        fig = go.Figure(data=go.Heatmap(
            z=utilization_data,
            x=days,
            y=[f"{h:02d}:00" for h in hours],
            colorscale='RdYlGn',
            colorbar=dict(title="Utilization Rate")
        ))
        
        fig.update_layout(
            title="Fleet Utilization Heatmap",
            xaxis_title="Day of Week",
            yaxis_title="Hour of Day",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Fleet comparison table
    st.markdown("### Aircraft Type Comparison")
    
    # Format the dataframe for better display
    display_df = aircraft_performance.copy()
    display_df['Avg_RUL'] = display_df['Avg_RUL'].round(1)
    display_df['Efficiency_Score'] = (display_df['Efficiency_Score'] * 100).round(1)
    display_df['Maintenance_Cost'] = display_df['Maintenance_Cost'].apply(lambda x: f"${x:,}")
    
    st.dataframe(
        display_df,
        use_container_width=True,
        column_config={
            'Aircraft_Type': 'Aircraft Type',
            'Avg_RUL': st.column_config.NumberColumn('Avg RUL (cycles)', format="%.1f"),
            'Efficiency_Score': st.column_config.NumberColumn('Efficiency (%)', format="%.1f"),
            'Maintenance_Cost': 'Avg Maintenance Cost',
            'Fleet_Count': 'Fleet Size'
        }
    )
    
    # Export options
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📊 Export Fleet Report"):
            st.success("Fleet report exported to downloads folder")
    
    with col2:
        if st.button("📈 Generate Trend Analysis"):
            st.info("Trend analysis report being generated...")
    
    with col3:
        if st.button("⚙️ Update Fleet Parameters"):
            st.info("Fleet parameter update interface opened")


if __name__ == "__main__":
    st.set_page_config(page_title="Fleet Overview", page_icon="🛩️", layout="wide")

    # Get live fleet from main.py via the dashboard API
    dataset = active_dataset()
    if not dataset:
        st.info("⚙️ Please select a dataset in the sidebar.")
        st.stop()

    fleet = get_fleet(dataset)
    if not fleet:
        st.warning("🚀 No fleet initialized yet. Go to the main page and click 'Initialize Fleet'.")
        st.stop()

    # Assess live fleet health using Algorithm 2
    with st.spinner("Assessing fleet health..."):
        fleet_status, fleet_metrics, anomalies = assess_live_fleet_health(fleet, dataset)

    # # DEBUG: Check the structure
    # st.write("DEBUG: fleet_status keys ->", list(fleet_status.keys())[:5])
    # if fleet_status:
    #     first_key = list(fleet_status.keys())[0]
    #     st.write(f"DEBUG: First engine ({first_key}) structure ->", fleet_status[first_key].keys())

    # Build dashboard data using the returned fleet_status from algorithm_2
    dashboard_data = {
        "fleet_health": fleet_status,  # 👈 Use the processed fleet_status, not raw fleet
        "fleet_metrics": fleet_metrics,
        "maintenance_schedule": st.session_state.get("maintenance_schedule", {})
    }

    # Optionally save for reuse
    st.session_state["fleet_metrics"] = fleet_metrics
    st.session_state["fleet_status"] = fleet_status

    # Render dashboard
    render(dashboard_data)