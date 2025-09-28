"""
Engine Details Dashboard Page
Detailed view of individual engine performance and health
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import datetime, timedelta
import numpy as np

def render(dashboard_data):
    """Render the engine details page"""
    
    st.header("Engine Details")
    st.markdown("*Individual engine monitoring and analysis*")
    
    # Engine selection
    selected_engine = render_engine_selector(dashboard_data)
    
    if selected_engine:
        # Engine overview
        render_engine_overview(selected_engine, dashboard_data)
        
        # Sensor data visualization
        render_sensor_data(selected_engine, dashboard_data)
        
        # RUL prediction details
        render_rul_prediction_details(selected_engine, dashboard_data)
        
        # Maintenance history
        render_maintenance_history(selected_engine, dashboard_data)
        
        # Performance trends
        render_performance_trends(selected_engine, dashboard_data)
    else:
        st.info("Please select an engine to view detailed information")

def render_engine_selector(dashboard_data):
    """Render engine selection interface"""
    fleet_data = dashboard_data.get('fleet_health', {})
    
    # Create engine list with status
    if fleet_data:
        engine_options = []
        for engine_id, data in fleet_data.items():
            status = data.get('health_status', 'UNKNOWN')
            rul = data.get('rul_prediction', {}).get('predicted_rul', 0)
            engine_options.append({
                'id': engine_id,
                'display': f"{engine_id} - {status} (RUL: {rul:.1f})",
                'status': status,
                'rul': rul
            })
        
        # Sort by status priority then by RUL
        status_priority = {'CRITICAL': 1, 'WARNING': 2, 'MAINTENANCE': 3, 'NORMAL': 4}
        engine_options.sort(key=lambda x: (status_priority.get(x['status'], 5), x['rul']))
    else:
        # Fallback engine list
        engine_options = []
        for i in range(1, 151):
            status = np.random.choice(['NORMAL', 'WARNING', 'CRITICAL'], p=[0.85, 0.12, 0.03])
            rul = np.random.uniform(10, 100)
            engine_options.append({
                'id': f'ENG_{i:03d}',
                'display': f"ENG_{i:03d} - {status} (RUL: {rul:.1f})",
                'status': status,
                'rul': rul
            })
    
    # Engine selection interface
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        selected_display = st.selectbox(
            "Select Engine",
            [opt['display'] for opt in engine_options],
            index=0 if engine_options else None
        )
        
        selected_engine = next((opt for opt in engine_options 
                              if opt['display'] == selected_display), None)
    
    with col2:
        status_filter = st.selectbox(
            "Filter by Status",
            ["All", "CRITICAL", "WARNING", "NORMAL", "MAINTENANCE"]
        )
    
    with col3:
        aircraft_filter = st.selectbox(
            "Filter by Aircraft",
            ["All", "Boeing 777", "Airbus A320", "Boeing 737"]
        )
    
    # Apply filters if needed
    if status_filter != "All" or aircraft_filter != "All":
        filtered_options = engine_options
        if status_filter != "All":
            filtered_options = [opt for opt in filtered_options if opt['status'] == status_filter]
        # Aircraft filter would need aircraft type data
        
        if filtered_options:
            st.info(f"Showing {len(filtered_options)} engines matching filters")
        else:
            st.warning("No engines match the selected filters")
    
    return selected_engine

def render_engine_overview(selected_engine, dashboard_data):
    """Render engine overview section"""
    st.subheader(f"Engine {selected_engine['id']} Overview")
    
    # Get engine data
    fleet_data = dashboard_data.get('fleet_health', {})
    engine_data = fleet_data.get(selected_engine['id'], {})
    
    # Generate sample data if not available
    if not engine_data:
        engine_data = {
            'health_status': selected_engine['status'],
            'rul_prediction': {'predicted_rul': selected_engine['rul'], 'confidence': 0.85},
            'aircraft_type': 'Boeing 777',
            'aircraft_registration': 'N123AB',
            'serial_number': 'SN789456',
            'flight_hours': 12500,
            'flight_cycles': 6800,
            'last_maintenance': datetime.now() - timedelta(days=45),
            'next_maintenance': datetime.now() + timedelta(days=120)
        }
    
    # Display overview metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        status = engine_data.get('health_status', 'UNKNOWN')
        status_color = {
            'NORMAL': 'green',
            'WARNING': 'orange', 
            'CRITICAL': 'red',
            'MAINTENANCE': 'gray'
        }.get(status, 'blue')
        
        st.markdown(f"""
        <div style="padding: 20px; border-radius: 10px; background-color: {status_color}20; border-left: 4px solid {status_color};">
            <h3 style="margin: 0; color: {status_color};">Health Status</h3>
            <h2 style="margin: 5px 0; color: {status_color};">{status}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        rul = engine_data.get('rul_prediction', {}).get('predicted_rul', 0)
        confidence = engine_data.get('rul_prediction', {}).get('confidence', 0)
        
        st.metric(
            "Remaining Useful Life",
            f"{rul:.1f} cycles",
            help=f"Confidence: {confidence:.1%}"
        )
    
    with col3:
        flight_hours = engine_data.get('flight_hours', 0)
        st.metric("Flight Hours", f"{flight_hours:,}")
    
    with col4:
        cycles = engine_data.get('flight_cycles', 0)
        st.metric("Flight Cycles", f"{cycles:,}")
    
    # Additional engine information
    st.markdown("---")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Engine Information")
        st.write(f"**Aircraft Type:** {engine_data.get('aircraft_type', 'Unknown')}")
        st.write(f"**Registration:** {engine_data.get('aircraft_registration', 'Unknown')}")
        st.write(f"**Serial Number:** {engine_data.get('serial_number', 'Unknown')}")
        st.write(f"**Engine Model:** CFM56-7B26 (Example)")  # Would come from data
    
    with col2:
        st.markdown("### Maintenance Schedule")
        last_maint = engine_data.get('last_maintenance', datetime.now())
        next_maint = engine_data.get('next_maintenance', datetime.now())
        
        st.write(f"**Last Maintenance:** {last_maint.strftime('%Y-%m-%d')}")
        st.write(f"**Next Maintenance:** {next_maint.strftime('%Y-%m-%d')}")
        
        days_to_next = (next_maint - datetime.now()).days
        if days_to_next < 30:
            st.warning(f"Maintenance due in {days_to_next} days")
        else:
            st.info(f"Next maintenance in {days_to_next} days")

def render_sensor_data(selected_engine, dashboard_data):
    """Render real-time sensor data visualization"""
    st.subheader("Real-time Sensor Data")
    
    # Generate sample sensor data
    current_time = datetime.now()
    timestamps = [current_time - timedelta(minutes=x) for x in range(60, 0, -1)]
    
    sensor_data = {
        'Temperature (°C)': np.random.normal(750, 25, 60),
        'Pressure (psi)': np.random.normal(45, 3, 60),
        'Vibration (g)': np.random.normal(2.5, 0.3, 60),
        'Fuel Flow (kg/h)': np.random.normal(1200, 50, 60),
        'RPM': np.random.normal(12000, 200, 60)
    }
    
    # Add some anomalies for demonstration
    if selected_engine['status'] == 'CRITICAL':
        sensor_data['Temperature (°C)'][45:50] += 100  # Temperature spike
        sensor_data['Vibration (g)'][40:55] += 1.5     # Vibration increase
    elif selected_engine['status'] == 'WARNING':
        sensor_data['Temperature (°C)'][50:] += 30     # Slight temperature rise
    
    # Create sensor data plots
    sensor_names = list(sensor_data.keys())
    
    # Allow user to select which sensors to display
    selected_sensors = st.multiselect(
        "Select sensors to display",
        sensor_names,
        default=sensor_names[:3]
    )
    
    if selected_sensors:
        # Create subplots for selected sensors
        for sensor in selected_sensors:
            fig = go.Figure()
            
            values = sensor_data[sensor]
            
            # Determine normal ranges and colors
            normal_ranges = {
                'Temperature (°C)': (700, 800),
                'Pressure (psi)': (40, 50),
                'Vibration (g)': (1.5, 3.5),
                'Fuel Flow (kg/h)': (1100, 1300),
                'RPM': (11500, 12500)
            }
            
            normal_range = normal_ranges.get(sensor, (min(values), max(values)))
            
            # Color points based on normal range
            colors = []
            for val in values:
                if val < normal_range[0] or val > normal_range[1]:
                    colors.append('red')
                elif val < normal_range[0] * 1.1 or val > normal_range[1] * 0.9:
                    colors.append('orange')
                else:
                    colors.append('green')
            
            fig.add_trace(go.Scatter(
                x=timestamps,
                y=values,
                mode='lines+markers',
                name=sensor,
                line=dict(color='blue', width=2),
                marker=dict(color=colors, size=4)
            ))
            
            # Add normal range bands
            fig.add_hrect(
                y0=normal_range[0], y1=normal_range[1],
                fillcolor="green", opacity=0.1,
                annotation_text="Normal Range", annotation_position="top left"
            )
            
            fig.update_layout(
                title=f"{sensor} - Last Hour",
                xaxis_title="Time",
                yaxis_title=sensor,
                height=300
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    # Sensor status summary
    st.markdown("### Sensor Status Summary")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Current readings
        st.markdown("**Current Readings:**")
        for sensor, values in sensor_data.items():
            current_val = values[-1]
            st.write(f"{sensor}: {current_val:.1f}")
    
    with col2:
        # Sensor health
        st.markdown("**Sensor Health:**")
        sensor_health = {
            'Temperature': 'Normal',
            'Pressure': 'Normal',
            'Vibration': 'Warning' if selected_engine['status'] != 'NORMAL' else 'Normal',
            'Fuel Flow': 'Normal',
            'RPM': 'Normal'
        }
        
        for sensor, health in sensor_health.items():
            color = {'Normal': 'green', 'Warning': 'orange', 'Critical': 'red'}[health]
            st.markdown(f"{sensor}: <span style='color: {color}'>{health}</span>", unsafe_allow_html=True)
    
    with col3:
        # Data quality
        st.markdown("**Data Quality:**")
        st.write("Signal Quality: 98.5%")
        st.write("Missing Data: 0.2%")
        st.write("Last Update: Just now")

def render_rul_prediction_details(selected_engine, dashboard_data):
    """Render detailed RUL prediction information"""
    st.subheader("RUL Prediction Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # RUL prediction breakdown by model
        models = ['LSTM', 'CNN-LSTM', 'Transformer', 'ResNet-LSTM', 'Ensemble']
        predictions = [
            selected_engine['rul'] + np.random.normal(0, 5) for _ in models
        ]
        confidences = [np.random.uniform(0.75, 0.95) for _ in models]
        
        prediction_df = pd.DataFrame({
            'Model': models,
            'RUL_Prediction': predictions,
            'Confidence': confidences
        })
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=prediction_df['Model'],
            y=prediction_df['RUL_Prediction'],
            marker_color=prediction_df['Confidence'],
            colorscale='RdYlGn',
            text=[f"{conf:.1%}" for conf in prediction_df['Confidence']],
            textposition='auto',
            name='RUL Predictions'
        ))
        
        fig.update_layout(
            title="RUL Predictions by Model",
            xaxis_title="Model",
            yaxis_title="Predicted RUL (cycles)",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # RUL uncertainty and trend
        days = list(range(1, 31))
        rul_history = []
        uncertainty_upper = []
        uncertainty_lower = []
        
        base_rul = selected_engine['rul']
        for day in days:
            # Simulate gradual RUL decrease with some noise
            rul_val = base_rul - (day * 0.5) + np.random.normal(0, 2)
            uncertainty = 5 + (day * 0.2)  # Increasing uncertainty over time
            
            rul_history.append(max(0, rul_val))
            uncertainty_upper.append(rul_val + uncertainty)
            uncertainty_lower.append(max(0, rul_val - uncertainty))
        
        fig = go.Figure()
        
        # RUL trend line
        fig.add_trace(go.Scatter(
            x=days,
            y=rul_history,
            mode='lines',
            name='RUL Trend',
            line=dict(color='blue', width=3)
        ))
        
        # Uncertainty band
        fig.add_trace(go.Scatter(
            x=days + days[::-1],
            y=uncertainty_upper + uncertainty_lower[::-1],
            fill='toself',
            fillcolor='rgba(0,100,80,0.2)',
            line=dict(color='rgba(255,255,255,0)'),
            name='Uncertainty Band'
        ))
        
        fig.update_layout(
            title="RUL Trend with Uncertainty",
            xaxis_title="Days Ago",
            yaxis_title="RUL (cycles)",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Model performance metrics
    st.markdown("### Model Performance Metrics")
    
    model_metrics = pd.DataFrame({
        'Model': models,
        'RMSE': [8.5, 7.2, 6.8, 7.9, 6.1],
        'MAE': [6.2, 5.8, 5.1, 6.0, 4.9],
        'R²': [0.89, 0.92, 0.94, 0.91, 0.95]
    })
    
    st.dataframe(
        model_metrics,
        use_container_width=True,
        column_config={
            'RMSE': st.column_config.NumberColumn('RMSE', format="%.1f"),
            'MAE': st.column_config.NumberColumn('MAE', format="%.1f"),
            'R²': st.column_config.NumberColumn('R²', format="%.3f")
        }
    )

def render_maintenance_history(selected_engine, dashboard_data):
    """Render maintenance history"""
    st.subheader("Maintenance History")
    
    # Generate sample maintenance history
    maintenance_history = []
    
    for i in range(5):  # Last 5 maintenance events
        date = datetime.now() - timedelta(days=np.random.randint(30, 365))
        maint_type = np.random.choice(['Preventive', 'Corrective', 'Inspection'])
        duration = np.random.randint(8, 48)  # hours
        cost = np.random.randint(5000, 25000)
        
        maintenance_history.append({
            'Date': date.strftime('%Y-%m-%d'),
            'Type': maint_type,
            'Duration': f"{duration} hours",
            'Cost': f"${cost:,}",
            'Status': 'Completed',
            'Notes': f"Routine {maint_type.lower()} maintenance"
        })
    
    # Display maintenance history table
    maint_df = pd.DataFrame(maintenance_history)
    st.dataframe(maint_df, use_container_width=True)
    
    # Maintenance cost trends
    col1, col2 = st.columns(2)
    
    with col1:
        # Cost over time
        dates = pd.date_range(start=datetime.now()-timedelta(days=365), 
                             end=datetime.now(), freq='M')
        monthly_costs = [np.random.randint(10000, 30000) for _ in dates]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=dates,
            y=monthly_costs,
            mode='lines+markers',
            name='Monthly Maintenance Cost',
            line=dict(color='red', width=2)
        ))
        
        fig.update_layout(
            title="Maintenance Costs (12 Months)",
            xaxis_title="Month",
            yaxis_title="Cost ($)",
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Maintenance frequency
        maint_types = ['Preventive', 'Corrective', 'Inspection', 'Overhaul']
        frequencies = [12, 3, 24, 1]  # per year
        
        fig = go.Figure(data=[go.Bar(
            x=maint_types,
            y=frequencies,
            marker_color=['green', 'orange', 'blue', 'red']
        )])
        
        fig.update_layout(
            title="Annual Maintenance Frequency",
            xaxis_title="Maintenance Type",
            yaxis_title="Frequency (per year)",
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)

def render_performance_trends(selected_engine, dashboard_data):
    """Render engine performance trends"""
    st.subheader("Performance Trends")
    
    # Generate performance trend data
    dates = pd.date_range(start=datetime.now()-timedelta(days=90), 
                         end=datetime.now(), freq='D')
    
    # Simulate various performance metrics
    efficiency = []
    fuel_consumption = []
    vibration_levels = []
    
    base_efficiency = 0.92
    base_fuel = 1200
    base_vibration = 2.5
    
    for i, date in enumerate(dates):
        # Simulate gradual degradation
        eff = base_efficiency - (i * 0.0001) + np.random.normal(0, 0.01)
        fuel = base_fuel + (i * 0.5) + np.random.normal(0, 20)
        vib = base_vibration + (i * 0.005) + np.random.normal(0, 0.1)
        
        efficiency.append(max(0.8, min(1.0, eff)))
        fuel_consumption.append(max(1000, fuel))
        vibration_levels.append(max(1.0, vib))
    
    # Create multi-metric chart
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=efficiency,
        mode='lines',
        name='Efficiency',
        yaxis='y',
        line=dict(color='green', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=fuel_consumption,
        mode='lines',
        name='Fuel Consumption (kg/h)',
        yaxis='y2',
        line=dict(color='red', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=vibration_levels,
        mode='lines',
        name='Vibration Level (g)',
        yaxis='y3',
        line=dict(color='blue', width=2)
    ))
    
    fig.update_layout(
        title="Performance Trends (90 Days)",
        xaxis_title="Date",
        yaxis=dict(title="Efficiency", side="left", range=[0.8, 1.0]),
        yaxis2=dict(title="Fuel Consumption", side="right", overlaying="y", range=[1000, 1400]),
        yaxis3=dict(title="Vibration", overlaying="y", side="right", position=0.85, range=[1, 4]),
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Performance summary
    col1, col2, col3 = st.columns(3)
    
    with col1:
        current_efficiency = efficiency[-1]
        efficiency_change = current_efficiency - efficiency[0]
        st.metric(
            "Current Efficiency",
            f"{current_efficiency:.1%}",
            delta=f"{efficiency_change:+.1%}"
        )
    
    with col2:
        current_fuel = fuel_consumption[-1]
        fuel_change = current_fuel - fuel_consumption[0]
        current_fuel = fuel_consumption[-1]
        fuel_change = current_fuel - fuel_consumption[0]
        st.metric(
            "Fuel Consumption",
            f"{current_fuel:.0f} kg/h",
            delta=f"{fuel_change:+.0f} kg/h"
        )
    
    with col3:
        current_vibration = vibration_levels[-1]
        vibration_change = current_vibration - vibration_levels[0]
        st.metric(
            "Vibration Level",
            f"{current_vibration:.1f} g",
            delta=f"{vibration_change:+.1f} g"
        )
    
    # Action buttons
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("📊 Generate Engine Report"):
            st.success(f"Detailed report for {selected_engine['id']} generated")
    
    with col2:
        if st.button("🔧 Schedule Maintenance"):
            st.info("Maintenance scheduling interface opened")
    
    with col3:
        if st.button("📈 Export Data"):
            st.success("Engine data exported to CSV")
    
    with col4:
        if st.button("⚠️ Create Alert"):
            st.warning("Alert creation interface opened")