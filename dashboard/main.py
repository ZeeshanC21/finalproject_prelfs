"""
Main Streamlit Dashboard - Interactive Fleet Management System
Run with: streamlit run main.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import time
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.real_data_flight_simulator import RealDataFlightSimulator as FlightSimulator, FlightMode, EngineState
from core.model_manager import ModelManager
from core.dashboard_api import set_active_dataset

# Page configuration
st.set_page_config(
    page_title="Predictive Fleet Management System",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
    }
    .status-healthy {
        color: #28a745;
        font-weight: bold;
    }
    .status-warning {
        color: #ffc107;
        font-weight: bold;
    }
    .status-critical {
        color: #dc3545;
        font-weight: bold;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
def initialize_session_state():
    """Initialize all session state variables"""
    if 'initialized' not in st.session_state:
        st.session_state.initialized = True
        st.session_state.fleet = {}
        st.session_state.model_manager = None
        st.session_state.simulators = {}
        st.session_state.simulation_running = False
        st.session_state.selected_engine = None
        st.session_state.history = []
        st.session_state.models_loaded = {}

initialize_session_state()

# Sidebar - Control Panel
with st.sidebar:
    st.markdown("### 🎮 Control Panel")
    
    # Dataset Selection
    dataset_type = st.selectbox(
        "📊 Dataset Type",
        ["FD001", "FD002", "FD003", "FD004"],
        help="Select the NASA C-MAPSS dataset configuration"
    )
    set_active_dataset(dataset_type)
    st.markdown("---")
    
    # Fleet Management
    st.markdown("### 🛩️ Fleet Management")
    
    num_engines = st.number_input(
        "Number of Engines",
        min_value=1,
        max_value=20,
        value=5,
        help="Total engines in the fleet"
    )
    
    if st.button("🔄 Initialize Fleet", type="primary"):
        with st.spinner("Initializing fleet..."):
            # Initialize simulators with correct data path (go up one directory)
            st.session_state.simulators[dataset_type] = FlightSimulator(dataset_type, data_path="../data")
            
            # Create fleet
            st.session_state.fleet[dataset_type] = {}
            for i in range(1, num_engines + 1):
                initial_rul = np.random.randint(80, 130)
                engine = st.session_state.simulators[dataset_type].initialize_engine(i, initial_rul)
                st.session_state.fleet[dataset_type][i] = engine
            
            st.success(f"✅ Fleet initialized with {num_engines} engines!")
            set_active_dataset(dataset_type)
            time.sleep(1)
            st.rerun()
    
    # Load Models
    st.markdown("---")
    st.markdown("### 🤖 Model Management")
    
    if st.button("📥 Load Deep Learning Models"):
        with st.spinner(f"Loading models for {dataset_type}..."):
            if st.session_state.model_manager is None:
                st.session_state.model_manager = ModelManager(outputs_path="../outputs")
            
            success = st.session_state.model_manager.load_models(dataset_type)
            if success:
                st.session_state.models_loaded[dataset_type] = True
                st.success(f"✅ Models loaded for {dataset_type}!")
            else:
                st.error("❌ Failed to load models")
    
    if dataset_type in st.session_state.models_loaded:
        st.info("✓ Models ready for predictions")

# Main Dashboard
st.markdown('<div class="main-header">✈️ Predictive Fleet Management System</div>', unsafe_allow_html=True)

# Check if fleet is initialized
if dataset_type not in st.session_state.fleet or not st.session_state.fleet[dataset_type]:
    st.info("👈 Please initialize the fleet using the sidebar controls")
    
    # Show dataset information
    col1, col2, col3 = st.columns(3)
    
    dataset_info = {
        "FD001": {"conditions": "1 (Sea Level)", "faults": "1 (HPC Degradation)", "trajectories": "100 train / 100 test"},
        "FD002": {"conditions": "6 (Multiple)", "faults": "1 (HPC Degradation)", "trajectories": "260 train / 259 test"},
        "FD003": {"conditions": "1 (Sea Level)", "faults": "2 (HPC + Fan)", "trajectories": "100 train / 100 test"},
        "FD004": {"conditions": "6 (Multiple)", "faults": "2 (HPC + Fan)", "trajectories": "248 train / 249 test"}
    }
    
    with col1:
        st.metric("Operating Conditions", dataset_info[dataset_type]["conditions"])
    with col2:
        st.metric("Fault Modes", dataset_info[dataset_type]["faults"])
    with col3:
        st.metric("Trajectories", dataset_info[dataset_type]["trajectories"])
    
    st.stop()

# Fleet Overview Section
st.markdown("## 📊 Fleet Overview")

fleet = st.session_state.fleet[dataset_type]
fleet_data = []

for engine_id, engine in fleet.items():
    fleet_data.append({
        'Engine ID': f"Engine {engine_id}",
        'RUL': engine.current_rul,
        'Cycles': engine.current_cycle,
        'Status': engine.health_status,
        'Degradation Rate': engine.degradation_rate,
        'Flights': engine.total_flights
    })

fleet_df = pd.DataFrame(fleet_data)

# Fleet Metrics
col1, col2, col3, col4 = st.columns(4)

healthy_count = sum(1 for e in fleet.values() if e.health_status == "Healthy")
warning_count = sum(1 for e in fleet.values() if e.health_status == "Warning")
critical_count = sum(1 for e in fleet.values() if e.health_status == "Critical")
avg_rul = np.mean([e.current_rul for e in fleet.values()])

with col1:
    st.metric("🟢 Healthy", healthy_count, f"{healthy_count/len(fleet)*100:.0f}%")
with col2:
    st.metric("🟡 Warning", warning_count, f"{warning_count/len(fleet)*100:.0f}%")
with col3:
    st.metric("🔴 Critical", critical_count, f"{critical_count/len(fleet)*100:.0f}%")
with col4:
    st.metric("📈 Avg RUL", f"{avg_rul:.1f}", "cycles")

# Fleet Status Table
st.markdown("### Fleet Status Table")

# Color code status
def color_status(val):
    if val == "Healthy":
        return 'background-color: #d4edda; color: #155724'
    elif val == "Warning":
        return 'background-color: #fff3cd; color: #856404'
    elif val == "Critical":
        return 'background-color: #f8d7da; color: #721c24'
    return ''

styled_df = fleet_df.style.applymap(color_status, subset=['Status'])
st.dataframe(styled_df, use_container_width=True, height=250)

# Visualization
col1, col2 = st.columns(2)

with col1:
    # RUL Distribution
    fig_rul = px.bar(
        fleet_df,
        x='Engine ID',
        y='RUL',
        color='Status',
        title="Remaining Useful Life by Engine",
        color_discrete_map={
            'Healthy': '#28a745',
            'Warning': '#ffc107',
            'Critical': '#dc3545'
        }
    )
    fig_rul.update_layout(height=350)
    st.plotly_chart(fig_rul, use_container_width=True)

with col2:
    # Status Distribution
    status_counts = fleet_df['Status'].value_counts()
    fig_status = px.pie(
        values=status_counts.values,
        names=status_counts.index,
        title="Fleet Health Distribution",
        color=status_counts.index,
        color_discrete_map={
            'Healthy': '#28a745',
            'Warning': '#ffc107',
            'Critical': '#dc3545'
        }
    )
    fig_status.update_layout(height=350)
    st.plotly_chart(fig_status, use_container_width=True)

# Interactive Simulation Control
st.markdown("---")
st.markdown("## 🎮 Interactive Flight Simulation")

col1, col2 = st.columns([1, 2])

with col1:
    st.markdown("### Control Panel")
    
    # Select engine
    engine_options = [f"Engine {i}" for i in fleet.keys()]
    selected_engine_str = st.selectbox("Select Engine", engine_options)
    selected_engine_id = int(selected_engine_str.split()[1])
    st.session_state.selected_engine = selected_engine_id
    
    # Flight mode
    flight_mode = st.selectbox(
        "Flight Mode",
        ["Normal Operations", "High-Stress Flight", "Emergency Conditions", "Ground Idle"],
        help="Different flight modes affect degradation rate"
    )
    
    # Show degradation info for selected mode
    mode_info = {
        "Normal Operations": {"rate": "~1x", "color": "🟢", "desc": "Standard degradation"},
        "High-Stress Flight": {"rate": "~2x", "color": "🟡", "desc": "Accelerated wear"},
        "Emergency Conditions": {"rate": "~3-4x", "color": "🔴", "desc": "Severe degradation"},
        "Ground Idle": {"rate": "~0.3x", "color": "🔵", "desc": "Minimal wear"}
    }
    
    info = mode_info[flight_mode]
    st.info(f"{info['color']} **{info['rate']}** degradation rate - {info['desc']}")
    
    flight_mode_map = {
        "Normal Operations": FlightMode.NORMAL,
        "High-Stress Flight": FlightMode.HIGH_STRESS,
        "Emergency Conditions": FlightMode.EMERGENCY,
        "Ground Idle": FlightMode.IDLE
    }
    
    selected_mode = flight_mode_map[flight_mode]
    
    # Simulation controls
    st.markdown("### Simulation Controls")
    
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("▶️ Run 1 Cycle", type="primary"):
            engine = fleet[selected_engine_id]
            simulator = st.session_state.simulators[dataset_type]
            
            with st.spinner("Simulating flight cycle..."):
                updated_engine = simulator.simulate_flight_cycle(engine, selected_mode)
                st.session_state.fleet[dataset_type][selected_engine_id] = updated_engine
                
                # Add to history
                st.session_state.history.append({
                    'timestamp': datetime.now(),
                    'engine_id': selected_engine_id,
                    'cycle': updated_engine.current_cycle,
                    'rul': updated_engine.current_rul,
                    'status': updated_engine.health_status
                })
                
                st.success("✅ Flight cycle completed!")
                time.sleep(0.5)
                st.rerun()
    
    with col_b:
        num_cycles = st.number_input("Cycles to run", 1, 50, 5, key="num_cycles")
        if st.button("⏩ Run Multiple"):
            engine = fleet[selected_engine_id]
            simulator = st.session_state.simulators[dataset_type]
            
            progress_bar = st.progress(0)
            for i in range(num_cycles):
                engine = simulator.simulate_flight_cycle(engine, selected_mode)
                progress_bar.progress((i + 1) / num_cycles)
                time.sleep(0.1)
            
            st.session_state.fleet[dataset_type][selected_engine_id] = engine
            st.success(f"✅ Completed {num_cycles} cycles!")
            time.sleep(0.5)
            st.rerun()
    
    # Maintenance action
    if st.button("🔧 Apply Maintenance", type="secondary"):
        engine = fleet[selected_engine_id]
        simulator = st.session_state.simulators[dataset_type]
        
        updated_engine = simulator.apply_maintenance(engine, recovery_amount=30)
        st.session_state.fleet[dataset_type][selected_engine_id] = updated_engine
        
        st.success("✅ Maintenance applied! RUL recovered by 30 cycles")
        time.sleep(0.5)
        st.rerun()

with col2:
    st.markdown("### Engine Status Dashboard")
    
    selected_engine = fleet[selected_engine_id]
    
    # Real-time metrics
    metric_col1, metric_col2, metric_col3 = st.columns(3)
    
    with metric_col1:
        st.metric(
            "Current RUL",
            f"{selected_engine.current_rul:.1f}",
            f"-{selected_engine.degradation_rate:.2f}/cycle"
        )
    
    with metric_col2:
        st.metric(
            "Flight Cycles",
            selected_engine.current_cycle,
            f"+{selected_engine.total_flights} flights"
        )
    
    with metric_col3:
        status_emoji = {"Healthy": "🟢", "Warning": "🟡", "Critical": "🔴"}
        st.metric(
            "Health Status",
            f"{status_emoji.get(selected_engine.health_status, '⚪')} {selected_engine.health_status}",
            ""
        )
    
    # Additional metrics
    with st.expander("📊 Additional Engine Metrics", expanded=False):
        met_col1, met_col2, met_col3 = st.columns(3)
        with met_col1:
            st.metric("Operating Condition", selected_engine.operating_condition)
        with met_col2:
            st.metric("Dataset Type", selected_engine.dataset_type)
        with met_col3:
            cycles_since = selected_engine.current_cycle - selected_engine.last_maintenance_cycle
            st.metric("Cycles Since Maintenance", cycles_since)

# Model Predictions Section
if dataset_type in st.session_state.models_loaded:
    st.markdown("---")
    st.markdown("## 🤖 Deep Learning Model Predictions")
    
    if st.button("🔮 Get RUL Predictions from All Models"):
        with st.spinner("Running predictions from all 4 models..."):
            selected_engine = fleet[selected_engine_id]
            simulator = st.session_state.simulators[dataset_type]
            
            # Auto-advance engine if needed for better predictions
            if selected_engine.current_index < 10:
                st.info(f"📊 Engine has only {selected_engine.current_index + 1} cycles. Running 20 cycles for better prediction accuracy...")
                progress = st.progress(0)
                for i in range(20):
                    selected_engine = simulator.simulate_flight_cycle(selected_engine, FlightMode.NORMAL)
                    progress.progress((i + 1) / 20)
                st.session_state.fleet[dataset_type][selected_engine_id] = selected_engine
                st.success(f"✅ Advanced to cycle {selected_engine.current_cycle}")
            
            # DEBUG: Check engine state
            st.write("### 🔍 Debug Information")
            with st.expander("Engine State Debug", expanded=False):
                st.write(f"- Engine ID: {selected_engine.engine_id}")
                st.write(f"- Current Index: {selected_engine.current_index}")
                st.write(f"- Current Cycle: {selected_engine.current_cycle}")
                st.write(f"- Using Real Data: {simulator.use_real_data}")
                st.write(f"- Has Trajectory: {selected_engine.trajectory_data is not None}")
                if selected_engine.trajectory_data is not None:
                    st.write(f"- Trajectory Shape: {selected_engine.trajectory_data.shape}")
                    st.write(f"- Trajectory Columns: {selected_engine.trajectory_data.columns.tolist()[:10]}")
            
            # Create sensor dataframe
            sensor_df = simulator.create_sensor_dataframe(selected_engine, sequence_length=50)
            
            # Check if we have enough data
            if len(sensor_df) < 10:
                st.warning(f"⚠️ Engine only has {len(sensor_df)} cycles of data. Predictions are more accurate with 20+ cycles.")
                st.info("💡 Tip: Run 10-20 flight cycles first, then get predictions for better accuracy.")
            
            # DEBUG: Check sensor dataframe
            with st.expander("Sensor DataFrame Debug", expanded=False):
                st.write(f"- Shape: {sensor_df.shape}")
                st.write(f"- Columns: {sensor_df.columns.tolist()}")
                st.write(f"- Has op_setting1: {'op_setting1' in sensor_df.columns}")
                st.write(f"- Has op_setting2: {'op_setting2' in sensor_df.columns}")
                st.write(f"- Has op_setting3: {'op_setting3' in sensor_df.columns}")
                
                if 'op_setting1' in sensor_df.columns:
                    st.write(f"- op_setting1 range: [{sensor_df['op_setting1'].min():.4f}, {sensor_df['op_setting1'].max():.4f}]")
                if 'sensor_1' in sensor_df.columns:
                    st.write(f"- sensor_1 range: [{sensor_df['sensor_1'].min():.1f}, {sensor_df['sensor_1'].max():.1f}]")
                if 'sensor_2' in sensor_df.columns:
                    st.write(f"- sensor_2 range: [{sensor_df['sensor_2'].min():.1f}, {sensor_df['sensor_2'].max():.1f}]")
                
                st.write("**First 3 rows:**")
                st.dataframe(sensor_df.head(3), use_container_width=True)
            
            # Check if we got real data
            has_op_settings = all(col in sensor_df.columns for col in ['op_setting1', 'op_setting2', 'op_setting3'])
            sensor_1_max = sensor_df['sensor_1'].max() if 'sensor_1' in sensor_df.columns else 0
            
            if not has_op_settings:
                st.error("❌ Missing operating settings! Using simulated data fallback.")
                st.warning("This will produce incorrect predictions. Please reinitialize the fleet.")
                st.stop()
            
            if sensor_1_max < 100:
                st.error(f"❌ Sensor values too low ({sensor_1_max:.1f})! Using simulated data.")
                st.warning("Real C-MAPSS data should have sensor values > 500. Please reinitialize.")
                st.stop()
            
            # Get ensemble prediction
            manager = st.session_state.model_manager
            
            try:
                ensemble_result = manager.predict_ensemble(sensor_df, dataset_type, sequence_length=50)
                
                st.success("✅ Predictions complete!")
                
                # Display results
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        "🎯 Ensemble Prediction",
                        f"{ensemble_result.ensemble_rul:.2f} cycles",
                        f"Confidence: {ensemble_result.ensemble_confidence*100:.1f}%"
                    )
                
                with col2:
                    st.metric(
                        "📊 Model Agreement",
                        f"{ensemble_result.model_agreement*100:.1f}%",
                        f"Best: {ensemble_result.best_model}"
                    )
                
                with col3:
                    actual_rul = selected_engine.current_rul
                    error = abs(ensemble_result.ensemble_rul - actual_rul)
                    st.metric(
                        "🎲 Actual RUL",
                        f"{actual_rul:.2f} cycles",
                        f"Error: {error:.2f}"
                    )
                
                # Individual model predictions
                st.markdown("### Individual Model Predictions")
                
                pred_data = []
                for pred in ensemble_result.individual_predictions:
                    pred_data.append({
                        'Model': pred.model_name.replace('_', ' ').title(),
                        'Predicted RUL': f"{pred.predicted_rul:.2f}",
                        'Confidence': f"{pred.confidence*100:.1f}%",
                        'Time (ms)': f"{pred.prediction_time*1000:.1f}",
                        'Difference from Ensemble': f"{pred.predicted_rul - ensemble_result.ensemble_rul:+.2f}"
                    })
                
                pred_df = pd.DataFrame(pred_data)
                st.dataframe(pred_df, use_container_width=True)
                
                # Visualization
                fig = go.Figure()
                
                # Add individual predictions
                model_names = [p.model_name for p in ensemble_result.individual_predictions]
                predictions = [p.predicted_rul for p in ensemble_result.individual_predictions]
                
                fig.add_trace(go.Bar(
                    x=model_names,
                    y=predictions,
                    name='Model Predictions',
                    marker_color='lightblue'
                ))
                
                # Add ensemble line
                fig.add_hline(
                    y=ensemble_result.ensemble_rul,
                    line_dash="dash",
                    line_color="blue",
                    annotation_text="Ensemble Prediction"
                )
                
                # Add actual RUL line
                fig.add_hline(
                    y=actual_rul,
                    line_dash="dot",
                    line_color="red",
                    annotation_text="Actual RUL"
                )
                
                fig.update_layout(
                    title="Model Predictions Comparison",
                    xaxis_title="Model",
                    yaxis_title="Predicted RUL (cycles)",
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"❌ Prediction failed: {str(e)}")
                with st.expander("Error Details"):
                    import traceback
                    st.code(traceback.format_exc())

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem;'>
    <strong>Predictive Fleet Management System</strong><br>
    Deep Learning-Driven RUL Prediction using NASA C-MAPSS Dataset<br>
    <em>Capstone Project - 2025</em>
</div>
""", unsafe_allow_html=True)