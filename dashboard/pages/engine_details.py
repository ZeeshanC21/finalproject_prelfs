"""
Enhanced Engine Details Page - FIXED
Real-time monitoring of individual engines with model predictions
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def render_engine_details():
    """Render the enhanced engine details page"""
    
    st.markdown("## 🔧 Engine Detailed Monitoring")
    
    # Check if fleet is initialized
    if 'fleet' not in st.session_state or not st.session_state.fleet:
        st.warning("⚠️ No fleet initialized. Please go to the main dashboard.")
        return
    
    # Get current dataset
    dataset_types = list(st.session_state.fleet.keys())
    if not dataset_types:
        st.warning("⚠️ No active fleet found.")
        return
    
    dataset = st.selectbox("Select Dataset", dataset_types)
    fleet = st.session_state.fleet[dataset]
    
    if not fleet:
        st.warning("⚠️ No engines in this fleet.")
        return
    
    # Select engine
    col1, col2 = st.columns([2, 3])
    
    with col1:
        engine_id = st.selectbox(
            "Select Engine",
            list(fleet.keys()),
            format_func=lambda x: f"Engine {x}"
        )
        
        engine = fleet[engine_id]
        
        # Engine overview card
        st.markdown("### Engine Overview")
        
        status_color = {
            "Healthy": "🟢",
            "Warning": "🟡",
            "Critical": "🔴"
        }
        
        st.markdown(f"""
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 1.5rem; border-radius: 10px; color: white;'>
            <h2 style='margin: 0;'>{status_color.get(engine.health_status, '⚪')} Engine {engine_id}</h2>
            <p style='margin: 0.5rem 0 0 0; opacity: 0.9;'>{engine.health_status} Status</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Key metrics
        st.metric("Current RUL", f"{engine.current_rul:.2f} cycles", 
                 f"-{engine.degradation_rate:.2f}/cycle")
        st.metric("Flight Cycles", engine.current_cycle)
        st.metric("Total Flights", engine.total_flights)
        st.metric("Operating Condition", engine.operating_condition)
        st.metric("Dataset Type", engine.dataset_type)
        
        # Degradation indicator
        st.markdown("### Degradation Level")
        degradation_pct = (1 - engine.current_rul / 130) * 100
        st.progress(degradation_pct / 100)
        st.caption(f"{degradation_pct:.1f}% degraded")
        
        # Anomaly status
        if engine.anomaly_detected:
            st.error("⚠️ **ANOMALY DETECTED**")
        else:
            st.success("✓ No anomalies detected")
    
    with col2:
        # RUL History Chart
        st.markdown("### RUL History")
        
        if 'history' in st.session_state and st.session_state.history:
            history_df = pd.DataFrame(st.session_state.history)
            engine_history = history_df[history_df['engine_id'] == engine_id]
            
            if not engine_history.empty:
                fig = go.Figure()
                
                fig.add_trace(go.Scatter(
                    x=engine_history['cycle'],
                    y=engine_history['rul'],
                    mode='lines+markers',
                    name='RUL',
                    line=dict(color='#1f77b4', width=3),
                    marker=dict(size=6)
                ))
                
                # Add threshold lines
                fig.add_hline(y=80, line_dash="dash", line_color="orange", 
                            annotation_text="Warning Threshold")
                fig.add_hline(y=30, line_dash="dash", line_color="red",
                            annotation_text="Critical Threshold")
                
                fig.update_layout(
                    title="RUL Degradation Over Time",
                    xaxis_title="Flight Cycle",
                    yaxis_title="RUL (cycles)",
                    height=300,
                    hovermode='x unified'
                )
                
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No historical data available yet. Run some flight cycles to see trends.")
        else:
            st.info("No historical data available yet.")
    
    # Sensor Readings Section
    st.markdown("---")
    st.markdown("### 📡 Real-Time Sensor Readings")
    
    sensor_data = engine.sensor_readings
    
    # Create tabs for different sensor groups
    tab1, tab2, tab3, tab4 = st.tabs([
        "🌡️ Temperature", "📊 Pressure", "⚙️ Speed", "🔧 Other Sensors"
    ])
    
    with tab1:
        # Temperature sensors
        temp_sensors = {k: v for k, v in sensor_data.items() if k in ['sensor_1', 'sensor_2', 'sensor_3', 'sensor_4']}
        temp_names = {
            'sensor_1': 'T2 - Fan Inlet Temp',
            'sensor_2': 'T24 - LPC Outlet Temp',
            'sensor_3': 'T30 - HPC Outlet Temp',
            'sensor_4': 'T50 - LPT Outlet Temp'
        }
        
        cols = st.columns(2)
        for i, (sensor, value) in enumerate(temp_sensors.items()):
            with cols[i % 2]:
                st.metric(temp_names[sensor], f"{value:.2f} °R")
    
    with tab2:
        # Pressure sensors
        press_sensors = {k: v for k, v in sensor_data.items() if k in ['sensor_5', 'sensor_6', 'sensor_7', 'sensor_11']}
        press_names = {
            'sensor_5': 'P2 - Fan Inlet Pressure',
            'sensor_6': 'P15 - Bypass-Duct Pressure',
            'sensor_7': 'P30 - HPC Outlet Pressure',
            'sensor_11': 'Ps30 - HPC Static Pressure'
        }
        
        cols = st.columns(2)
        for i, (sensor, value) in enumerate(press_sensors.items()):
            with cols[i % 2]:
                st.metric(press_names[sensor], f"{value:.2f} psia")
    
    with tab3:
        # Speed sensors
        speed_sensors = {k: v for k, v in sensor_data.items() if k in ['sensor_8', 'sensor_9', 'sensor_13', 'sensor_14']}
        speed_names = {
            'sensor_8': 'Nf - Physical Fan Speed',
            'sensor_9': 'Nc - Physical Core Speed',
            'sensor_13': 'NRf - Corrected Fan Speed',
            'sensor_14': 'NRc - Corrected Core Speed'
        }
        
        cols = st.columns(2)
        for i, (sensor, value) in enumerate(speed_sensors.items()):
            with cols[i % 2]:
                st.metric(speed_names[sensor], f"{value:.2f} rpm")
    
    with tab4:
        # Other sensors
        other_sensors = {k: v for k, v in sensor_data.items() 
                        if k in ['sensor_10', 'sensor_12', 'sensor_15', 'sensor_16', 'sensor_20', 'sensor_21']}
        other_names = {
            'sensor_10': 'epr - Engine Pressure Ratio',
            'sensor_12': 'phi - Fuel Flow/Ps30 Ratio',
            'sensor_15': 'BPR - Bypass Ratio',
            'sensor_16': 'farB - Fuel-Air Ratio',
            'sensor_20': 'W31 - HPT Coolant Bleed',
            'sensor_21': 'W32 - LPT Coolant Bleed'
        }
        
        cols = st.columns(2)
        for i, (sensor, value) in enumerate(other_sensors.items()):
            with cols[i % 2]:
                st.metric(other_names.get(sensor, sensor), f"{value:.4f}")
    
    # Operating Settings
    st.markdown("### ⚙️ Operating Settings")
    op_cols = st.columns(3)
    
    with op_cols[0]:
        st.metric("Op Setting 1", f"{sensor_data.get('op_setting1', 0):.6f}")
    with op_cols[1]:
        st.metric("Op Setting 2", f"{sensor_data.get('op_setting2', 0):.6f}")
    with op_cols[2]:
        st.metric("Op Setting 3", f"{sensor_data.get('op_setting3', 0):.2f}")
    
    # Model Predictions Section
    st.markdown("---")
    st.markdown("### 🤖 Deep Learning Model Predictions")
    
    if dataset in st.session_state.get('models_loaded', {}):
        if st.button("🔮 Run All 4 Models", type="primary", key="predict_button"):
            with st.spinner("Running predictions from all models..."):
                simulator = st.session_state.simulators[dataset]
                sensor_df = simulator.create_sensor_dataframe(engine, sequence_length=50)
                
                manager = st.session_state.model_manager
                try:
                    # ==========================================
                    # CRITICAL FIX: Pass actual_rul parameter
                    # ==========================================
                    actual_rul = engine.current_rul
                    
                    ensemble_result = manager.predict_ensemble(
                        sensor_df, 
                        dataset,
                        actual_rul=actual_rul,  # <-- FIXED: Added missing parameter
                        sequence_length=50
                    )
                    
                    # Display ensemble result
                    st.markdown("#### 🎯 Ensemble Prediction")
                    ens_col1, ens_col2, ens_col3 = st.columns(3)
                    
                    with ens_col1:
                        st.metric(
                            "Ensemble RUL",
                            f"{ensemble_result.ensemble_rul:.2f} cycles",
                            delta=f"{ensemble_result.ensemble_rul - engine.current_rul:+.2f}"
                        )
                    
                    with ens_col2:
                        st.metric(
                            "Confidence",
                            f"{ensemble_result.ensemble_confidence*100:.1f}%"
                        )
                    
                    with ens_col3:
                        st.metric(
                            "Model Agreement",
                            f"{ensemble_result.model_agreement*100:.1f}%"
                        )
                    
                    # Individual predictions comparison
                    st.markdown("#### 📊 Individual Model Performance")
                    
                    pred_data = []
                    for pred in ensemble_result.individual_predictions:
                        error = abs(pred.predicted_rul - actual_rul)
                        error_pct = (error / actual_rul * 100) if actual_rul > 0 else 0
                        
                        pred_data.append({
                            'Model': pred.model_name.replace('_', ' ').title(),
                            'Predicted RUL': pred.predicted_rul,
                            'Actual RUL': actual_rul,
                            'Error': error,
                            'Error %': error_pct,
                            'Confidence': pred.confidence * 100,
                            'Time (ms)': pred.prediction_time * 1000
                        })
                    
                    pred_df = pd.DataFrame(pred_data)
                    
                    # Bar chart comparison
                    fig = go.Figure()
                    
                    model_names = pred_df['Model'].tolist()
                    predictions = pred_df['Predicted RUL'].tolist()
                    
                    fig.add_trace(go.Bar(
                        name='Predicted RUL',
                        x=model_names,
                        y=predictions,
                        marker_color='lightblue',
                        text=[f"{p:.1f}" for p in predictions],
                        textposition='auto'
                    ))
                    
                    # Add ensemble line
                    fig.add_hline(
                        y=ensemble_result.ensemble_rul,
                        line_dash="dash",
                        line_color="blue",
                        annotation_text=f"Ensemble: {ensemble_result.ensemble_rul:.1f}",
                        annotation_position="right"
                    )
                    
                    # Add actual RUL line
                    fig.add_hline(
                        y=actual_rul,
                        line_dash="dot",
                        line_color="red",
                        annotation_text=f"Actual: {actual_rul:.1f}",
                        annotation_position="left"
                    )
                    
                    fig.update_layout(
                        title="Model Predictions vs Actual RUL",
                        xaxis_title="Model",
                        yaxis_title="RUL (cycles)",
                        height=400,
                        hovermode='x unified'
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Detailed table
                    st.dataframe(
                        pred_df.style.highlight_min(subset=['Error'], color='lightgreen')
                        .format({
                            'Predicted RUL': '{:.2f}',
                            'Actual RUL': '{:.2f}',
                            'Error': '{:.2f}',
                            'Error %': '{:.1f}%',
                            'Confidence': '{:.1f}%',
                            'Time (ms)': '{:.1f}'
                        }),
                        use_container_width=True
                    )
                    
                    # Performance insights
                    best_model = pred_df.loc[pred_df['Error'].idxmin(), 'Model']
                    best_error = pred_df['Error'].min()
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.success(f"🏆 **Best Model**: {best_model} (Error: {best_error:.2f} cycles)")
                    with col2:
                        avg_error = pred_df['Error'].mean()
                        st.info(f"📊 **Average Error**: {avg_error:.2f} cycles")
                    
                except Exception as e:
                    st.error(f"❌ Error during prediction: {str(e)}")
                    with st.expander("Error Details"):
                        import traceback
                        st.code(traceback.format_exc())
    else:
        st.info("⚠️ Models not loaded for this dataset. Load models from the main dashboard.")
    
    # Health Assessment
    st.markdown("---")
    st.markdown("### 🏥 Health Assessment")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Health gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=engine.current_rul,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "RUL Health Index"},
            delta={'reference': 130},
            gauge={
                'axis': {'range': [None, 130]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 30], 'color': "#ffcccc"},
                    {'range': [30, 80], 'color': "#fff4cc"},
                    {'range': [80, 130], 'color': "#ccffcc"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 30
                }
            }
        ))
        
        fig_gauge.update_layout(height=300)
        st.plotly_chart(fig_gauge, use_container_width=True)
    
    with col2:
        # Degradation rate chart
        fig_deg = go.Figure()
        
        # Simulate degradation trend
        cycles_ahead = 50
        future_rul = []
        for i in range(cycles_ahead):
            predicted_rul = max(0, engine.current_rul - (i * engine.degradation_rate))
            future_rul.append(predicted_rul)
        
        fig_deg.add_trace(go.Scatter(
            x=list(range(engine.current_cycle, engine.current_cycle + cycles_ahead)),
            y=future_rul,
            mode='lines',
            fill='tozeroy',
            name='Projected RUL',
            line=dict(color='rgba(31, 119, 180, 0.8)')
        ))
        
        fig_deg.add_hline(y=30, line_dash="dash", line_color="red",
                         annotation_text="Critical Threshold")
        
        fig_deg.update_layout(
            title="RUL Projection (Next 50 Cycles)",
            xaxis_title="Cycle",
            yaxis_title="RUL",
            height=300,
            showlegend=False
        )
        
        st.plotly_chart(fig_deg, use_container_width=True)
    
    # Maintenance Recommendations
    st.markdown("---")
    st.markdown("### 🔧 Maintenance Recommendations")
    
    if engine.current_rul < 30:
        st.error("🚨 **IMMEDIATE MAINTENANCE REQUIRED**")
        st.markdown("""
        - **Priority**: CRITICAL
        - **Action**: Ground aircraft immediately
        - **Estimated Downtime**: 48-72 hours
        - **Recommended Actions**:
          - Complete engine inspection
          - Replace degraded components
          - Comprehensive system check
        """)
    elif engine.current_rul < 80:
        st.warning("⚠️ **MAINTENANCE RECOMMENDED**")
        st.markdown("""
        - **Priority**: HIGH
        - **Action**: Schedule maintenance within 30 cycles
        - **Estimated Downtime**: 24-36 hours
        - **Recommended Actions**:
          - Preventive component replacement
          - Detailed inspection
          - Performance optimization
        """)
    else:
        st.success("✅ **ENGINE HEALTHY**")
        st.markdown("""
        - **Priority**: LOW
        - **Action**: Continue normal operations
        - **Next Check**: Routine inspection at cycle +50
        - **Recommended Actions**:
          - Regular monitoring
          - Standard maintenance schedule
        """)
    
    # Maintenance history
    if engine.last_maintenance_cycle > 0:
        cycles_since = engine.current_cycle - engine.last_maintenance_cycle
        st.info(f"ℹ️ Last maintenance: {cycles_since} cycles ago (Cycle {engine.last_maintenance_cycle})")

# Run the page
if __name__ == "__main__":
    render_engine_details()