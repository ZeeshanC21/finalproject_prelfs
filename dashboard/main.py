"""
Main Streamlit Dashboard - Predictive Fleet Management System
Aviation Cockpit-Style Interface for Fleet-Wide RUL Prediction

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

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.real_data_flight_simulator import RealDataFlightSimulator as FlightSimulator, FlightMode, EngineState
from core.model_manager import ModelManager
from core.dashboard_api import set_active_dataset
from config.settings import get_display_name, get_dataset_best_model, DATASET_INFO, MODEL_DISPLAY_NAMES

# Page configuration
st.set_page_config(
    page_title="FleetGuard - Predictive Maintenance",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# AVIATION COCKPIT DARK THEME CSS
# ============================================================================
st.markdown("""
<style>
    /* Global dark theme */
    .stApp {
        background-color: #0a0e17;
    }

    /* Main header - cockpit style */
    .cockpit-header {
        background: linear-gradient(135deg, #0d1b2a 0%, #1b263b 50%, #0d1b2a 100%);
        border: 1px solid #00d4ff33;
        border-radius: 8px;
        padding: 1.2rem 2rem;
        margin-bottom: 1.5rem;
        text-align: center;
        box-shadow: 0 0 20px rgba(0, 212, 255, 0.1);
    }
    .cockpit-header h1 {
        color: #00d4ff;
        font-family: 'Courier New', monospace;
        font-size: 1.8rem;
        margin: 0;
        letter-spacing: 3px;
        text-transform: uppercase;
    }
    .cockpit-header .subtitle {
        color: #7eb8da;
        font-size: 0.85rem;
        letter-spacing: 2px;
        margin-top: 4px;
    }

    /* HUD-style metric cards */
    .hud-metric {
        background: linear-gradient(180deg, #0f1923 0%, #131f2e 100%);
        border: 1px solid #1a3a5c;
        border-radius: 6px;
        padding: 1rem;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    .hud-metric::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, #00d4ff, transparent);
    }
    .hud-metric .label {
        color: #5a8fa8;
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-family: 'Courier New', monospace;
    }
    .hud-metric .value {
        color: #e0f0ff;
        font-size: 1.8rem;
        font-weight: bold;
        font-family: 'Courier New', monospace;
        margin: 4px 0;
    }
    .hud-metric .delta {
        font-size: 0.75rem;
        font-family: 'Courier New', monospace;
    }
    .hud-metric .delta.positive { color: #00ff88; }
    .hud-metric .delta.negative { color: #ff4444; }
    .hud-metric .delta.neutral { color: #ffa500; }

    /* Status indicators */
    .status-healthy { color: #00ff88; text-shadow: 0 0 8px rgba(0,255,136,0.3); }
    .status-warning { color: #ffa500; text-shadow: 0 0 8px rgba(255,165,0,0.3); }
    .status-critical { color: #ff4444; text-shadow: 0 0 8px rgba(255,68,68,0.3); }

    /* Engine status panel */
    .engine-panel {
        background: linear-gradient(180deg, #0f1923 0%, #131f2e 100%);
        border: 1px solid #1a3a5c;
        border-radius: 6px;
        padding: 1rem;
        margin-bottom: 0.5rem;
    }
    .engine-panel .engine-id {
        color: #00d4ff;
        font-family: 'Courier New', monospace;
        font-size: 0.85rem;
        font-weight: bold;
    }

    /* Section headers */
    .section-header {
        color: #00d4ff;
        font-family: 'Courier New', monospace;
        font-size: 1.1rem;
        letter-spacing: 2px;
        text-transform: uppercase;
        border-bottom: 1px solid #1a3a5c;
        padding-bottom: 0.5rem;
        margin: 1.5rem 0 1rem 0;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0d1b2a;
        border-right: 1px solid #1a3a5c;
    }
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #00d4ff;
        font-family: 'Courier New', monospace;
        letter-spacing: 1px;
    }

    /* Button styling */
    .stButton>button {
        background: linear-gradient(135deg, #0d2137 0%, #1a3a5c 100%);
        color: #00d4ff;
        border: 1px solid #00d4ff44;
        border-radius: 4px;
        font-family: 'Courier New', monospace;
        text-transform: uppercase;
        letter-spacing: 1px;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        border-color: #00d4ff;
        box-shadow: 0 0 15px rgba(0, 212, 255, 0.2);
    }
    .stButton>button[kind="primary"] {
        background: linear-gradient(135deg, #003d5c 0%, #00628a 100%);
    }

    /* Plotly chart backgrounds */
    .js-plotly-plot .plotly .bg { fill: #0f1923 !important; }

    /* Table styling */
    .stDataFrame { border: 1px solid #1a3a5c; border-radius: 4px; }

    /* Footer */
    .cockpit-footer {
        background: #0d1b2a;
        border-top: 1px solid #1a3a5c;
        padding: 1rem;
        text-align: center;
        color: #5a8fa8;
        font-family: 'Courier New', monospace;
        font-size: 0.75rem;
        letter-spacing: 1px;
        margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def render_hud_metric(label, value, delta=None, delta_type="neutral"):
    """Render an aviation HUD-style metric card."""
    delta_html = ""
    if delta:
        delta_html = f'<div class="delta {delta_type}">{delta}</div>'
    return f"""
    <div class="hud-metric">
        <div class="label">{label}</div>
        <div class="value">{value}</div>
        {delta_html}
    </div>
    """


def get_plotly_dark_layout(title="", height=350):
    """Return consistent dark theme layout for Plotly charts."""
    return dict(
        title=dict(text=title, font=dict(color='#00d4ff', family='Courier New', size=14)),
        paper_bgcolor='#0f1923',
        plot_bgcolor='#0f1923',
        font=dict(color='#7eb8da', family='Courier New'),
        height=height,
        xaxis=dict(gridcolor='#1a3a5c', zerolinecolor='#1a3a5c'),
        yaxis=dict(gridcolor='#1a3a5c', zerolinecolor='#1a3a5c'),
        legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#7eb8da')),
        margin=dict(l=40, r=20, t=50, b=40),
    )


# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

def initialize_session_state():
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


# ============================================================================
# SIDEBAR - CONTROL PANEL
# ============================================================================

with st.sidebar:
    st.markdown("### CONTROL PANEL")

    dataset_type = st.selectbox(
        "DATASET",
        ["FD001", "FD002", "FD003", "FD004"],
        help="Select C-MAPSS dataset configuration"
    )
    set_active_dataset(dataset_type)

    ds_info = DATASET_INFO.get(dataset_type, {})
    best_model = get_dataset_best_model(dataset_type, display=True)
    st.caption(f"Best: {best_model} | RMSE: {ds_info.get('best_rmse', 'N/A')}")

    st.markdown("---")
    st.markdown("### FLEET INIT")

    num_engines = st.number_input("Engines", min_value=1, max_value=20, value=5)

    if st.button("INITIALIZE FLEET", type="primary"):
        with st.spinner("Initializing fleet..."):
            st.session_state.simulators[dataset_type] = FlightSimulator(dataset_type, data_path="../data")
            st.session_state.fleet[dataset_type] = {}
            # Spread engines across health states for a realistic fleet:
            # ~40% healthy (RUL 80-120), ~40% warning (RUL 35-75), ~20% critical (RUL 10-30)
            for i in range(1, num_engines + 1):
                r = np.random.random()
                if r < 0.4:
                    initial_rul = np.random.randint(80, 120)
                elif r < 0.8:
                    initial_rul = np.random.randint(35, 75)
                else:
                    initial_rul = np.random.randint(10, 30)
                engine = st.session_state.simulators[dataset_type].initialize_engine(i, initial_rul)
                st.session_state.fleet[dataset_type][i] = engine
            set_active_dataset(dataset_type)
            st.success(f"Fleet ready: {num_engines} engines")
            time.sleep(0.5)
            st.rerun()

    st.markdown("---")
    st.markdown("### MODELS")

    if st.button("LOAD DL MODELS"):
        with st.spinner(f"Loading models for {dataset_type}..."):
            if st.session_state.model_manager is None:
                st.session_state.model_manager = ModelManager(outputs_path="../outputs")
            success = st.session_state.model_manager.load_models(dataset_type)
            if success:
                st.session_state.models_loaded[dataset_type] = True
                st.success(f"Models loaded for {dataset_type}")
            else:
                st.error("Failed to load models")

    if dataset_type in st.session_state.models_loaded:
        st.info("Models ready")


# ============================================================================
# MAIN DASHBOARD
# ============================================================================

# Header
st.markdown("""
<div class="cockpit-header">
    <h1>FleetGuard</h1>
    <div class="subtitle">Predictive Fleet Management System | NASA C-MAPSS Deep Learning</div>
</div>
""", unsafe_allow_html=True)

# Check if fleet is initialized
if dataset_type not in st.session_state.fleet or not st.session_state.fleet[dataset_type]:
    st.markdown('<div class="section-header">SYSTEM STATUS</div>', unsafe_allow_html=True)
    st.info("Initialize fleet from the sidebar to begin monitoring.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(render_hud_metric(
            "OPERATING CONDITIONS",
            f"{ds_info.get('conditions', 'N/A')}",
            ds_info.get('condition_desc', '')
        ), unsafe_allow_html=True)
    with col2:
        fault_types = ', '.join(ds_info.get('fault_types', []))
        st.markdown(render_hud_metric("FAULT MODES", f"{ds_info.get('faults', 'N/A')}", fault_types), unsafe_allow_html=True)
    with col3:
        st.markdown(render_hud_metric(
            "TRAJECTORIES",
            f"{ds_info.get('train_trajectories', 0)} / {ds_info.get('test_trajectories', 0)}",
            "TRAIN / TEST"
        ), unsafe_allow_html=True)
    st.stop()


# ============================================================================
# FLEET OVERVIEW
# ============================================================================

st.markdown('<div class="section-header">FLEET STATUS</div>', unsafe_allow_html=True)

fleet = st.session_state.fleet[dataset_type]
fleet_data = []
for engine_id, engine in fleet.items():
    fleet_data.append({
        'Engine': f"ENG-{engine_id:03d}",
        'RUL': engine.current_rul,
        'Cycles': engine.current_index + 1,
        'Status': engine.health_status,
        'Deg Rate': engine.degradation_rate,
        'Flights': engine.total_flights
    })
fleet_df = pd.DataFrame(fleet_data)

healthy_count = sum(1 for e in fleet.values() if e.health_status == "Healthy")
warning_count = sum(1 for e in fleet.values() if e.health_status == "Warning")
critical_count = sum(1 for e in fleet.values() if e.health_status == "Critical")
avg_rul = np.mean([e.current_rul for e in fleet.values()])
min_rul = min(e.current_rul for e in fleet.values())

# Fleet KPIs
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.markdown(render_hud_metric("HEALTHY", str(healthy_count), f"{healthy_count/len(fleet)*100:.0f}%", "positive"), unsafe_allow_html=True)
with col2:
    st.markdown(render_hud_metric("WARNING", str(warning_count), f"{warning_count/len(fleet)*100:.0f}%", "neutral"), unsafe_allow_html=True)
with col3:
    st.markdown(render_hud_metric("CRITICAL", str(critical_count), f"{critical_count/len(fleet)*100:.0f}%", "negative"), unsafe_allow_html=True)
with col4:
    st.markdown(render_hud_metric("AVG RUL", f"{avg_rul:.0f}", "cycles"), unsafe_allow_html=True)
with col5:
    delta_type = "negative" if min_rul < 30 else ("neutral" if min_rul < 80 else "positive")
    st.markdown(render_hud_metric("MIN RUL", f"{min_rul:.0f}", "lowest engine", delta_type), unsafe_allow_html=True)

# Visualizations
col1, col2 = st.columns(2)

with col1:
    fig_rul = go.Figure()
    colors = ['#00ff88' if s == 'Healthy' else '#ffa500' if s == 'Warning' else '#ff4444'
              for s in fleet_df['Status']]
    fig_rul.add_trace(go.Bar(
        x=fleet_df['Engine'], y=fleet_df['RUL'],
        marker_color=colors,
        text=[f"{r:.0f}" for r in fleet_df['RUL']],
        textposition='outside', textfont=dict(color='#7eb8da', size=10)
    ))
    fig_rul.add_hline(y=80, line_dash="dash", line_color="rgba(255,165,0,0.4)", annotation_text="WARNING", annotation_font_color="#ffa500")
    fig_rul.add_hline(y=30, line_dash="dash", line_color="rgba(255,68,68,0.4)", annotation_text="CRITICAL", annotation_font_color="#ff4444")
    fig_rul.update_layout(**get_plotly_dark_layout("REMAINING USEFUL LIFE"))
    st.plotly_chart(fig_rul, use_container_width=True)

with col2:
    status_counts = fleet_df['Status'].value_counts()
    fig_status = go.Figure(data=[go.Pie(
        labels=status_counts.index, values=status_counts.values,
        hole=0.55,
        marker=dict(colors=['#00ff88' if s == 'Healthy' else '#ffa500' if s == 'Warning' else '#ff4444'
                           for s in status_counts.index]),
        textfont=dict(color='white', family='Courier New'),
    )])
    fig_status.update_layout(**get_plotly_dark_layout("FLEET HEALTH DISTRIBUTION"))
    fig_status.update_layout(
        annotations=[dict(text=f"{len(fleet)}", x=0.5, y=0.5, font_size=28, font_color='#00d4ff',
                         font_family='Courier New', showarrow=False)]
    )
    st.plotly_chart(fig_status, use_container_width=True)

# Fleet table
def color_status(val):
    if val == "Healthy":
        return 'background-color: #00ff8822; color: #00ff88'
    elif val == "Warning":
        return 'background-color: #ffa50022; color: #ffa500'
    elif val == "Critical":
        return 'background-color: #ff444422; color: #ff4444'
    return ''

styled_df = fleet_df.style.applymap(color_status, subset=['Status'])
st.dataframe(styled_df, use_container_width=True, height=220)


# ============================================================================
# SIMULATION CONTROL
# ============================================================================

st.markdown('<div class="section-header">FLIGHT SIMULATION</div>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 2])

with col1:
    engine_options = [f"ENG-{i:03d}" for i in fleet.keys()]
    selected_engine_str = st.selectbox("SELECT ENGINE", engine_options)
    selected_engine_id = int(selected_engine_str.split("-")[1])
    st.session_state.selected_engine = selected_engine_id

    flight_mode = st.selectbox(
        "FLIGHT MODE",
        ["Normal Operations", "High-Stress Flight", "Emergency Conditions", "Ground Idle"]
    )

    mode_info = {
        "Normal Operations": ("1x DEG RATE", "positive"),
        "High-Stress Flight": ("2x DEG RATE", "neutral"),
        "Emergency Conditions": ("3.5x DEG RATE", "negative"),
        "Ground Idle": ("0.3x DEG RATE", "positive"),
    }
    rate_text, rate_type = mode_info[flight_mode]
    st.markdown(render_hud_metric("DEGRADATION", rate_text, flight_mode, rate_type), unsafe_allow_html=True)

    flight_mode_map = {
        "Normal Operations": FlightMode.NORMAL,
        "High-Stress Flight": FlightMode.HIGH_STRESS,
        "Emergency Conditions": FlightMode.EMERGENCY,
        "Ground Idle": FlightMode.IDLE
    }
    selected_mode = flight_mode_map[flight_mode]

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("RUN 1 CYCLE", type="primary"):
            engine = fleet[selected_engine_id]
            simulator = st.session_state.simulators[dataset_type]
            updated_engine = simulator.simulate_flight_cycle(engine, selected_mode)
            st.session_state.fleet[dataset_type][selected_engine_id] = updated_engine
            st.session_state.history.append({
                'timestamp': datetime.now(), 'engine_id': selected_engine_id,
                'cycle': updated_engine.current_cycle, 'rul': updated_engine.current_rul,
                'status': updated_engine.health_status
            })
            st.rerun()

    with col_b:
        num_cycles = st.number_input("CYCLES", 1, 50, 5, key="num_cycles")
        if st.button("RUN BATCH"):
            engine = fleet[selected_engine_id]
            simulator = st.session_state.simulators[dataset_type]
            progress_bar = st.progress(0)
            for i in range(num_cycles):
                engine = simulator.simulate_flight_cycle(engine, selected_mode)
                progress_bar.progress((i + 1) / num_cycles)
            st.session_state.fleet[dataset_type][selected_engine_id] = engine
            st.rerun()

    if st.button("MAINTENANCE"):
        engine = fleet[selected_engine_id]
        simulator = st.session_state.simulators[dataset_type]
        recovery = 50 if engine.current_rul < 20 else (40 if engine.current_rul < 50 else 30)
        updated_engine = simulator.apply_maintenance(engine, recovery_amount=recovery)
        st.session_state.fleet[dataset_type][selected_engine_id] = updated_engine
        st.success(f"Maintenance applied: +{recovery} cycles recovered")
        time.sleep(0.5)
        st.rerun()

with col2:
    selected_engine = fleet[selected_engine_id]

    # Engine status HUD
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        rul_type = "positive" if selected_engine.current_rul > 80 else ("neutral" if selected_engine.current_rul > 30 else "negative")
        st.markdown(render_hud_metric("RUL", f"{selected_engine.current_rul:.1f}", "cycles remaining", rul_type), unsafe_allow_html=True)
    with m2:
        st.markdown(render_hud_metric("CYCLE", str(selected_engine.current_cycle), f"+{selected_engine.total_flights} flights"), unsafe_allow_html=True)
    with m3:
        status_class = {"Healthy": "positive", "Warning": "neutral", "Critical": "negative"}
        st.markdown(render_hud_metric("STATUS", selected_engine.health_status, "", status_class.get(selected_engine.health_status, "neutral")), unsafe_allow_html=True)
    with m4:
        st.markdown(render_hud_metric("DEG RATE", f"{selected_engine.degradation_rate:.2f}", "per cycle"), unsafe_allow_html=True)

    # RUL Gauge
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=selected_engine.current_rul,
        number=dict(font=dict(color='#00d4ff', family='Courier New', size=40)),
        gauge=dict(
            axis=dict(range=[0, 130], tickcolor='#5a8fa8', tickfont=dict(color='#5a8fa8')),
            bar=dict(color='#00d4ff'),
            bgcolor='#0f1923',
            bordercolor='#1a3a5c',
            steps=[
                dict(range=[0, 30], color='rgba(255,68,68,0.13)'),
                dict(range=[30, 80], color='rgba(255,165,0,0.13)'),
                dict(range=[80, 130], color='rgba(0,255,136,0.13)'),
            ],
            threshold=dict(line=dict(color='#ff4444', width=2), thickness=0.8, value=30),
        )
    ))
    fig_gauge.update_layout(
        paper_bgcolor='#0f1923', font=dict(color='#7eb8da', family='Courier New'),
        height=250, margin=dict(l=30, r=30, t=30, b=10),
    )
    st.plotly_chart(fig_gauge, use_container_width=True)


# ============================================================================
# MODEL PREDICTIONS
# ============================================================================

if dataset_type in st.session_state.models_loaded:
    st.markdown('<div class="section-header">DEEP LEARNING PREDICTIONS</div>', unsafe_allow_html=True)

    if st.button("RUN ENSEMBLE PREDICTION", type="primary"):
        with st.spinner("Running inference across all models..."):
            selected_engine = fleet[selected_engine_id]
            simulator = st.session_state.simulators[dataset_type]

            # Auto-advance if too few cycles
            if selected_engine.current_index < 10:
                st.info(f"Advancing engine to 20 cycles for better prediction quality...")
                progress = st.progress(0)
                for i in range(20):
                    selected_engine = simulator.simulate_flight_cycle(selected_engine, FlightMode.NORMAL)
                    progress.progress((i + 1) / 20)
                st.session_state.fleet[dataset_type][selected_engine_id] = selected_engine

            sensor_df = simulator.create_sensor_dataframe(selected_engine, sequence_length=50)
            manager = st.session_state.model_manager
            actual_rul = selected_engine.current_rul

            try:
                ensemble_result = manager.predict_ensemble(
                    sensor_df, dataset_type,
                    sequence_length=50,
                    actual_rul=actual_rul
                )

                # Results display
                r1, r2, r3, r4 = st.columns(4)
                with r1:
                    st.markdown(render_hud_metric("ENSEMBLE RUL", f"{ensemble_result.ensemble_rul:.1f}",
                                                  f"Confidence: {ensemble_result.ensemble_confidence*100:.0f}%"), unsafe_allow_html=True)
                with r2:
                    st.markdown(render_hud_metric("AGREEMENT", f"{ensemble_result.model_agreement*100:.0f}%",
                                                  f"Best: {ensemble_result.best_model}"), unsafe_allow_html=True)
                with r3:
                    st.markdown(render_hud_metric("SIMULATED RUL", f"{actual_rul:.1f}", "from trajectory"), unsafe_allow_html=True)
                with r4:
                    error = abs(ensemble_result.ensemble_rul - actual_rul)
                    err_type = "positive" if error < 10 else ("neutral" if error < 20 else "negative")
                    st.markdown(render_hud_metric("PREDICTION ERROR", f"{error:.1f}",
                                                  f"{error/max(actual_rul,1)*100:.1f}%", err_type), unsafe_allow_html=True)

                # Individual model predictions table
                pred_data = []
                for pred in ensemble_result.individual_predictions:
                    model_error = abs(pred.predicted_rul - actual_rul)
                    pred_data.append({
                        'Model': pred.model_name,
                        'Predicted RUL': f"{pred.predicted_rul:.1f}",
                        'Error': f"{model_error:.1f}",
                        'Confidence': f"{pred.confidence*100:.0f}%",
                        'Time (ms)': f"{pred.prediction_time*1000:.0f}",
                    })
                pred_df = pd.DataFrame(pred_data)
                st.dataframe(pred_df, use_container_width=True)

                # Prediction comparison chart
                fig = go.Figure()
                model_names = [p.model_name for p in ensemble_result.individual_predictions]
                predictions = [p.predicted_rul for p in ensemble_result.individual_predictions]
                colors = ['#00d4ff' if n == ensemble_result.best_model else '#1a3a5c' for n in model_names]

                fig.add_trace(go.Bar(
                    x=model_names, y=predictions,
                    marker_color=colors,
                    text=[f"{p:.1f}" for p in predictions],
                    textposition='outside', textfont=dict(color='#7eb8da')
                ))
                fig.add_hline(y=ensemble_result.ensemble_rul, line_dash="dash", line_color="#00d4ff",
                              annotation_text=f"Ensemble: {ensemble_result.ensemble_rul:.1f}", annotation_font_color="#00d4ff")
                fig.add_hline(y=actual_rul, line_dash="dot", line_color="#ffa500",
                              annotation_text=f"Simulated: {actual_rul:.1f}", annotation_font_color="#ffa500")
                fig.update_layout(**get_plotly_dark_layout("MODEL PREDICTIONS COMPARISON"))
                st.plotly_chart(fig, use_container_width=True)

            except Exception as e:
                st.error(f"Prediction failed: {str(e)}")
                with st.expander("Error Details"):
                    import traceback
                    st.code(traceback.format_exc())

# Footer
st.markdown("""
<div class="cockpit-footer">
    FLEETGUARD PREDICTIVE MAINTENANCE SYSTEM &bull;
    NASA C-MAPSS DEEP LEARNING &bull;
    4 MODEL ENSEMBLE (GRU-LSTM | RESNET-LSTM | MULTI-BRANCH CNN-LSTM | LSTM AUTOENCODER)
</div>
""", unsafe_allow_html=True)
