"""
Engine Details Page - Individual Engine Deep-Dive Monitoring
Real-time sensor readings, RUL predictions, and maintenance recommendations.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import get_display_name, DATASET_INFO, SENSOR_INFO

# Dark theme helper
def dark_layout(title="", height=300):
    return dict(
        title=dict(text=title, font=dict(color='#00d4ff', family='Courier New', size=13)),
        paper_bgcolor='#0f1923', plot_bgcolor='#0f1923',
        font=dict(color='#7eb8da', family='Courier New'),
        height=height,
        xaxis=dict(gridcolor='#1a3a5c', zerolinecolor='#1a3a5c'),
        yaxis=dict(gridcolor='#1a3a5c', zerolinecolor='#1a3a5c'),
        margin=dict(l=40, r=20, t=50, b=40),
    )

def section(title):
    st.markdown(f'<div style="color:#00d4ff; font-family:Courier New; font-size:1.1rem; letter-spacing:2px; text-transform:uppercase; border-bottom:1px solid #1a3a5c; padding-bottom:0.5rem; margin:1.5rem 0 1rem 0;">{title}</div>', unsafe_allow_html=True)

def hud_metric(label, value, delta=None, delta_type="neutral"):
    delta_html = f'<div style="font-size:0.75rem; font-family:Courier New; color:{"#00ff88" if delta_type=="positive" else "#ff4444" if delta_type=="negative" else "#ffa500"}">{delta}</div>' if delta else ""
    return f'<div style="background:linear-gradient(180deg,#0f1923,#131f2e); border:1px solid #1a3a5c; border-radius:6px; padding:0.8rem; text-align:center;"><div style="color:#5a8fa8; font-size:0.65rem; text-transform:uppercase; letter-spacing:1.5px; font-family:Courier New;">{label}</div><div style="color:#e0f0ff; font-size:1.5rem; font-weight:bold; font-family:Courier New; margin:4px 0;">{value}</div>{delta_html}</div>'


def render_engine_details():
    """Render engine details page."""

    section("ENGINE DETAILED MONITORING")

    if 'fleet' not in st.session_state or not st.session_state.fleet:
        st.info("No fleet initialized. Initialize fleet from the main dashboard.")
        return

    dataset_types = list(st.session_state.fleet.keys())
    if not dataset_types:
        st.info("No active fleet found.")
        return

    dataset = st.selectbox("Dataset", dataset_types, key="ed_dataset")
    fleet = st.session_state.fleet[dataset]

    if not fleet:
        st.info("No engines in this fleet.")
        return

    # Engine selector
    col1, col2 = st.columns([1, 3])

    with col1:
        engine_id = st.selectbox("Engine", list(fleet.keys()), format_func=lambda x: f"ENG-{x:03d}", key="ed_engine")
        engine = fleet[engine_id]

        # Engine card
        status_colors = {"Healthy": "#00ff88", "Warning": "#ffa500", "Critical": "#ff4444"}
        sc = status_colors.get(engine.health_status, "#7eb8da")
        st.markdown(f'<div style="background:#0f1923; border:2px solid {sc}; border-radius:8px; padding:1.2rem; text-align:center;"><div style="color:{sc}; font-family:Courier New; font-size:1.3rem; font-weight:bold;">ENG-{engine_id:03d}</div><div style="color:{sc}; font-size:0.8rem; font-family:Courier New;">{engine.health_status.upper()}</div></div>', unsafe_allow_html=True)

        st.markdown("")
        st.markdown(hud_metric("RUL", f"{engine.current_rul:.1f}", "cycles", "positive" if engine.current_rul > 80 else "negative" if engine.current_rul < 30 else "neutral"), unsafe_allow_html=True)
        st.markdown(hud_metric("CYCLE", str(engine.current_cycle), f"{engine.total_flights} flights"), unsafe_allow_html=True)
        st.markdown(hud_metric("DEG RATE", f"{engine.degradation_rate:.2f}", "per cycle"), unsafe_allow_html=True)
        st.markdown(hud_metric("CONDITION", str(engine.operating_condition), engine.dataset_type), unsafe_allow_html=True)

        if engine.anomaly_detected:
            st.markdown('<div style="background:#ff444422; border:1px solid #ff4444; border-radius:4px; padding:0.5rem; text-align:center; color:#ff4444; font-family:Courier New; font-size:0.8rem; margin-top:0.5rem;">ANOMALY DETECTED</div>', unsafe_allow_html=True)

    with col2:
        # RUL gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=engine.current_rul,
            number=dict(font=dict(color='#00d4ff', family='Courier New', size=36)),
            gauge=dict(
                axis=dict(range=[0, 130], tickcolor='#5a8fa8', tickfont=dict(color='#5a8fa8')),
                bar=dict(color='#00d4ff'),
                bgcolor='#0f1923', bordercolor='#1a3a5c',
                steps=[
                    dict(range=[0, 30], color='rgba(255,68,68,0.13)'),
                    dict(range=[30, 80], color='rgba(255,165,0,0.13)'),
                    dict(range=[80, 130], color='rgba(0,255,136,0.13)'),
                ],
                threshold=dict(line=dict(color='#ff4444', width=2), thickness=0.8, value=30),
            )
        ))
        fig_gauge.update_layout(paper_bgcolor='#0f1923', font=dict(color='#7eb8da', family='Courier New'), height=220, margin=dict(l=30,r=30,t=20,b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

        # RUL projection
        cycles_ahead = 50
        future_rul = [max(0, engine.current_rul - i * engine.degradation_rate) for i in range(cycles_ahead)]
        future_cycles = list(range(engine.current_cycle, engine.current_cycle + cycles_ahead))

        fig_proj = go.Figure()
        fig_proj.add_trace(go.Scatter(x=future_cycles, y=future_rul, mode='lines', fill='tozeroy',
                                       line=dict(color='#00d4ff', width=2), fillcolor='rgba(0,212,255,0.1)', name='Projected RUL'))
        fig_proj.add_hline(y=80, line_dash="dash", line_color="rgba(255,165,0,0.27)", annotation_text="WARNING", annotation_font_color="#ffa500")
        fig_proj.add_hline(y=30, line_dash="dash", line_color="rgba(255,68,68,0.27)", annotation_text="CRITICAL", annotation_font_color="#ff4444")
        fig_proj.update_layout(**dark_layout("RUL PROJECTION (NEXT 50 CYCLES)"))
        st.plotly_chart(fig_proj, use_container_width=True)

    # Sensor Readings
    section("SENSOR READINGS")
    sensor_data = engine.sensor_readings

    tab1, tab2, tab3, tab4 = st.tabs(["TEMPERATURE", "PRESSURE", "SPEED", "PERFORMANCE"])

    sensor_groups = {
        'temp': {'sensor_1': 'T2 - Fan Inlet', 'sensor_2': 'T24 - LPC Outlet', 'sensor_3': 'T30 - HPC Outlet', 'sensor_4': 'T50 - LPT Outlet'},
        'press': {'sensor_5': 'P2 - Fan Inlet', 'sensor_6': 'P15 - Bypass Duct', 'sensor_7': 'P30 - HPC Outlet', 'sensor_11': 'Ps30 - HPC Static'},
        'speed': {'sensor_8': 'Nf - Fan Speed', 'sensor_9': 'Nc - Core Speed', 'sensor_13': 'NRf - Corr Fan', 'sensor_14': 'NRc - Corr Core'},
        'perf': {'sensor_10': 'EPR', 'sensor_12': 'phi - Fuel/Ps30', 'sensor_15': 'BPR', 'sensor_16': 'farB - Fuel-Air', 'sensor_20': 'W31 - HPT Bleed', 'sensor_21': 'W32 - LPT Bleed'},
    }
    units = {'temp': '°R', 'press': 'psia', 'speed': 'rpm', 'perf': ''}

    for tab, (group, sensors) in zip([tab1, tab2, tab3, tab4], sensor_groups.items()):
        with tab:
            cols = st.columns(2)
            for i, (skey, sname) in enumerate(sensors.items()):
                val = sensor_data.get(skey, 0)
                unit = units[group]
                with cols[i % 2]:
                    st.markdown(hud_metric(sname, f"{val:.2f}" if abs(val) > 1 else f"{val:.4f}", unit), unsafe_allow_html=True)

    # Operating Settings
    section("OPERATING SETTINGS")
    oc1, oc2, oc3 = st.columns(3)
    with oc1:
        st.markdown(hud_metric("ALTITUDE", f"{sensor_data.get('op_setting1', 0):.4f}"), unsafe_allow_html=True)
    with oc2:
        st.markdown(hud_metric("MACH NUMBER", f"{sensor_data.get('op_setting2', 0):.4f}"), unsafe_allow_html=True)
    with oc3:
        st.markdown(hud_metric("TRA", f"{sensor_data.get('op_setting3', 0):.1f}"), unsafe_allow_html=True)

    # Model Predictions
    section("DEEP LEARNING PREDICTIONS")

    if dataset in st.session_state.get('models_loaded', {}):
        if st.button("RUN ALL 4 MODELS", type="primary", key="ed_predict"):
            with st.spinner("Running inference..."):
                simulator = st.session_state.simulators[dataset]
                sensor_df = simulator.create_sensor_dataframe(engine, sequence_length=50)
                manager = st.session_state.model_manager
                actual_rul = engine.current_rul

                try:
                    ensemble_result = manager.predict_ensemble(sensor_df, dataset, sequence_length=50, actual_rul=actual_rul)

                    e1, e2, e3 = st.columns(3)
                    with e1:
                        st.markdown(hud_metric("ENSEMBLE RUL", f"{ensemble_result.ensemble_rul:.1f}", f"Confidence: {ensemble_result.ensemble_confidence*100:.0f}%"), unsafe_allow_html=True)
                    with e2:
                        st.markdown(hud_metric("AGREEMENT", f"{ensemble_result.model_agreement*100:.0f}%", f"Best: {ensemble_result.best_model}"), unsafe_allow_html=True)
                    with e3:
                        error = abs(ensemble_result.ensemble_rul - actual_rul)
                        st.markdown(hud_metric("ERROR", f"{error:.1f}", f"{error/max(actual_rul,1)*100:.1f}%", "positive" if error < 10 else "negative"), unsafe_allow_html=True)

                    # Bar chart
                    fig = go.Figure()
                    model_names = [p.model_name for p in ensemble_result.individual_predictions]
                    preds = [p.predicted_rul for p in ensemble_result.individual_predictions]
                    colors = ['#00d4ff' if n == ensemble_result.best_model else '#1a3a5c' for n in model_names]
                    fig.add_trace(go.Bar(x=model_names, y=preds, marker_color=colors,
                                         text=[f"{p:.1f}" for p in preds], textposition='outside', textfont=dict(color='#7eb8da')))
                    fig.add_hline(y=ensemble_result.ensemble_rul, line_dash="dash", line_color="#00d4ff",
                                  annotation_text=f"Ensemble: {ensemble_result.ensemble_rul:.1f}", annotation_font_color="#00d4ff")
                    fig.add_hline(y=actual_rul, line_dash="dot", line_color="#ffa500",
                                  annotation_text=f"Simulated: {actual_rul:.1f}", annotation_font_color="#ffa500")
                    fig.update_layout(**dark_layout("MODEL PREDICTIONS COMPARISON", 350))
                    st.plotly_chart(fig, use_container_width=True)

                    # Table
                    pred_data = []
                    for pred in ensemble_result.individual_predictions:
                        me = abs(pred.predicted_rul - actual_rul)
                        pred_data.append({'Model': pred.model_name, 'Predicted RUL': f"{pred.predicted_rul:.1f}",
                                          'Error': f"{me:.1f}", 'Confidence': f"{pred.confidence*100:.0f}%",
                                          'Time (ms)': f"{pred.prediction_time*1000:.0f}"})
                    st.dataframe(pd.DataFrame(pred_data), use_container_width=True)

                except Exception as e:
                    st.error(f"Prediction error: {str(e)}")
    else:
        st.info("Load models from the main dashboard to enable predictions.")

    # Maintenance Recommendations
    section("MAINTENANCE RECOMMENDATIONS")
    if engine.current_rul < 30:
        st.markdown('<div style="background:#ff444422; border:1px solid #ff4444; border-radius:6px; padding:1rem; color:#ff4444; font-family:Courier New;"><b>IMMEDIATE MAINTENANCE REQUIRED</b><br>Priority: CRITICAL | Ground aircraft immediately | Est. downtime: 48-72h</div>', unsafe_allow_html=True)
    elif engine.current_rul < 80:
        st.markdown('<div style="background:#ffa50022; border:1px solid #ffa500; border-radius:6px; padding:1rem; color:#ffa500; font-family:Courier New;"><b>MAINTENANCE RECOMMENDED</b><br>Priority: HIGH | Schedule within 30 cycles | Est. downtime: 24-36h</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div style="background:#00ff8822; border:1px solid #00ff88; border-radius:6px; padding:1rem; color:#00ff88; font-family:Courier New;"><b>ENGINE HEALTHY</b><br>Priority: LOW | Continue normal operations | Next check: +50 cycles</div>', unsafe_allow_html=True)

    if engine.last_maintenance_cycle > 0:
        cycles_since = engine.current_cycle - engine.last_maintenance_cycle
        st.caption(f"Last maintenance: {cycles_since} cycles ago (Cycle {engine.last_maintenance_cycle})")


# Page entry
render_engine_details()
