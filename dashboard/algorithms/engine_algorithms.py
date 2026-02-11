"""
algorithms/engine_algorithms.py - Unified Engine Analytics Module

Consolidates the core predictive maintenance algorithms into a single,
clean module that dashboard pages can import.  All functions work with
real fleet data from session state -- no mock data, no threading.

Algorithms provided:
  1. Fleet Health Assessment  - aggregate health metrics across engines
  2. Prediction Tracking      - record predictions, compute accuracy over time
  3. Sensor Monitoring        - trend analysis and anomaly summary
  4. Route Risk Assessment    - engine-health-based dispatch risk
  5. Performance Analytics    - live prediction accuracy (RMSE, MAE, R2)
"""

import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple


# =====================================================================
# 1. Fleet Health Assessment
# =====================================================================

def compute_fleet_health(fleet: Dict[int, Any]) -> Dict[str, Any]:
    """
    Algorithm 1+2: Aggregate fleet-level health metrics from real
    engine states.

    Parameters
    ----------
    fleet : dict mapping engine_id -> EngineState

    Returns
    -------
    dict with keys: total, healthy, warning, critical, avg_rul, min_rul,
    max_rul, std_rul, fleet_health_score, availability, anomaly_count,
    avg_degradation_rate, engines_needing_maintenance, risk_engines
    """
    total = len(fleet)
    if total == 0:
        return {'total': 0}

    healthy = warning = critical = 0
    rul_values = []
    deg_rates = []
    anomaly_count = 0
    risk_engines = []
    maintenance_engines = []

    for eid, eng in fleet.items():
        status = getattr(eng, 'health_status', 'Healthy')
        rul = float(getattr(eng, 'current_rul', 0))
        deg_rate = float(getattr(eng, 'degradation_rate', 0))
        anomaly = getattr(eng, 'anomaly_detected', False)

        if status == 'Healthy':
            healthy += 1
        elif status == 'Warning':
            warning += 1
        else:
            critical += 1

        rul_values.append(rul)
        deg_rates.append(deg_rate)

        if anomaly:
            anomaly_count += 1

        # Engines at risk: degradation rate high relative to remaining life
        if rul > 0 and deg_rate / rul > 0.02:
            risk_engines.append(eid)

        # Engines needing maintenance
        if status in ('Warning', 'Critical') or anomaly:
            maintenance_engines.append(eid)

    rul_arr = np.array(rul_values)

    return {
        'total': total,
        'healthy': healthy,
        'warning': warning,
        'critical': critical,
        'avg_rul': float(np.mean(rul_arr)),
        'min_rul': float(np.min(rul_arr)),
        'max_rul': float(np.max(rul_arr)),
        'std_rul': float(np.std(rul_arr)),
        'fleet_health_score': (1.0 - critical / total) * 100,
        'availability': healthy / total,
        'anomaly_count': anomaly_count,
        'avg_degradation_rate': float(np.mean(deg_rates)),
        'engines_needing_maintenance': maintenance_engines,
        'risk_engines': risk_engines,
    }


# =====================================================================
# 2. Prediction Tracking
# =====================================================================

def record_prediction(session_state, engine_id: int, predicted_rul: float,
                      actual_rul: float, dataset: str,
                      model_name: str = "ensemble",
                      confidence: float = 0.0) -> None:
    """
    Store a prediction result in session_state for accuracy tracking.

    Maintains a list at session_state['prediction_history'].
    """
    if 'prediction_history' not in session_state:
        session_state['prediction_history'] = []

    session_state['prediction_history'].append({
        'timestamp': datetime.now(),
        'engine_id': engine_id,
        'predicted_rul': predicted_rul,
        'actual_rul': actual_rul,
        'error': predicted_rul - actual_rul,
        'abs_error': abs(predicted_rul - actual_rul),
        'dataset': dataset,
        'model_name': model_name,
        'confidence': confidence,
    })

    # Cap history length
    if len(session_state['prediction_history']) > 500:
        session_state['prediction_history'] = session_state['prediction_history'][-500:]


def get_prediction_history(session_state,
                           engine_id: int = None) -> List[Dict]:
    """
    Retrieve prediction history, optionally filtered by engine_id.
    """
    history = session_state.get('prediction_history', [])
    if engine_id is not None:
        history = [h for h in history if h['engine_id'] == engine_id]
    return history


# =====================================================================
# 3. Sensor Monitoring
# =====================================================================

def analyze_sensor_trends(engine) -> Dict[str, Any]:
    """
    Algorithm 4 (Streamlit-compatible): Analyze recent sensor readings
    for trend detection and anomaly summary.

    Returns a dict with per-sensor trend direction ('rising', 'falling',
    'stable'), overall degradation indicator, and anomaly details.
    """
    history = getattr(engine, 'sensor_history', [])
    if len(history) < 3:
        return {'has_data': False, 'trends': {}, 'degradation_indicator': 0.0}

    trends = {}
    degradation_signals = 0
    total_sensors = 0

    # Key degradation sensors
    key_sensors = [
        'sensor_2', 'sensor_3', 'sensor_4', 'sensor_7', 'sensor_8',
        'sensor_9', 'sensor_11', 'sensor_12', 'sensor_13', 'sensor_14',
        'sensor_15', 'sensor_17', 'sensor_20', 'sensor_21'
    ]

    for sensor in key_sensors:
        values = [h.get(sensor, None) for h in history]
        values = [v for v in values if v is not None]
        if len(values) < 3:
            continue

        total_sensors += 1

        # Simple linear trend using first vs last half
        mid = len(values) // 2
        first_half_mean = np.mean(values[:mid])
        second_half_mean = np.mean(values[mid:])
        overall_std = np.std(values)

        if overall_std < 1e-6:
            trends[sensor] = 'stable'
            continue

        change_ratio = (second_half_mean - first_half_mean) / (overall_std + 1e-6)

        if change_ratio > 0.5:
            trends[sensor] = 'rising'
            degradation_signals += 1
        elif change_ratio < -0.5:
            trends[sensor] = 'falling'
            degradation_signals += 1
        else:
            trends[sensor] = 'stable'

    degradation_indicator = degradation_signals / max(total_sensors, 1)

    return {
        'has_data': True,
        'trends': trends,
        'degradation_indicator': degradation_indicator,
        'sensors_trending': degradation_signals,
        'total_sensors_checked': total_sensors,
        'anomaly_detected': getattr(engine, 'anomaly_detected', False),
    }


# =====================================================================
# 4. Route Risk Assessment
# =====================================================================

def assess_route_risk(engine, route_duration_hours: float = 8.0) -> Dict[str, Any]:
    """
    Algorithm 5 (simplified): Assess operational risk for dispatching
    an engine on a given route.

    Risk factors:
      - Current RUL relative to thresholds
      - Degradation rate (fast degradation = higher risk)
      - Anomaly flags
      - Route duration (longer = higher risk)

    Returns dict with risk_score (0-1), dispatch_status, and recommendation.
    """
    rul = float(getattr(engine, 'current_rul', 0))
    deg_rate = float(getattr(engine, 'degradation_rate', 0))
    anomaly = getattr(engine, 'anomaly_detected', False)
    status = getattr(engine, 'health_status', 'Healthy')

    # RUL risk (0-1, higher = riskier)
    rul_risk = max(0, min(1.0, 1.0 - rul / 130.0))

    # Degradation rate risk
    deg_risk = min(1.0, deg_rate / 5.0)

    # Anomaly penalty
    anomaly_penalty = 0.3 if anomaly else 0.0

    # Route duration factor (longer routes = more risk)
    duration_factor = min(1.0, route_duration_hours / 16.0)

    # Weighted risk score
    risk_score = (
        rul_risk * 0.40
        + deg_risk * 0.25
        + anomaly_penalty * 0.20
        + duration_factor * 0.15
    )
    risk_score = min(1.0, risk_score)

    # Dispatch decision
    if status == 'Critical' or risk_score > 0.7:
        dispatch = 'GROUNDED'
        recommendation = 'Ground immediately - schedule maintenance'
    elif status == 'Warning' or risk_score > 0.4:
        dispatch = 'RESTRICTED'
        recommendation = 'Restrict to short-duration routes only'
    else:
        dispatch = 'CLEARED'
        recommendation = 'Normal operations - fully available'

    return {
        'risk_score': risk_score,
        'dispatch_status': dispatch,
        'recommendation': recommendation,
        'risk_factors': {
            'rul_risk': rul_risk,
            'degradation_risk': deg_risk,
            'anomaly_risk': anomaly_penalty,
            'duration_risk': duration_factor,
        },
    }


# =====================================================================
# 5. Performance Analytics
# =====================================================================

def compute_prediction_accuracy(session_state) -> Dict[str, Any]:
    """
    Algorithm 7 (real data): Compute prediction accuracy metrics from
    the prediction history stored in session state.

    Returns RMSE, MAE, R-squared, and per-model breakdown.
    """
    history = session_state.get('prediction_history', [])
    if len(history) < 2:
        return {'has_data': False}

    predicted = np.array([h['predicted_rul'] for h in history])
    actual = np.array([h['actual_rul'] for h in history])
    errors = predicted - actual

    # Overall metrics
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(np.abs(errors)))
    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-6))

    # Per-model breakdown
    model_metrics = {}
    models = set(h.get('model_name', 'ensemble') for h in history)
    for model in models:
        model_hist = [h for h in history if h.get('model_name') == model]
        if len(model_hist) < 2:
            continue
        m_pred = np.array([h['predicted_rul'] for h in model_hist])
        m_actual = np.array([h['actual_rul'] for h in model_hist])
        m_err = m_pred - m_actual
        model_metrics[model] = {
            'count': len(model_hist),
            'rmse': float(np.sqrt(np.mean(m_err ** 2))),
            'mae': float(np.mean(np.abs(m_err))),
            'mean_error': float(np.mean(m_err)),
        }

    return {
        'has_data': True,
        'n_predictions': len(history),
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mean_error': float(np.mean(errors)),
        'std_error': float(np.std(errors)),
        'model_metrics': model_metrics,
    }


def compute_fleet_prediction_summary(fleet: Dict[int, Any],
                                     predictions: Dict[int, Any]) -> Dict[str, Any]:
    """
    Compare ensemble predictions against simulated RUL for each engine
    in the fleet to generate a summary of model accuracy.

    Parameters
    ----------
    fleet : dict mapping engine_id -> EngineState
    predictions : dict mapping engine_id -> EnsemblePrediction

    Returns
    -------
    dict with per-engine comparison and aggregate metrics
    """
    comparisons = []
    for eid in fleet:
        eng = fleet[eid]
        pred = predictions.get(eid)
        if pred is None:
            continue

        actual_rul = getattr(eng, 'current_rul', 0)
        predicted_rul = getattr(pred, 'ensemble_rul', actual_rul)
        error = predicted_rul - actual_rul

        comparisons.append({
            'engine_id': eid,
            'actual_rul': actual_rul,
            'predicted_rul': predicted_rul,
            'error': error,
            'abs_error': abs(error),
            'confidence': getattr(pred, 'ensemble_confidence', 0),
            'agreement': getattr(pred, 'model_agreement', 0),
        })

    if not comparisons:
        return {'has_data': False}

    errors = np.array([c['error'] for c in comparisons])
    abs_errors = np.array([c['abs_error'] for c in comparisons])

    return {
        'has_data': True,
        'comparisons': comparisons,
        'n_engines': len(comparisons),
        'rmse': float(np.sqrt(np.mean(errors ** 2))),
        'mae': float(np.mean(abs_errors)),
        'max_error': float(np.max(abs_errors)),
        'mean_confidence': float(np.mean([c['confidence'] for c in comparisons])),
        'mean_agreement': float(np.mean([c['agreement'] for c in comparisons])),
    }
