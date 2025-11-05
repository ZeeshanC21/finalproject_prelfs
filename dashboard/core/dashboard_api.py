# dashboard/core/dashboard_api.py
import streamlit as st
import pandas as pd
from typing import Any, Dict, Optional

# NOTE: pages import this module to read/write fleet, simulators, model manager.
# Keep imports lazy to avoid circular imports in Streamlit.

def active_dataset() -> Optional[str]:
    """Return the currently selected dataset (from sidebar)."""
    return st.session_state.get("active_dataset")

def set_active_dataset(dataset_type: str):
    st.session_state["active_dataset"] = dataset_type

def has_fleet(dataset_type: str) -> bool:
    return dataset_type in st.session_state.get("fleet", {}) and bool(st.session_state["fleet"].get(dataset_type))

def get_fleet(dataset_type: Optional[str] = None) -> Dict[int, Any]:
    """Return the fleet dict for dataset_type. If not present, return {}."""
    if dataset_type is None:
        dataset_type = active_dataset()
    fleet = st.session_state.get("fleet", {})
    return fleet.get(dataset_type, {})

def get_engine(engine_id: int, dataset_type: Optional[str] = None):
    if dataset_type is None:
        dataset_type = active_dataset()
    fleet = get_fleet(dataset_type)
    return fleet.get(engine_id)

def update_engine(engine_obj, dataset_type: Optional[str] = None):
    """Replace engine in session_state fleet with updated engine object."""
    if dataset_type is None:
        dataset_type = active_dataset()
    if "fleet" not in st.session_state:
        st.session_state["fleet"] = {}
    if dataset_type not in st.session_state["fleet"]:
        st.session_state["fleet"][dataset_type] = {}
    st.session_state["fleet"][dataset_type][engine_obj.engine_id] = engine_obj

def get_simulator(dataset_type: Optional[str] = None):
    if dataset_type is None:
        dataset_type = active_dataset()
    return st.session_state.get("simulators", {}).get(dataset_type)

def get_model_manager():
    return st.session_state.get("model_manager")

def ensure_models_loaded(dataset_type: str, outputs_path="../outputs") -> bool:
    """Load models via ModelManager if not already loaded. Returns success boolean."""
    mm = get_model_manager()
    if mm is None:
        # lazy import to avoid circular issues
        from core.model_manager import ModelManager
        st.session_state["model_manager"] = ModelManager(outputs_path=outputs_path)
        mm = st.session_state["model_manager"]
    if dataset_type in st.session_state.get("models_loaded", {}):
        return True
    try:
        success = mm.load_models(dataset_type)
        if success:
            st.session_state.setdefault("models_loaded", {})[dataset_type] = True
            return True
        return False
    except Exception as e:
        st.error(f"Model load error: {e}")
        return False

def run_ensemble_prediction_for_engine(engine_id:int, sequence_length:int=50, dataset_type:Optional[str]=None):
    """Run predict_ensemble on the engine and return ensemble_result; raises on failure."""
    mm = get_model_manager()
    if dataset_type is None:
        dataset_type = active_dataset()
    sim = get_simulator(dataset_type)
    fleet = get_fleet(dataset_type)
    engine = fleet.get(engine_id)
    if engine is None:
        raise ValueError(f"Engine {engine_id} not found in fleet for {dataset_type}")
    if mm is None:
        raise RuntimeError("ModelManager not initialized. Call ensure_models_loaded first.")
    # Create sensor dataframe
    sensor_df = sim.create_sensor_dataframe(engine, sequence_length=sequence_length)
    # You may want to pre-check the sensor_df here (op settings etc)
    return mm.predict_ensemble(sensor_df, dataset_type, sequence_length=sequence_length)
