"""
main.py - Aircraft Engine Predictive Maintenance Dashboard Entry Point

This is the main Streamlit application that orchestrates all dashboard components
and provides the navigation interface for the predictive maintenance system.
"""

import streamlit as st
import sys
import os
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Import dashboard components
from config.settings import ConfigManager
from core.data_manager import DataManager
from core.model_manager import ModelManager
from algorithms.algorithm_6_orchestration import SystemOrchestrator

# Import pages
from pages import (
    executive_summary,
    fleet_overview,
    engine_details,
    maintenance_scheduling,
    flight_operations,
    system_performance,
    alerts_notifications
)

class DashboardApp:
    """Main Dashboard Application Class"""
    
    def __init__(self):
        self.config = ConfigManager()
        self.data_manager = DataManager()
        self.model_manager = ModelManager()
        self.orchestrator = SystemOrchestrator()
        
        # Initialize session state
        self._initialize_session_state()
        
    def _initialize_session_state(self):
        """Initialize Streamlit session state variables"""
        if 'user_role' not in st.session_state:
            st.session_state.user_role = 'technical'
        
        if 'selected_engines' not in st.session_state:
            st.session_state.selected_engines = []
            
        if 'dashboard_data' not in st.session_state:
            st.session_state.dashboard_data = {}
            
        if 'last_update' not in st.session_state:
            st.session_state.last_update = None
            
        if 'alerts_active' not in st.session_state:
            st.session_state.alerts_active = []
    
    def render_sidebar(self):
        """Render the sidebar with navigation and controls"""
        st.sidebar.title("Aircraft Engine Dashboard")
        
        # User role selection
        user_role = st.sidebar.selectbox(
            "Select Role",
            ["executive", "maintenance", "operations", "technical"],
            index=["executive", "maintenance", "operations", "technical"].index(st.session_state.user_role)
        )
        st.session_state.user_role = user_role
        
        # Navigation
        st.sidebar.markdown("---")
        st.sidebar.markdown("### Navigation")
        
        # Get available pages based on user role
        available_pages = self._get_available_pages(user_role)
        
        page = st.sidebar.radio(
            "Select Page",
            available_pages,
            format_func=lambda x: x.replace('_', ' ').title()
        )
        
        # System controls
        st.sidebar.markdown("---")
        st.sidebar.markdown("### System Controls")
        
        if st.sidebar.button("Refresh Data"):
            self._refresh_dashboard_data()
            st.sidebar.success("Data refreshed!")
        
        # Display system status
        system_status = self.orchestrator.get_system_status()
        status_color = "🟢" if system_status['status'] == 'healthy' else "🟡" if system_status['status'] == 'warning' else "🔴"
        st.sidebar.markdown(f"**System Status:** {status_color} {system_status['status'].title()}")
        
        # Active alerts count
        active_alerts = len(st.session_state.alerts_active)
        if active_alerts > 0:
            st.sidebar.markdown(f"**Active Alerts:** {active_alerts}")
        
        return page
    
    def _get_available_pages(self, user_role: str) -> list:
        """Get pages available for the user role"""
        all_pages = {
            'executive_summary': 'Executive Summary',
            'fleet_overview': 'Fleet Overview', 
            'engine_details': 'Engine Details',
            'maintenance_scheduling': 'Maintenance Scheduling',
            'flight_operations': 'Flight Operations',
            'system_performance': 'System Performance',
            'alerts_notifications': 'Alerts & Notifications'
        }
        
        role_permissions = self.config.get(f'user_roles.{user_role}', list(all_pages.keys()))
        
        return [page for page in all_pages.keys() if any(perm in page for perm in role_permissions)]
    
    def _refresh_dashboard_data(self):
        """Refresh dashboard data from all sources"""
        try:
            # Refresh data through orchestrator
            st.session_state.dashboard_data = self.orchestrator.get_comprehensive_system_state()
            st.session_state.last_update = st.session_state.dashboard_data.get('timestamp')
            st.session_state.alerts_active = st.session_state.dashboard_data.get('active_alerts', [])
        except Exception as e:
            st.error(f"Error refreshing data: {str(e)}")
    
    def render_main_content(self, page: str):
        """Render the main content based on selected page"""
        try:
            # Ensure data is available
            if not st.session_state.dashboard_data:
                with st.spinner("Loading dashboard data..."):
                    self._refresh_dashboard_data()
            
            # Route to appropriate page
            if page == 'executive_summary':
                executive_summary.render(st.session_state.dashboard_data)
            elif page == 'fleet_overview':
                fleet_overview.render(st.session_state.dashboard_data)
            elif page == 'engine_details':
                engine_details.render(st.session_state.dashboard_data)
            elif page == 'maintenance_scheduling':
                maintenance_scheduling.render(st.session_state.dashboard_data)
            elif page == 'flight_operations':
                flight_operations.render(st.session_state.dashboard_data)
            elif page == 'system_performance':
                system_performance.render(st.session_state.dashboard_data)
            elif page == 'alerts_notifications':
                alerts_notifications.render(st.session_state.dashboard_data)
            else:
                st.error(f"Page '{page}' not found")
                
        except Exception as e:
            st.error(f"Error rendering page: {str(e)}")
            st.exception(e)
    
    def render_header(self):
        """Render the main header"""
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            st.title("Aircraft Engine Predictive Maintenance System")
            
        with col2:
            if st.session_state.last_update:
                st.metric("Last Update", st.session_state.last_update.strftime("%H:%M:%S"))
            
        with col3:
            # Quick stats
            if st.session_state.dashboard_data:
                fleet_data = st.session_state.dashboard_data.get('fleet_health', {})
                total_engines = len(fleet_data)
                critical_engines = sum(1 for engine in fleet_data.values() 
                                     if engine.get('health_status') == 'CRITICAL')
                
                if critical_engines > 0:
                    st.metric("Critical Engines", critical_engines, delta=f"of {total_engines}")
                else:
                    st.metric("Fleet Status", "Healthy", delta=f"{total_engines} engines")
    
    def run(self):
        """Main application entry point"""
        # Custom CSS
        st.markdown("""
        <style>
        .main-header {
            padding: 1rem 0;
            border-bottom: 2px solid #e0e0e0;
            margin-bottom: 2rem;
        }
        .metric-card {
            background: #f8f9fa;
            padding: 1rem;
            border-radius: 8px;
            border: 1px solid #e0e0e0;
        }
        .alert-critical {
            background: #ffe6e6;
            border-left: 4px solid #ff4444;
            padding: 0.5rem;
            margin: 0.5rem 0;
        }
        .alert-warning {
            background: #fff8e1;
            border-left: 4px solid #ffb300;
            padding: 0.5rem;
            margin: 0.5rem 0;
        }
        </style>
        """, unsafe_allow_html=True)
        
        # Render header
        self.render_header()
        
        # Render sidebar and get selected page
        selected_page = self.render_sidebar()
        
        # Render main content
        self.render_main_content(selected_page)
        
        # Auto-refresh mechanism (optional)
        if st.checkbox("Auto-refresh (30s)", value=False):
            time.sleep(30)
            st.experimental_rerun()

def main():
    """Main function to run the dashboard"""
    try:
        app = DashboardApp()
        app.run()
    except Exception as e:
        st.error("Failed to initialize dashboard")
        st.exception(e)

if __name__ == "__main__":
    main()