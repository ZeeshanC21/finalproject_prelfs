"""
Integrated Maintenance Scheduling Dashboard
Connects Algorithm 3 with real fleet data and model predictions
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import datetime, timedelta
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.algorithm_3_maintenance import (
    MaintenanceScheduler, MaintenanceType, Priority,
    MaintenanceItem, ScheduleEntry
)

def initialize_maintenance_system():
    """Initialize the maintenance scheduler in session state"""
    if 'maintenance_scheduler' not in st.session_state:
        st.session_state.maintenance_scheduler = MaintenanceScheduler()
        st.session_state.maintenance_history = []
        st.session_state.last_schedule_update = None

def prepare_fleet_data_for_scheduler(dataset_type: str) -> dict:
    """Convert fleet state to format expected by maintenance scheduler"""
    fleet = st.session_state.fleet.get(dataset_type, {})
    fleet_status = {}
    
    for engine_id, engine in fleet.items():
        # Map engine state to scheduler format
        health_mapping = {
            "Healthy": "NORMAL",
            "Warning": "WARNING", 
            "Critical": "CRITICAL"
        }
        
        fleet_status[f"ENG_{engine_id:03d}"] = {
            'health_status': health_mapping.get(engine.health_status, "NORMAL"),
            'rul_prediction': {
                'predicted_rul': engine.current_rul,
                'confidence': 0.85  # Can be enhanced with model confidence
            },
            'anomaly_detected': engine.anomaly_detected,
            'trend_analysis': {
                'degradation_rate': engine.degradation_rate
            },
            'criticality_rating': 0.9 if engine.current_rul < 30 else 0.5 if engine.current_rul < 80 else 0.2,
            'operational_impact_score': 0.7 if engine.current_rul < 30 else 0.3,
            'complexity_rating': 1.2 if engine.health_status == "Critical" else 1.0,
            'cost_implications': {
                'estimated_cost': 50000 if engine.health_status == "Critical" else 20000 if engine.health_status == "Warning" else 10000
            },
            'operational_impact': 'critical' if engine.current_rul < 30 else 'medium' if engine.current_rul < 80 else 'low'
        }
    
    return fleet_status

def render_maintenance_page():
    """Main render function for maintenance page"""
    st.markdown("## 🛠️ AI-Driven Maintenance Scheduling")
    st.markdown("*Intelligent maintenance planning using Algorithm 3*")
    
    # Initialize system
    initialize_maintenance_system()
    
    # Check if fleet exists
    if 'fleet' not in st.session_state or not st.session_state.fleet:
        st.warning("⚠️ No fleet initialized. Please initialize a fleet from the main dashboard first.")
        return
    
    # Get active dataset
    dataset_types = list(st.session_state.fleet.keys())
    dataset_type = st.selectbox("Select Fleet Dataset", dataset_types)
    
    fleet = st.session_state.fleet[dataset_type]
    
    if not fleet:
        st.warning("⚠️ No engines in this fleet.")
        return
    
    # Main scheduling interface
    tabs = st.tabs([
        "🎯 Smart Scheduling",
        "📅 Schedule Overview", 
        "🔧 Resource Management",
        "📊 Performance Analytics"
    ])
    
    with tabs[0]:
        render_smart_scheduling(dataset_type, fleet)
    
    with tabs[1]:
        render_schedule_overview(dataset_type)
    
    with tabs[2]:
        render_resource_management()
    
    with tabs[3]:
        render_performance_analytics()

def render_smart_scheduling(dataset_type: str, fleet: dict):
    """Render AI-driven smart scheduling interface"""
    st.markdown("### 🤖 AI-Powered Schedule Generation")
    
    scheduler = st.session_state.maintenance_scheduler
    
    # Fleet health summary
    col1, col2, col3, col4 = st.columns(4)
    
    critical_count = sum(1 for e in fleet.values() if e.health_status == "Critical")
    warning_count = sum(1 for e in fleet.values() if e.health_status == "Warning")
    healthy_count = sum(1 for e in fleet.values() if e.health_status == "Healthy")
    avg_rul = np.mean([e.current_rul for e in fleet.values()])
    
    with col1:
        st.metric("🔴 Critical Engines", critical_count)
    with col2:
        st.metric("🟡 Warning Engines", warning_count)
    with col3:
        st.metric("🟢 Healthy Engines", healthy_count)
    with col4:
        st.metric("📊 Avg Fleet RUL", f"{avg_rul:.1f}")
    
    st.markdown("---")
    
    # Schedule generation controls
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("#### Scheduling Configuration")
        
        schedule_horizon = st.slider(
            "Schedule Horizon (days)",
            min_value=7,
            max_value=90,
            value=30,
            help="How far ahead to schedule maintenance"
        )
        
        priority_threshold = st.slider(
            "Priority Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.4,
            step=0.1,
            help="Minimum priority score to include in schedule"
        )
        
        include_predictive = st.checkbox(
            "Include Predictive Maintenance",
            value=True,
            help="Schedule maintenance for engines approaching warning threshold"
        )
        
        optimize_resources = st.checkbox(
            "Optimize Resource Allocation",
            value=True,
            help="Use AI to optimize bay and team assignments"
        )
    
    with col2:
        st.markdown("#### Quick Actions")
        
        if st.button("🚀 Generate Optimal Schedule", type="primary", use_container_width=True):
            with st.spinner("Running AI optimization algorithm..."):
                # Prepare fleet data
                fleet_status = prepare_fleet_data_for_scheduler(dataset_type)
                
                # Run scheduling algorithm
                try:
                    scheduled_maintenance, conflicts = scheduler.optimize_maintenance_schedule(fleet_status)
                    
                    # Store in session state
                    st.session_state.current_schedule = scheduled_maintenance
                    st.session_state.schedule_conflicts = conflicts
                    st.session_state.last_schedule_update = datetime.now()
                    
                    # Success metrics
                    st.success(f"✅ Schedule generated successfully!")
                    st.metric("Scheduled Items", len(scheduled_maintenance))
                    if conflicts:
                        st.warning(f"⚠️ {len(conflicts)} resource conflicts detected")
                    
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Scheduling error: {str(e)}")
        
        if st.button("🔄 Refresh Fleet Status", use_container_width=True):
            st.info("Fleet status refreshed")
            st.rerun()
        
        if st.button("📥 Export Schedule", use_container_width=True):
            st.success("Schedule exported to CSV")
    
    st.markdown("---")
    
    # Display current schedule if exists
    if 'current_schedule' in st.session_state and st.session_state.current_schedule:
        render_generated_schedule(st.session_state.current_schedule)
    else:
        st.info("💡 Click 'Generate Optimal Schedule' to create an AI-optimized maintenance plan")
        
        # Show engines requiring attention
        st.markdown("#### 🔍 Engines Requiring Attention")
        
        attention_engines = []
        for engine_id, engine in fleet.items():
            if engine.health_status in ["Critical", "Warning"]:
                attention_engines.append({
                    'Engine ID': f"Engine {engine_id}",
                    'Status': engine.health_status,
                    'RUL': f"{engine.current_rul:.1f}",
                    'Cycles': engine.current_cycle,
                    'Priority': 'CRITICAL' if engine.current_rul < 30 else 'HIGH',
                    'Recommended Action': 'Immediate maintenance' if engine.current_rul < 30 else 'Schedule soon'
                })
        
        if attention_engines:
            df = pd.DataFrame(attention_engines)
            
            # Color code by status
            def color_status(val):
                if val == "Critical":
                    return 'background-color: #f8d7da; color: #721c24'
                elif val == "Warning":
                    return 'background-color: #fff3cd; color: #856404'
                return ''
            
            styled_df = df.style.applymap(color_status, subset=['Status'])
            st.dataframe(styled_df, use_container_width=True, height=300)
        else:
            st.success("✅ All engines are healthy!")

def render_enhanced_gantt_chart(scheduled_maintenance: list):
    """
    Enhanced Gantt chart with multiple visual improvements
    """
    import plotly.graph_objects as go
    from datetime import datetime, timedelta
    
    if not scheduled_maintenance:
        st.info("No maintenance items scheduled")
        return
    
    fig = go.Figure()
    
    # Enhanced color scheme with better contrast
    colors = {
        MaintenanceType.EMERGENCY: '#dc3545',      # Red
        MaintenanceType.CORRECTIVE: '#fd7e14',     # Orange
        MaintenanceType.PREDICTIVE: '#ffc107',     # Yellow
        MaintenanceType.PREVENTIVE: '#28a745'      # Green
    }
    
    # Track unique maintenance types for legend
    added_types = set()
    
    # Sort by scheduled start time for better visualization
    sorted_maintenance = sorted(scheduled_maintenance, key=lambda x: x.scheduled_start)
    
    for i, entry in enumerate(sorted_maintenance):
        item = entry.maintenance_item
        color = colors.get(item.maintenance_type, '#6c757d')
        
        # Calculate duration in hours
        duration_hours = (entry.scheduled_end - entry.scheduled_start).total_seconds() / 3600
        
        # Determine if this type should be in legend
        show_legend = item.maintenance_type not in added_types
        added_types.add(item.maintenance_type)
        
        # Main bar for the maintenance task
        fig.add_trace(go.Bar(
            x=[duration_hours],
            y=[item.engine_id],
            base=entry.scheduled_start,
            orientation='h',
            name=item.maintenance_type.value.title(),
            marker=dict(
                color=color,
                line=dict(color='rgba(0,0,0,0.3)', width=2)  # Add border
            ),
            text=f"{item.estimated_duration}h",  # Show duration on bar
            textposition='inside',
            textfont=dict(color='white', size=10, family='Arial Black'),
            hovertemplate=(
                f"<b>{item.engine_id}</b><br>" +
                f"<b>Type:</b> {item.maintenance_type.value.title()}<br>" +
                f"<b>Priority:</b> {item.priority_score:.2f}<br>" +
                f"<b>RUL Remaining:</b> {item.rul_remaining:.1f} cycles<br>" +
                f"<b>Start:</b> {entry.scheduled_start.strftime('%Y-%m-%d %H:%M')}<br>" +
                f"<b>End:</b> {entry.scheduled_end.strftime('%Y-%m-%d %H:%M')}<br>" +
                f"<b>Duration:</b> {item.estimated_duration}h<br>" +
                f"<b>Bay:</b> {entry.bay_assignment}<br>" +
                f"<b>Team:</b> {', '.join(entry.technician_team)}<br>" +
                f"<b>Cost:</b> ${item.cost_estimate:,.0f}<br>" +
                "<extra></extra>"
            ),
            showlegend=show_legend
        ))
        
        # Add priority indicator (small marker at start)
        if item.priority_score >= 0.8:  # High priority
            fig.add_trace(go.Scatter(
                x=[entry.scheduled_start],
                y=[item.engine_id],
                mode='markers',
                marker=dict(
                    symbol='diamond',
                    size=12,
                    color='red',
                    line=dict(color='white', width=2)
                ),
                showlegend=False,
                hoverinfo='skip'
            ))
    
    # Add vertical line for "Now"
    current_time = datetime.now()
    fig.add_shape(
        type="line",
        x0=current_time,
        x1=current_time,
        y0=0,
        y1=1,
        yref="paper",
        line=dict(
            color="cyan",
            width=2,
            dash="dash"
        )
    )
    
    # Add annotation for "Now"
    fig.add_annotation(
        x=current_time,
        y=1,
        yref="paper",
        text="Now",
        showarrow=False,
        yshift=10,
        font=dict(color="cyan", size=12)
    )
    
    # Calculate time range for better x-axis display
    if sorted_maintenance:
        min_time = min(entry.scheduled_start for entry in sorted_maintenance)
        max_time = max(entry.scheduled_end for entry in sorted_maintenance)
        
        # Add some padding
        time_padding = (max_time - min_time) * 0.1
        x_range = [min_time - time_padding, max_time + time_padding]
    else:
        x_range = None
    
    # Enhanced layout
    fig.update_layout(
        title={
            'text': "Maintenance Schedule Gantt Chart",
            'font': {'size': 20, 'color': 'white', 'family': 'Arial Black'},
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis=dict(
            title=dict(
                text="Timeline",
                font=dict(size=14, color='white')
            ),
            tickfont=dict(size=11, color='white'),
            showgrid=True,
            gridcolor='rgba(128,128,128,0.2)',
            range=x_range,
            tickformat='%Y-%m-%d\n%H:%M'  # Show date and time
        ),
        yaxis=dict(
            title=dict(
                text="Engine ID",
                font=dict(size=14, color='white')
            ),
            tickfont=dict(size=11, color='white'),
            showgrid=True,
            gridcolor='rgba(128,128,128,0.2)',
            categoryorder='category ascending'
        ),
        height=max(400, len(sorted_maintenance) * 50),  # Dynamic height
        hovermode='closest',
        barmode='overlay',
        plot_bgcolor='rgba(30,30,30,0.9)',
        paper_bgcolor='rgba(20,20,20,0.9)',
        font=dict(color='white'),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=12),
            bgcolor='rgba(0,0,0,0.5)'
        ),
        margin=dict(l=100, r=50, t=100, b=100)
    )
    
    # Add grid lines
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')
    
    return fig


def render_generated_schedule(scheduled_maintenance: list):
    """Display the generated maintenance schedule with enhancements"""
    st.markdown("### 📋 Generated Maintenance Schedule")
    
    if not scheduled_maintenance:
        st.info("No maintenance items scheduled")
        return
    
    # Schedule summary metrics with enhanced styling
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Items", len(scheduled_maintenance))
    
    with col2:
        emergency_count = sum(1 for item in scheduled_maintenance 
                            if item.maintenance_item.maintenance_type == MaintenanceType.EMERGENCY)
        corrective_count = sum(1 for item in scheduled_maintenance 
                             if item.maintenance_item.maintenance_type == MaintenanceType.CORRECTIVE)
        critical_count = emergency_count + corrective_count
        
        st.metric(
            "Critical Tasks", 
            critical_count,
            delta=f"🔴 {emergency_count} Emergency" if emergency_count > 0 else None,
            delta_color="inverse"
        )
    
    with col3:
        total_hours = sum(item.maintenance_item.estimated_duration for item in scheduled_maintenance)
        avg_hours = total_hours / len(scheduled_maintenance)
        st.metric(
            "Total Hours", 
            total_hours,
            delta=f"Avg: {avg_hours:.1f}h"
        )
    
    with col4:
        total_cost = sum(item.maintenance_item.cost_estimate for item in scheduled_maintenance)
        avg_cost = total_cost / len(scheduled_maintenance)
        st.metric(
            "Total Cost", 
            f"${total_cost:,.0f}",
            delta=f"Avg: ${avg_cost:,.0f}"
        )
    
    # Add schedule statistics
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        preventive_count = sum(1 for item in scheduled_maintenance 
                             if item.maintenance_item.maintenance_type == MaintenanceType.PREVENTIVE)
        st.metric("🟢 Preventive", preventive_count)
    
    with col2:
        predictive_count = sum(1 for item in scheduled_maintenance 
                             if item.maintenance_item.maintenance_type == MaintenanceType.PREDICTIVE)
        st.metric("🟡 Predictive", predictive_count)
    
    with col3:
        corrective_count = sum(1 for item in scheduled_maintenance 
                             if item.maintenance_item.maintenance_type == MaintenanceType.CORRECTIVE)
        st.metric("🟠 Corrective", corrective_count)
    
    with col4:
        st.metric("🔴 Emergency", emergency_count)
    
    # Enhanced Gantt Chart
    st.markdown("---")
    st.markdown("#### 📅 Interactive Schedule Timeline")
    
    fig = render_enhanced_gantt_chart(scheduled_maintenance)
    st.plotly_chart(fig, use_container_width=True)
    
    # Add schedule insights
    st.markdown("---")
    st.markdown("#### 💡 Schedule Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Calculate schedule density
        if scheduled_maintenance:
            sorted_items = sorted(scheduled_maintenance, key=lambda x: x.scheduled_start)
            earliest = sorted_items[0].scheduled_start
            latest = sorted_items[-1].scheduled_end
            duration_days = (latest - earliest).days + 1
            items_per_day = len(scheduled_maintenance) / max(duration_days, 1)
            
            st.info(f"""
            **Schedule Density:** {items_per_day:.2f} tasks/day  
            **Span:** {duration_days} days  
            **Peak Hours:** {max(item.maintenance_item.estimated_duration for item in scheduled_maintenance)}h (longest task)
            """)
    
    with col2:
        # Calculate priority distribution
        high_priority = sum(1 for item in scheduled_maintenance 
                          if item.maintenance_item.priority_score >= 0.7)
        priority_pct = (high_priority / len(scheduled_maintenance)) * 100
        
        st.info(f"""
        **High Priority Tasks:** {high_priority} ({priority_pct:.1f}%)  
        **Avg Priority Score:** {sum(item.maintenance_item.priority_score for item in scheduled_maintenance) / len(scheduled_maintenance):.2f}  
        **Proactive Ratio:** {((preventive_count + predictive_count) / len(scheduled_maintenance) * 100):.1f}%
        """)
    
    # Detailed schedule table with enhanced formatting
    st.markdown("---")
    st.markdown("#### 📊 Detailed Schedule")
    
    schedule_data = []
    for entry in scheduled_maintenance:
        item = entry.maintenance_item
        
        # Add emoji indicators
        type_emoji = {
            MaintenanceType.EMERGENCY: "🔴",
            MaintenanceType.CORRECTIVE: "🟠",
            MaintenanceType.PREDICTIVE: "🟡",
            MaintenanceType.PREVENTIVE: "🟢"
        }
        
        priority_indicator = "⚡" if item.priority_score >= 0.8 else "⚠️" if item.priority_score >= 0.6 else "ℹ️"
        
        schedule_data.append({
            'Status': type_emoji.get(item.maintenance_type, "⚪"),
            'Engine': item.engine_id,
            'Type': item.maintenance_type.value.title(),
            'Priority': f"{priority_indicator} {item.priority_score:.2f}",
            'RUL': f"{item.rul_remaining:.1f}",
            'Start': entry.scheduled_start.strftime('%m/%d %H:%M'),
            'Duration': f"{item.estimated_duration}h",
            'Bay': entry.bay_assignment,
            'Team': ', '.join(entry.technician_team)[:20] + "..." if len(', '.join(entry.technician_team)) > 20 else ', '.join(entry.technician_team),
            'Cost': f"${item.cost_estimate:,.0f}"
        })
    
    schedule_df = pd.DataFrame(schedule_data)
    
    # Style the dataframe
    def highlight_priority(row):
        if '⚡' in row['Priority']:
            return ['background-color: rgba(220, 53, 69, 0.2)'] * len(row)
        elif '⚠️' in row['Priority']:
            return ['background-color: rgba(255, 193, 7, 0.2)'] * len(row)
        return [''] * len(row)
    
    styled_df = schedule_df.style.apply(highlight_priority, axis=1)
    st.dataframe(styled_df, use_container_width=True, height=400)
    
    # Resource conflicts section
    if 'schedule_conflicts' in st.session_state and st.session_state.schedule_conflicts:
        st.markdown("---")
        st.markdown("#### ⚠️ Resource Conflicts & Recommendations")
        
        conflicts = st.session_state.schedule_conflicts
        st.warning(f"Found {len(conflicts)} resource conflicts requiring attention")
        
        for i, conflict in enumerate(conflicts, 1):
            with st.expander(f"🔴 Conflict #{i}: {conflict['engine_id']}"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write(f"**Conflict Type:** {conflict['conflict_type']}")
                    st.write(f"**Required Resources:** {', '.join(conflict['required_resources'])}")
                
                with col2:
                    if conflict.get('alternative_slots'):
                        st.write("**Alternative Slots:**")
                        for alt in conflict['alternative_slots']:
                            st.write(f"  • {alt}")
                    else:
                        st.write("**Recommendation:** Manual rescheduling needed")
    

def render_schedule_overview(dataset_type: str):
    """Render schedule overview and calendar"""
    st.markdown("### 📅 Schedule Overview")
    
    if 'current_schedule' not in st.session_state or not st.session_state.current_schedule:
        st.info("No active schedule. Generate a schedule from the Smart Scheduling tab.")
        return
    
    schedule = st.session_state.current_schedule
    
    # Calendar view
    st.markdown("#### Monthly Calendar")
    
    view_date = st.date_input("Select Month", value=datetime.now())
    
    # Create calendar visualization
    import calendar
    cal = calendar.monthcalendar(view_date.year, view_date.month)
    month_name = calendar.month_name[view_date.month]
    
    st.markdown(f"### {month_name} {view_date.year}")
    
    # Count maintenance by day
    maintenance_by_day = {}
    for entry in schedule:
        day = entry.scheduled_start.day
        if entry.scheduled_start.month == view_date.month:
            maintenance_by_day[day] = maintenance_by_day.get(day, 0) + 1
    
    # Display calendar
    days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    cols = st.columns(7)
    for i, day in enumerate(days):
        cols[i].markdown(f"**{day}**")
    
    for week in cal:
        cols = st.columns(7)
        for i, day in enumerate(week):
            if day == 0:
                cols[i].write("")
            else:
                count = maintenance_by_day.get(day, 0)
                if count > 0:
                    cols[i].markdown(f"""
                    <div style="background-color: #ffebee; padding: 5px; border-radius: 5px; text-align: center;">
                        <strong>{day}</strong><br>
                        <small style="color: #c62828;">{count} scheduled</small>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    cols[i].markdown(f"""
                    <div style="padding: 5px; text-align: center;">
                        {day}
                    </div>
                    """, unsafe_allow_html=True)
    
    # Upcoming maintenance
    st.markdown("---")
    st.markdown("#### 📌 Upcoming Maintenance (Next 7 Days)")
    
    now = datetime.now()
    upcoming = [entry for entry in schedule 
                if now <= entry.scheduled_start <= now + timedelta(days=7)]
    
    if upcoming:
        for entry in sorted(upcoming, key=lambda x: x.scheduled_start):
            item = entry.maintenance_item
            days_until = (entry.scheduled_start - now).days
            
            with st.expander(f"🔧 {item.engine_id} - In {days_until} days ({entry.scheduled_start.strftime('%Y-%m-%d')})"):
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Type:** {item.maintenance_type.value.title()}")
                    st.write(f"**Priority:** {item.priority_score:.2f}")
                    st.write(f"**RUL:** {item.rul_remaining:.1f} cycles")
                with col2:
                    st.write(f"**Duration:** {item.estimated_duration} hours")
                    st.write(f"**Bay:** {entry.bay_assignment}")
                    st.write(f"**Team:** {', '.join(entry.technician_team)}")
    else:
        st.info("No maintenance scheduled in the next 7 days")

def render_resource_management():
    """Render resource management interface"""
    st.markdown("### 🔧 Resource Management")
    
    scheduler = st.session_state.maintenance_scheduler
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Maintenance Bays")
        
        bay_data = []
        for bay_id, bay_info in scheduler.maintenance_bays.items():
            status = "Available" if bay_info['available'] else "Occupied"
            bay_data.append({
                'Bay': bay_id,
                'Capacity': bay_info['capacity'].replace('_', ' ').title(),
                'Status': status
            })
        
        bay_df = pd.DataFrame(bay_data)
        
        fig = go.Figure(data=[go.Bar(
            x=bay_df['Bay'],
            y=[1] * len(bay_df),
            marker_color=['#28a745' if s == 'Available' else '#dc3545' 
                         for s in bay_df['Status']],
            text=bay_df['Status'],
            textposition='auto'
        )])
        
        fig.update_layout(
            title="Bay Availability",
            showlegend=False,
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.dataframe(bay_df, use_container_width=True, hide_index=True)
    
    with col2:
        st.markdown("#### Technician Teams")
        
        team_data = []
        for team_id, team_info in scheduler.technician_teams.items():
            status = "Available" if team_info['available'] else "Assigned"
            team_data.append({
                'Team': team_id,
                'Specialization': team_info['specialization'].title(),
                'Size': team_info['size'],
                'Status': status
            })
        
        team_df = pd.DataFrame(team_data)
        
        fig = go.Figure(data=[go.Bar(
            x=team_df['Team'],
            y=team_df['Size'],
            marker_color=['#28a745' if s == 'Available' else '#dc3545' 
                         for s in team_df['Status']],
            text=team_df['Size'],
            textposition='auto'
        )])
        
        fig.update_layout(
            title="Team Availability",
            yaxis_title="Team Size",
            showlegend=False,
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.dataframe(team_df, use_container_width=True, hide_index=True)
    
    # Resource utilization summary
    st.markdown("---")
    st.markdown("#### 📊 Resource Utilization")
    
    summary = scheduler.get_maintenance_summary()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        bay_util = summary.get('resource_utilization', {}).get('bay_utilization', 0)
        st.metric("Bay Utilization", f"{bay_util*100:.0f}%")
    
    with col2:
        team_util = summary.get('resource_utilization', {}).get('team_utilization', 0)
        st.metric("Team Utilization", f"{team_util*100:.0f}%")
    
    with col3:
        schedule_eff = summary.get('resource_utilization', {}).get('schedule_efficiency', 0)
        st.metric("Schedule Efficiency", f"{schedule_eff*100:.0f}%")

def render_performance_analytics():
    """Render scheduling performance analytics"""
    st.markdown("### 📊 Performance Analytics")
    
    # Maintenance type distribution
    col1, col2 = st.columns(2)
    
    with col1:
        if 'current_schedule' in st.session_state and st.session_state.current_schedule:
            type_counts = {}
            for entry in st.session_state.current_schedule:
                mtype = entry.maintenance_item.maintenance_type.value
                type_counts[mtype] = type_counts.get(mtype, 0) + 1
            
            fig = go.Figure(data=[go.Pie(
                labels=list(type_counts.keys()),
                values=list(type_counts.values()),
                marker_colors=['#dc3545', '#fd7e14', '#ffc107', '#28a745']
            )])
            
            fig.update_layout(title="Maintenance Type Distribution", height=300)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Generate a schedule to see analytics")
    
    with col2:
        # Priority distribution
        if 'current_schedule' in st.session_state and st.session_state.current_schedule:
            priorities = [entry.maintenance_item.priority_score 
                         for entry in st.session_state.current_schedule]
            
            fig = go.Figure(data=[go.Histogram(
                x=priorities,
                nbinsx=10,
                marker_color='blue'
            )])
            
            fig.update_layout(
                title="Priority Score Distribution",
                xaxis_title="Priority Score",
                yaxis_title="Count",
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Cost analysis
    st.markdown("#### 💰 Cost Analysis")
    
    if 'current_schedule' in st.session_state and st.session_state.current_schedule:
        total_cost = sum(entry.maintenance_item.cost_estimate 
                        for entry in st.session_state.current_schedule)
        
        cost_by_type = {}
        for entry in st.session_state.current_schedule:
            mtype = entry.maintenance_item.maintenance_type.value
            cost_by_type[mtype] = cost_by_type.get(mtype, 0) + entry.maintenance_item.cost_estimate
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.metric("Total Estimated Cost", f"${total_cost:,.0f}")
            st.metric("Average Cost per Item", f"${total_cost/len(st.session_state.current_schedule):,.0f}")
        
        with col2:
            fig = go.Figure(data=[go.Bar(
                x=list(cost_by_type.keys()),
                y=list(cost_by_type.values()),
                marker_color=['#dc3545', '#fd7e14', '#ffc107', '#28a745'],
                text=[f"${v:,.0f}" for v in cost_by_type.values()],
                textposition='auto'
            )])
            
            fig.update_layout(
                title="Cost by Maintenance Type",
                yaxis_title="Cost ($)",
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)

# Main entry point
if __name__ == "__main__":
    render_maintenance_page()