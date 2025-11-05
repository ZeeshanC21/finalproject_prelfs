"""
Maintenance Scheduling Dashboard Page
Advanced maintenance planning and resource management
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import datetime, timedelta, date
import numpy as np
import calendar

def render(dashboard_data):
    """Render the maintenance scheduling page"""
    
    st.header("Maintenance Scheduling")
    st.markdown("*Advanced maintenance planning and optimization*")
    
    # Maintenance overview
    render_maintenance_overview(dashboard_data)
    
    # Scheduling interface
    render_scheduling_interface(dashboard_data)
    
    # Resource management
    render_resource_management(dashboard_data)
    
    # Maintenance calendar
    render_maintenance_calendar(dashboard_data)
    
    # Performance metrics
    render_scheduling_metrics(dashboard_data)

def render_maintenance_overview(dashboard_data):
    """Render maintenance overview metrics"""
    st.subheader("Maintenance Overview")
    
    maintenance_data = dashboard_data.get('maintenance_schedule', {})
    
    # Get current maintenance status
    scheduled_items = maintenance_data.get('scheduled_maintenance', [])
    conflicts = maintenance_data.get('resource_conflicts', [])
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        pending_count = len(scheduled_items) if scheduled_items else 12
        st.metric("Pending Maintenance", pending_count)
    
    with col2:
        in_progress = np.random.randint(2, 6)
        st.metric("In Progress", in_progress)
    
    with col3:
        resource_conflicts = len(conflicts) if conflicts else 2
        st.metric("Resource Conflicts", resource_conflicts, 
                 delta=f"-{resource_conflicts}" if resource_conflicts > 0 else None)
    
    with col4:
        completion_rate = 94.2
        st.metric("Completion Rate", f"{completion_rate}%", 
                 delta="2.1%")
    
    # Maintenance priority distribution
    col1, col2 = st.columns(2)
    
    with col1:
        priority_data = {
            'Critical': 3,
            'High': 8,
            'Medium': 15,
            'Low': 10
        }
        
        fig = go.Figure(data=[go.Pie(
            labels=list(priority_data.keys()),
            values=list(priority_data.values()),
            marker_colors=['#dc3545', '#fd7e14', '#ffc107', '#28a745']
        )])
        
        fig.update_layout(
            title="Maintenance Priority Distribution",
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Maintenance types
        type_data = {
            'Preventive': 22,
            'Predictive': 10,
            'Corrective': 3,
            'Emergency': 1
        }
        
        fig = go.Figure(data=[go.Bar(
            x=list(type_data.keys()),
            y=list(type_data.values()),
            marker_color=['#28a745', '#17a2b8', '#ffc107', '#dc3545']
        )])
        
        fig.update_layout(
            title="Maintenance Types (This Month)",
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)

def render_scheduling_interface(dashboard_data):
    """Render interactive scheduling interface"""
    st.subheader("Schedule New Maintenance")
    
    with st.expander("Create New Maintenance Task", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            engine_id = st.selectbox(
                "Select Engine",
                [f"ENG_{i:03d}" for i in range(1, 151)],
                help="Choose engine for maintenance"
            )
            
            maintenance_type = st.selectbox(
                "Maintenance Type",
                ["Preventive", "Predictive", "Corrective", "Inspection", "Overhaul"]
            )
            
            priority = st.selectbox(
                "Priority Level",
                ["Low", "Medium", "High", "Critical"]
            )
            
            estimated_duration = st.number_input(
                "Estimated Duration (hours)",
                min_value=1,
                max_value=168,
                value=24
            )
        
        with col2:
            scheduled_date = st.date_input(
                "Preferred Start Date",
                value=datetime.now() + timedelta(days=7),
                min_value=datetime.now().date()
            )
            
            maintenance_bay = st.selectbox(
                "Preferred Bay",
                ["Auto-assign", "Bay A", "Bay B", "Bay C", "Bay D"]
            )
            
            technician_team = st.selectbox(
                "Technician Team",
                ["Auto-assign", "Team Alpha", "Team Beta", "Team Gamma", "Team Delta"]
            )
            
            special_requirements = st.text_area(
                "Special Requirements",
                placeholder="Enter any special tools, parts, or requirements..."
            )
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("Schedule Maintenance", type="primary"):
                st.success(f"Maintenance scheduled for {engine_id} on {scheduled_date}")
        
        with col2:
            if st.button("Check Availability"):
                st.info("Checking resource availability...")
                # Simulate availability check
                if np.random.random() > 0.3:
                    st.success("Resources available for selected date")
                else:
                    st.warning("Limited availability - alternative dates suggested")
        
        with col3:
            if st.button("Optimize Schedule"):
                st.info("AI optimization in progress...")
                st.success("Optimal schedule generated with 15% efficiency improvement")
    
    # Current maintenance queue
    st.subheader("Maintenance Queue")
    
    # Generate sample queue data
    queue_data = []
    for i in range(15):
        engine_id = f"ENG_{np.random.randint(1, 151):03d}"
        maint_type = np.random.choice(['Preventive', 'Predictive', 'Corrective'])
        priority = np.random.choice(['Low', 'Medium', 'High', 'Critical'], p=[0.3, 0.4, 0.25, 0.05])
        scheduled_date = datetime.now() + timedelta(days=np.random.randint(1, 30))
        duration = np.random.randint(8, 48)
        
        queue_data.append({
            'Engine ID': engine_id,
            'Type': maint_type,
            'Priority': priority,
            'Scheduled Date': scheduled_date.strftime('%Y-%m-%d'),
            'Duration (hrs)': duration,
            'Status': np.random.choice(['Pending', 'Scheduled', 'In Progress'], p=[0.5, 0.4, 0.1])
        })
    
    queue_df = pd.DataFrame(queue_data)
    
    # Add filtering options
    col1, col2, col3 = st.columns(3)
    
    with col1:
        priority_filter = st.multiselect(
            "Filter by Priority",
            ["Low", "Medium", "High", "Critical"],
            default=["Medium", "High", "Critical"]
        )
    
    with col2:
        type_filter = st.multiselect(
            "Filter by Type",
            ["Preventive", "Predictive", "Corrective"],
            default=["Preventive", "Predictive", "Corrective"]
        )
    
    with col3:
        status_filter = st.multiselect(
            "Filter by Status",
            ["Pending", "Scheduled", "In Progress"],
            default=["Pending", "Scheduled", "In Progress"]
        )
    
    # Apply filters
    filtered_df = queue_df[
        (queue_df['Priority'].isin(priority_filter)) &
        (queue_df['Type'].isin(type_filter)) &
        (queue_df['Status'].isin(status_filter))
    ]
    
    # Display queue with color coding
    st.dataframe(
        filtered_df,
        use_container_width=True,
        column_config={
            'Priority': st.column_config.SelectboxColumn(
                'Priority',
                options=['Low', 'Medium', 'High', 'Critical']
            ),
            'Status': st.column_config.SelectboxColumn(
                'Status',
                options=['Pending', 'Scheduled', 'In Progress']
            )
        }
    )

def render_resource_management(dashboard_data):
    """Render resource management interface"""
    st.subheader("Resource Management")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Maintenance bay utilization
        bay_utilization = {
            'Bay A': 85,
            'Bay B': 92,
            'Bay C': 67,
            'Bay D': 78
        }
        
        fig = go.Figure()
        
        for bay, utilization in bay_utilization.items():
            color = '#dc3545' if utilization > 90 else '#ffc107' if utilization > 80 else '#28a745'
            
            fig.add_trace(go.Bar(
                x=[bay],
                y=[utilization],
                marker_color=color,
                text=f"{utilization}%",
                textposition='auto',
                name=bay
            ))
        
        fig.update_layout(
            title="Maintenance Bay Utilization",
            yaxis_title="Utilization (%)",
            showlegend=False,
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Technician team availability
        team_availability = {
            'Team Alpha': 4,
            'Team Beta': 3,
            'Team Gamma': 5,
            'Team Delta': 2
        }
        
        total_capacity = 6  # Max team size
        
        fig = go.Figure()
        
        for team, available in team_availability.items():
            utilization = (total_capacity - available) / total_capacity * 100
            color = '#dc3545' if available <= 1 else '#ffc107' if available <= 2 else '#28a745'
            
            fig.add_trace(go.Bar(
                x=[team],
                y=[available],
                marker_color=color,
                text=f"{available}/{total_capacity}",
                textposition='auto',
                name=team
            ))
        
        fig.update_layout(
            title="Technician Team Availability",
            yaxis_title="Available Technicians",
            showlegend=False,
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Resource scheduling conflicts
    st.markdown("### Resource Conflicts")
    
    conflicts_data = [
        {
            'Date': '2024-01-15',
            'Resource': 'Bay A',
            'Conflict': 'Double booking - ENG_045 and ENG_089',
            'Resolution': 'Move ENG_089 to Bay B',
            'Status': 'Resolved'
        },
        {
            'Date': '2024-01-18',
            'Resource': 'Team Beta',
            'Conflict': 'Insufficient technicians for concurrent tasks',
            'Resolution': 'Reschedule ENG_023 to next week',
            'Status': 'Pending'
        }
    ]
    
    if conflicts_data:
        conflicts_df = pd.DataFrame(conflicts_data)
        st.dataframe(conflicts_df, use_container_width=True)
    else:
        st.success("No current resource conflicts")
    
    # Resource optimization suggestions
    st.markdown("### Optimization Suggestions")
    
    suggestions = [
        "Move ENG_067 maintenance from Bay B to Bay C to balance workload",
        "Combine similar maintenance tasks on 2024-01-20 to optimize team utilization",
        "Consider overtime for Team Delta to reduce backlog by 2 days"
    ]
    
    for i, suggestion in enumerate(suggestions, 1):
        st.info(f"{i}. {suggestion}")

def render_maintenance_calendar(dashboard_data):
    """Render maintenance calendar view"""
    st.subheader("Maintenance Calendar")
    
    # Calendar view selection
    view_type = st.selectbox(
        "Calendar View",
        ["Month", "Week", "Day"],
        index=0
    )
    
    if view_type == "Month":
        # Monthly calendar view
        today = datetime.now()
        selected_month = st.date_input(
            "Select Month",
            value=today,
            format="YYYY-MM"
        ).replace(day=1)
        
        # Generate calendar data
        cal = calendar.monthcalendar(selected_month.year, selected_month.month)
        month_name = calendar.month_name[selected_month.month]
        
        st.markdown(f"### {month_name} {selected_month.year}")
        
        # Create calendar grid
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        
        # Display day headers
        cols = st.columns(7)
        for i, day in enumerate(days):
            cols[i].write(f"**{day}**")
        
        # Display calendar days with maintenance info
        for week in cal:
            cols = st.columns(7)
            for i, day in enumerate(week):
                if day == 0:
                    cols[i].write("")
                else:
                    # Generate sample maintenance data for day
                    current_date = selected_month.replace(day=day)
                    maintenance_count = np.random.poisson(0.3)  # Average 0.3 maintenances per day
                    
                    if maintenance_count > 0:
                        cols[i].markdown(f"""
                        <div style="background-color: #ffebee; padding: 5px; border-radius: 5px; margin: 2px;">
                            <strong>{day}</strong><br>
                            <small>{maintenance_count} scheduled</small>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        cols[i].markdown(f"""
                        <div style="padding: 5px; margin: 2px;">
                            {day}
                        </div>
                        """, unsafe_allow_html=True)
    
    elif view_type == "Week":
        # Weekly view
        selected_date = st.date_input("Select Week Start", value=datetime.now())
        
        # Calculate week dates
        week_start = selected_date - timedelta(days=selected_date.weekday())
        week_dates = [week_start + timedelta(days=i) for i in range(7)]
        
        # Create weekly schedule
        schedule_data = []
        for date in week_dates:
            daily_maintenance = np.random.randint(0, 4)
            for i in range(daily_maintenance):
                engine_id = f"ENG_{np.random.randint(1, 151):03d}"
                start_time = np.random.randint(6, 18)
                duration = np.random.randint(2, 8)
                
                schedule_data.append({
                    'Date': date.strftime('%Y-%m-%d'),
                    'Day': date.strftime('%a'),
                    'Engine': engine_id,
                    'Start': f"{start_time:02d}:00",
                    'Duration': f"{duration}h",
                    'Type': np.random.choice(['Preventive', 'Inspection', 'Repair'])
                })
        
        if schedule_data:
            schedule_df = pd.DataFrame(schedule_data)
            
            # Group by day
            for day in ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']:
                day_data = schedule_df[schedule_df['Day'] == day]
                if not day_data.empty:
                    st.markdown(f"**{day} - {day_data.iloc[0]['Date']}**")
                    for _, row in day_data.iterrows():
                        st.write(f"  • {row['Start']} - {row['Engine']} ({row['Type']}) - {row['Duration']}")
                else:
                    date_str = next(d.strftime('%Y-%m-%d') for d in week_dates 
                                  if d.strftime('%a') == day)
                    st.markdown(f"**{day} - {date_str}**")
                    st.write("  No maintenance scheduled")

def render_scheduling_metrics(dashboard_data):
    """Render scheduling performance metrics"""
    st.subheader("Scheduling Performance Metrics")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Schedule adherence over time
        dates = pd.date_range(start=datetime.now()-timedelta(days=30), 
                             end=datetime.now(), freq='D')
        adherence = [0.85 + np.random.normal(0, 0.05) for _ in dates]
        adherence = [max(0.7, min(1.0, x)) for x in adherence]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=dates,
            y=adherence,
            mode='lines+markers',
            name='Schedule Adherence',
            line=dict(color='blue', width=2)
        ))
        
        fig.add_hline(y=0.9, line_dash="dash", line_color="green", 
                     annotation_text="Target: 90%")
        
        fig.update_layout(
            title="Schedule Adherence (30 Days)",
            yaxis_title="Adherence Rate",
            yaxis=dict(range=[0.7, 1.0]),
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Resource utilization efficiency
        efficiency_metrics = {
            'Bay Utilization': 0.82,
            'Team Efficiency': 0.88,
            'Equipment Usage': 0.75,
            'Schedule Optimization': 0.91
        }
        
        fig = go.Figure(data=[go.Bar(
            x=list(efficiency_metrics.values()),
            y=list(efficiency_metrics.keys()),
            orientation='h',
            marker_color=['#28a745' if v >= 0.8 else '#ffc107' if v >= 0.7 else '#dc3545' 
                         for v in efficiency_metrics.values()]
        )])
        
        fig.update_layout(
            title="Resource Efficiency Metrics",
            xaxis_title="Efficiency Score",
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col3:
        # Cost and time savings
        savings_data = {
            'Metric': ['Cost Savings', 'Time Savings', 'Resource Optimization', 'Downtime Reduction'],
            'Value': [15.2, 18.5, 12.3, 22.1],
            'Unit': ['%', '%', '%', '%']
        }
        
        fig = go.Figure(data=[go.Bar(
            x=savings_data['Value'],
            y=savings_data['Metric'],
            orientation='h',
            text=[f"{v}%" for v in savings_data['Value']],
            textposition='auto',
            marker_color='green'
        )])
        
        fig.update_layout(
            title="Optimization Impact",
            xaxis_title="Improvement (%)",
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Action buttons
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("🔄 Auto-Optimize Schedule"):
            st.success("Schedule optimization completed - 12% efficiency improvement")
    
    with col2:
        if st.button("📊 Export Schedule"):
            st.success("Maintenance schedule exported to calendar format")
    
    with col3:
        if st.button("📧 Send Notifications"):
            st.info("Maintenance notifications sent to relevant teams")
    
    with col4:
        if st.button("⚙️ Configure Rules"):
            st.info("Scheduling rules configuration opened")


if __name__ == "__main__":
    st.set_page_config(page_title="Maintenance Scheduling", page_icon="🛠️", layout="wide")

dashboard_data = {
    "maintenance_schedule": st.session_state.get("maintenance_schedule", {}),
    "fleet_health": st.session_state.get("fleet", {}),
    "fleet_metrics": st.session_state.get("fleet_metrics", {})
}

render(dashboard_data)