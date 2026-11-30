import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import os
from agents import hydro_brain # Your existing LangGraph AI

st.set_page_config(page_title="HydroGuard AI: Smart City Digital Twin", layout="wide")

# ==========================================
# 1. PLATFORM MEMORY & DATA LOADER
# ==========================================
if 'system_mode' not in st.session_state:
    st.session_state.system_mode = "Normal" 
if 'ai_results' not in st.session_state:
    st.session_state.ai_results = None
    
thread_config = {"configurable": {"thread_id": "sim_1"}} 

@st.cache_data
def load_water_data():
    file_path = "water_leak_detection_1000_rows.csv"
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        anomalies = df[(df['Leak Status'] == 1) | (df['Burst Status'] == 1)]
        return df, anomalies
    return None, None

df_water, df_water_anomalies = load_water_data()

# ==========================================
# 2. HYDROGUARD DASHBOARD (DIGITAL TWIN)
# ==========================================
st.title("💧 HydroGuard AI: Smart City Digital Twin")
st.markdown("Interactive leak mitigation, NRW financial forecasting, and context-aware AI routing.")

# --- BUILD THE WATER CITY (DIRECTED GRAPH FOR FLOW) ---
city_grid = nx.DiGraph() # Changed to DiGraph to show directional water flow
city_grid.add_node("Water Treatment Plant", color="#3498db", pressure=100)
city_grid.add_node("Zone A (North)", color="#3498db", pressure=95)
city_grid.add_node("City Hospital", color="#3498db", pressure=90)
city_grid.add_node("Zone B (South)", color="#3498db", pressure=90)
city_grid.add_node("Residential District", color="#3498db", pressure=85)

# Edges now represent the exact direction of water flow
city_grid.add_edges_from([
    ("Water Treatment Plant", "Zone A (North)", {"age": 5}), 
    ("Zone A (North)", "City Hospital", {"age": 2}),
    ("Zone A (North)", "Zone B (South)", {"age": 42}), 
    ("Zone B (South)", "Residential District", {"age": 12})
])

node_positions = {"Water Treatment Plant": (0, 1), "Zone A (North)": (1, 1), "City Hospital": (1, 2), "Zone B (South)": (2, 1), "Residential District": (3, 1)}

# --- SIDEBAR: DIGITAL TWIN CONTROLS ---
st.sidebar.header("🎛️ Digital Twin Parameters")

water_cost = st.sidebar.number_input("Water Treatment Cost (₹/Liter):", min_value=0.01, max_value=0.50, value=0.05, step=0.01, key="water_cost")
response_time = st.sidebar.slider("Estimated Crew Response Time (Hours):", min_value=1, max_value=72, value=48, key="response_time")
pipe_material = st.sidebar.selectbox("Pipe Material:", ["Cast Iron", "Ductile Iron", "PVC", "HDPE"], key="pipe_material")
pipe_diameter = st.sidebar.number_input("Pipe Diameter (mm):", value=300, step=50, key="pipe_diameter")
weather = st.sidebar.radio("Current Weather Season:", ["Normal", "Summer Drought", "Monsoon Heavy Rain"], key="weather")

st.sidebar.divider()
st.sidebar.header("⚙️ Event Simulator")

if df_water is not None:
    st.sidebar.success(f"📊 Dataset Connected.")
    anomaly_options = df_water_anomalies.apply(
        lambda row: f"{row['Timestamp']} | {row['Sensor_ID']} | {row['Pressure (bar)']:.2f} Bar | {row['Flow Rate (L/s)']:.1f} L/s", axis=1
    ).tolist()
    
    selected_anomaly = st.sidebar.selectbox("Inject CSV Telemetry Row:", anomaly_options, key="hydro_csv_sel")
    
    if st.sidebar.button("🚀 Trigger AI Scan", type="primary", key="hydro_csv_btn"):
        st.session_state.system_mode = "Emergency"
        parts = selected_anomaly.split(" | ")
        st.session_state.current_timestamp = parts[0]
        st.session_state.burst_loc = parts[1]
        real_pressure = parts[2]
        st.session_state.current_flow_rate = float(parts[3].replace(" L/s", ""))
        
        # INJECTING DIGITAL TWIN CONTEXT INTO THE AI BRAIN
        ai_input_string = f"""
        LOCATION: {st.session_state.burst_loc} 
        TELEMETRY: Pressure dropped to {real_pressure}
        ENVIRONMENTAL CONTEXT: Weather is {weather}.
        INFRASTRUCTURE: {pipe_diameter}mm {pipe_material} pipe.
        LOGISTICS: Crew ETA is {response_time} hours. Treatment cost is ₹{water_cost}/Liter.
        Please adjust your severity assessment and mitigation strategy based on these exact variables.
        """
        
        with st.spinner("AI Swarm analyzing telemetry & environment..."):
            initial_state = {"simulated_location": ai_input_string, "grid_data": ""}
            hydro_brain.invoke(initial_state, thread_config)
            st.session_state.ai_results = hydro_brain.get_state(thread_config).values
else:
    st.sidebar.error("Could not find 'water_leak_detection_1000_rows.csv' in folder.")

st.sidebar.divider()
if st.sidebar.button("🔄 Resolve Incidents & Reset", key="hydro_reset"):
    st.session_state.system_mode = "Normal"
    st.session_state.ai_results = None
    st.rerun() 

# --- TOP KPI DASHBOARD ---
# Dynamic Risk Calculation
risk_level = "Moderate"
if weather == "Summer Drought" or (pipe_material == "Cast Iron" and pipe_diameter >= 400):
    risk_level = "SEVERE"

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
if st.session_state.system_mode == "Emergency":
    kpi1.metric("Grid Status", "CRITICAL", "- Pressure Drop", delta_color="inverse")
    kpi2.metric("Active Leaks", "1", f"+1 Detected ({pipe_material})", delta_color="inverse")
    kpi3.metric("AI Agent Status", "Active Routing", "Swarm Deployed", delta_color="normal")
    kpi4.metric("Calculated Risk Level", risk_level, f"Context: {weather}", delta_color="inverse")
else:
    kpi1.metric("Grid Status", "OPTIMAL", "Stable")
    kpi2.metric("Active Leaks", "0", "All clear")
    kpi3.metric("AI Agent Status", "Monitoring", "Idle")
    kpi4.metric("Calculated Risk Level", "LOW", f"Context: {weather}")
    
st.divider()

# --- 4 CLEAN ENTERPRISE TABS ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Executive & Grid View", 
    "🔬 Diagnostics & ML Accuracy", 
    "💰 Financial Impact",
    "🛠️ Automated Dispatch"
])

# --- TAB 1: EXECUTIVE & GRID MAP ---
with tab1:
    col1, col2 = st.columns([1.5, 1]) 
    
    with col1:
        st.subheader("🗺️ Context-Aware Topology Map")
        edge_colors = ["gray"] * len(city_grid.edges()) 
        
        if st.session_state.system_mode == "Emergency":
            loc = st.session_state.get('burst_loc', '')
            if "S002" in loc or "Zone A" in loc: 
                city_grid.nodes["Zone A (North)"]['color'] = "#e74c3c"
            if "S007" in loc or "Zone B" in loc: 
                city_grid.nodes["Zone B (South)"]['color'] = "#e74c3c"

        node_colors = [city_grid.nodes[node]['color'] for node in city_grid.nodes()]
        
        # Adding explanations to nodes so users know WHY they are there
        node_roles = {
            "Water Treatment Plant": "(Supply Source)",
            "Zone A (North)": "(Primary Hub)",
            "City Hospital": "(Critical Load)",
            "Zone B (South)": "(Secondary Hub)",
            "Residential District": "(Consumer End)"
        }
        custom_labels = {node: f"{node}\n{node_roles.get(node, '')}" for node in city_grid.nodes()}

        fig, ax = plt.subplots(figsize=(8, 4))
        
        # Adding margins so the outer nodes don't get cut off
        ax.margins(0.2)
        
        # Draw the graph with arrows indicating water flow direction
        nx.draw(city_grid, pos=node_positions, labels=custom_labels, node_color=node_colors, 
                edge_color=edge_colors, width=3, node_size=3800, font_size=8, 
                font_weight="bold", font_color="white", arrows=True, arrowstyle='-|>', arrowsize=20, ax=ax)
        
        ax.axis('off') 
        st.pyplot(fig)

    with col2:
        st.subheader("⚙️ AI Data Pipeline")
        res = st.session_state.ai_results
        
        if st.session_state.system_mode == "Emergency" and res:
            st.info(f"**📡 Step 1: Sensor & Context Detection**\n\nAnomaly identified at {st.session_state.get('burst_loc', '')}.\n\n*Applied Context:* {weather}, {pipe_diameter}mm {pipe_material} Pipe.")
            st.markdown("⬇️")
            st.warning(f"**🧠 Step 2: AI Orchestrator Analysis**\n\n{res.get('orchestrator_decision', 'Drafting reroute plan...')}")
            st.markdown("⬇️")
            st.error("**🛑 Step 3: Mitigation Ready**\n\nReview Financial & Dispatch Tabs to authorize action.")
        else:
            st.success("**📡 System Online.**\n\nAI Swarm is silently analyzing CSV telemetry in the background. Awaiting anomalies.")

# --- TAB 2: PRESSURE DIAGNOSTICS & ML ACCURACY ---
with tab2:
    st.subheader("🔬 AI Sensitivity & Digital Twin")
    if df_water is not None:
        ai_threshold = st.slider("Adjust Global AI Sensitivity (Bar):", min_value=0.5, max_value=4.0, value=2.5, step=0.1, key="hydro_slider")
        
        sim_data = df_water.head(50).copy() 
        fig2, ax2 = plt.subplots(figsize=(10, 3))
        ax2.plot(sim_data.index, sim_data['Pressure (bar)'], color="#3498db", linewidth=2, label="Live Pressure")
        ax2.axhline(y=ai_threshold, color="red", linestyle="--", label=f"AI Trigger Point ({ai_threshold} Bar)")
        ax2.fill_between(sim_data.index, sim_data['Pressure (bar)'], ai_threshold, where=(sim_data['Pressure (bar)'] < ai_threshold), color='red', alpha=0.3)
        ax2.set_ylabel("Pressure (Bar)")
        ax2.set_xlabel("Time (Seconds)")
        ax2.legend()
        st.pyplot(fig2)
        
        st.divider()
        
        st.subheader("🎯 Machine Learning Performance Matrix")
        df_water['AI_Prediction'] = df_water['Pressure (bar)'] < ai_threshold
        df_water['Actual_Emergency'] = (df_water['Leak Status'] == 1) | (df_water['Burst Status'] == 1)
        
        tp = len(df_water[(df_water['AI_Prediction'] == True) & (df_water['Actual_Emergency'] == True)])
        tn = len(df_water[(df_water['AI_Prediction'] == False) & (df_water['Actual_Emergency'] == False)])
        fp = len(df_water[(df_water['AI_Prediction'] == True) & (df_water['Actual_Emergency'] == False)])
        fn = len(df_water[(df_water['AI_Prediction'] == False) & (df_water['Actual_Emergency'] == True)])
        
        total_rows = len(df_water)
        accuracy = ((tp + tn) / total_rows) * 100
        
        st.metric(label="🏆 Overall Model Accuracy", value=f"{accuracy:.1f}%")
        st.progress(accuracy / 100)
        
        colA, colB, colC, colD = st.columns(4)
        colA.metric("✅ True Positives", tp)
        colB.metric("✅ True Negatives", tn)
        colC.metric("💸 False Positives", fp)
        colD.metric("🌊 False Negatives", fn)

# --- TAB 3: FINANCIAL IMPACT ---
with tab3:
    st.subheader("💰 Dynamic Financial Impact (NRW)")
    if st.session_state.system_mode == "Emergency" and st.session_state.ai_results:
        real_flow_rate = st.session_state.get('current_flow_rate', 150.0) 
        
        # EXACT LOCALIZED MATH USING DIGITAL TWIN PARAMETERS
        liters_per_minute = real_flow_rate * 60
        cost_per_min = liters_per_minute * water_cost
        projected_cost = cost_per_min * 60 * response_time
        
        st.error(f"⚠️ **ACTIVE LEAK:** Impacted by {weather} conditions.")
        colA, colB = st.columns(2)
        colA.metric("Current Money Wasted", f"₹{cost_per_min:,.2f} / min", delta_color="inverse")
        colB.metric(f"Projected Cost (At SLA: {response_time}hrs)", f"₹{projected_cost:,.2f}", delta_color="inverse")
        
        st.info(f"""
        **🧮 Digital Twin Economics Breakdown:**
        * **Water Lost:** `{real_flow_rate:.1f} L/sec` = **`{liters_per_minute:,.0f} L/min`**.
        * **Local Treatment Cost:** **`₹{water_cost}`** per Liter (Set by Admin).
        * **Total Drain:** `{liters_per_minute:,.0f} L` × `₹{water_cost}` = **`₹{cost_per_min:,.2f} / min`**.
        * **Repair Logistics:** Crew ETA is **{response_time} Hours**. Unmitigated loss will reach **`₹{projected_cost:,.2f}`**.
        """)
    else:
        st.success("✅ Zero active leaks. Financial efficiency is at 100%.")

# --- TAB 4: AUTOMATED DISPATCH ---
with tab4:
    st.subheader("🛠️ Automated AI Dispatch Ticket")
    if st.session_state.system_mode == "Emergency" and st.session_state.ai_results:
        res = st.session_state.ai_results
        current_state = hydro_brain.get_state(thread_config)
        is_paused = len(current_state.next) > 0 and current_state.next[0] == "dispatch"
        
        if is_paused:
            st.warning("⚠️ **AWAITING HUMAN MANAGER APPROVAL**")
            st.write("Review the AI's generated repair ticket. Note how the AI has adjusted tools and warnings based on your Digital Twin parameters (Weather, Pipe Material, etc.)")
            st.markdown(f"> **AI DRAFT:**\n\n {res.get('orchestrator_decision', '')}")
            
            if st.button("✅ Approve AI Ticket & Dispatch Crew", type="primary", use_container_width=True, key="hydro_approve_btn"):
                with st.spinner("Executing..."):
                    hydro_brain.invoke(None, thread_config) 
                    st.session_state.ai_results = hydro_brain.get_state(thread_config).values
                    st.rerun()
        else:
            st.success(f"**🎫 Official Repair Ticket Issued & Dispatched:**\n\n{res.get('dispatch_ticket', 'Crew Dispatched.')}")
    else:
         st.write("System normal. Waiting for incident data.")