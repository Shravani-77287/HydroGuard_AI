import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
from agents import hydro_brain 

st.set_page_config(page_title="HydroGuard AI: Enterprise", layout="wide")
st.title("💧 HydroGuard AI: Autonomous Water Grid")

# --- 1. SYSTEM MEMORY ---
if 'system_mode' not in st.session_state:
    st.session_state.system_mode = "Normal" 
if 'ai_results' not in st.session_state:
    st.session_state.ai_results = None
    
# NEW: We need a specific ID to save the AI's paused memory
thread_config = {"configurable": {"thread_id": "sim_1"}} 

# --- 2. BUILD THE CITY ---
city_grid = nx.Graph()
city_grid.add_node("Water Tank", color="#3498db", pressure=100)
city_grid.add_node("Valve A", color="#3498db", pressure=95)
city_grid.add_node("Hospital", color="#3498db", pressure=90)
city_grid.add_node("Valve B", color="#3498db", pressure=90)
city_grid.add_node("Neighborhood", color="#3498db", pressure=85)

city_grid.add_edges_from([
    ("Water Tank", "Valve A", {"age": 5}), 
    ("Valve A", "Hospital", {"age": 2}),
    ("Valve A", "Valve B", {"age": 42}), 
    ("Valve B", "Neighborhood", {"age": 12})
])

node_positions = {"Water Tank": (0, 1), "Valve A": (1, 1), "Hospital": (1, 2), "Valve B": (2, 1), "Neighborhood": (3, 1)}
grid_summary = "\n".join([f"{u} to {v} | Age: {d['age']} years" for u, v, d in city_grid.edges(data=True)])

# --- 3. CONTROL PANEL ---
st.sidebar.header("⚙️ System Controls")
burst_location = st.sidebar.selectbox("Select Pipe to Burst:", ["Valve A and Valve B", "Water Tank and Valve A", "Valve B and Neighborhood"])

if st.sidebar.button("💥 Simulate Pipe Burst", type="primary"):
    st.session_state.system_mode = "Emergency"
    with st.spinner("Emergency Agents Routing..."):
        initial_state = {"simulated_location": burst_location, "grid_data": ""}
        # Notice we pass the 'thread_config' here so it saves to memory
        hydro_brain.invoke(initial_state, thread_config)
        # We grab the current state of the memory
        st.session_state.ai_results = hydro_brain.get_state(thread_config).values

st.sidebar.divider()

if st.sidebar.button("🔮 Run AI Predictive Audit"):
    st.session_state.system_mode = "Predictive"
    with st.spinner("Scanning Grid..."):
        initial_state = {"simulated_location": "", "grid_data": grid_summary}
        hydro_brain.invoke(initial_state, thread_config)
        st.session_state.ai_results = hydro_brain.get_state(thread_config).values

st.sidebar.divider()

if st.sidebar.button("🔄 Reset System"):
    st.session_state.system_mode = "Normal"
    st.session_state.ai_results = None
    st.rerun() 

# --- 4. VISUAL DASHBOARD ---
col1, col2 = st.columns([1.5, 1]) 

with col1:
    st.subheader("🗺️ Live Grid Map")
    edge_colors = ["gray"] * len(city_grid.edges()) 
    
    if st.session_state.system_mode == "Emergency":
        if "Valve A" in burst_location: city_grid.nodes["Valve A"]['pressure'] = 20
        if "Valve B" in burst_location: city_grid.nodes["Valve B"]['pressure'] = 15
        for node in city_grid.nodes():
            if node in burst_location: city_grid.nodes[node]['color'] = "#e74c3c"
            
    elif st.session_state.system_mode == "Predictive":
        edge_colors = ["gray", "gray", "orange", "gray"] 
        city_grid.nodes["Valve A"]['color'] = "#f39c12" 
        city_grid.nodes["Valve B"]['color'] = "#f39c12" 

    node_colors = [city_grid.nodes[node]['color'] for node in city_grid.nodes()]
    custom_labels = {node: f"{node}\n({city_grid.nodes[node]['pressure']}%)" for node in city_grid.nodes()}

    fig, ax = plt.subplots(figsize=(8, 4))
    nx.draw(city_grid, pos=node_positions, labels=custom_labels, node_color=node_colors, edge_color=edge_colors, width=3, node_size=3500, font_size=9, font_weight="bold", font_color="white", ax=ax)
    edge_labels = {(u, v): f"{d['age']} yrs" for u, v, d in city_grid.edges(data=True)}
    nx.draw_networkx_edge_labels(city_grid, node_positions, edge_labels=edge_labels, font_color='red')
    st.pyplot(fig)

# --- 5. AI COMMUNICATION LOG & APPROVAL ---
with col2:
    st.subheader("🤖 AI Intelligence Feed")
    res = st.session_state.ai_results
    
    # Check if the AI is currently paused!
    current_state = hydro_brain.get_state(thread_config)
    is_paused = len(current_state.next) > 0 and current_state.next[0] == "dispatch"
    
    if st.session_state.system_mode == "Emergency" and res:
        st.error("🚨 **EMERGENCY RESPONSE PROTOCOL ENGAGED**")
        st.info(f"**🔍 Diagnostic:** {res.get('leak_location', '')}")
        st.warning(f"**🧠 Orchestrator:** {res.get('orchestrator_decision', '')}")
        
        if is_paused:
            st.divider()
            st.warning("⚠️ **AWAITING HUMAN MANAGER APPROVAL** ⚠️")
            st.write("The AI has drafted a solution. Do you approve the Orchestrator's plan to dispatch a crew?")
            
            # The magical "Resume" button!
            if st.button("✅ Approve & Dispatch Crew", type="primary"):
                with st.spinner("Generating Ticket..."):
                    # Passing 'None' tells LangGraph to resume where it left off!
                    hydro_brain.invoke(None, thread_config) 
                    st.session_state.ai_results = hydro_brain.get_state(thread_config).values
                    st.rerun()
        else:
            st.divider()
            st.success(f"**🎫 Official Ticket (APPROVED):**\n\n{res.get('dispatch_ticket', '')}")
            
    elif st.session_state.system_mode == "Predictive" and res:
        st.warning("🔮 **PREDICTIVE MAINTENANCE AUDIT COMPLETE**")
        st.write(f"**🧠 Analyst Agent:** {res.get('predictive_analysis', '')}")
    else:
        st.write("✅ System Normal. Agents are monitoring.")