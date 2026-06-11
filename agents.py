import os
import time
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver

# 1. Plug in your Free Gemini Key
os.environ["GOOGLE_API_KEY"] = "AQ.Ab8RN6IOH8NEueyULC9XbaGwQY1cen1Cy-qfW16JA1ocpTijvw" 
# 2. THE ENTERPRISE CLIPBOARD
class WaterGridState(TypedDict):
    # Reactive Variables (For pipe bursts)
    simulated_location: str 
    alert_message: str
    leak_location: str
    orchestrator_decision: str
    dispatch_ticket: str
    
    # Proactive Variables (For Predictive Maintenance)
    grid_data: str
    predictive_analysis: str

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# --- REACTIVE AGENTS (Emergency Response) ---
def sensor_agent(state: WaterGridState):
    location = state.get("simulated_location", "Valve A and Valve B") 
    return {"alert_message": f"Massive pressure drop detected between {location}!"}

def diagnostic_agent(state: WaterGridState):
    prompt = f"Read this alert: '{state.get('alert_message')}'. Tell me in one sentence where the leak is."
    response = llm.invoke(prompt)
    time.sleep(2)
    return {"leak_location": response.content}

def orchestrator_agent(state: WaterGridState):
    prompt = f"A leak is here: '{state.get('leak_location')}'. Valve A connects to the Hospital. State how to isolate the leak while keeping hospital water flowing. Keep it to two sentences."
    response = llm.invoke(prompt)
    time.sleep(2)
    return {"orchestrator_decision": response.content}

def dispatch_agent(state: WaterGridState):
    prompt = f"Based on this: '{state.get('orchestrator_decision')}', write a 3-line repair ticket with GPS coordinates."
    response = llm.invoke(prompt)
    time.sleep(2)
    return {"dispatch_ticket": response.content}

# --- PROACTIVE AGENT (New Predictive Feature!) ---
def predictive_agent(state: WaterGridState):
    print("🔮 Predictive Agent: 'Analyzing grid degradation...'")
    prompt = f"""
    You are a Predictive Maintenance AI. 
    Here is the live data for a city water grid (Format: Node A to Node B | Pipe Age):
    {state.get('grid_data')}
    
    Identify the oldest pipe. Write a 2-sentence warning explaining that it is at high risk of bursting soon and recommend preemptive replacement.
    """
    response = llm.invoke(prompt)
    time.sleep(2)
    return {"predictive_analysis": response.content}

# --- BUILD THE TWO WORKFLOWS ---
workflow = StateGraph(WaterGridState)

# Add all agents
workflow.add_node("sensor", sensor_agent)
workflow.add_node("diagnostic", diagnostic_agent)
workflow.add_node("orchestrator", orchestrator_agent)
workflow.add_node("dispatch", dispatch_agent)
workflow.add_node("predictive", predictive_agent) # Add the new agent

# Route 1: Emergency Pipeline
workflow.add_edge("sensor", "diagnostic")
workflow.add_edge("diagnostic", "orchestrator")
workflow.add_edge("orchestrator", "dispatch")
workflow.add_edge("dispatch", END)


# Route 2: Predictive Pipeline
workflow.add_edge("predictive", END)

# We use conditional entry so the dashboard can trigger either an Emergency OR an Audit
def route_start(state: WaterGridState):
    if state.get("grid_data"): return "predictive"
    return "sensor"

workflow.set_conditional_entry_point(route_start)
memory = MemorySaver()
hydro_brain = workflow.compile(
    checkpointer=memory,
    interrupt_before=["dispatch"] # THE SAFETY GUARDRAIL
)

