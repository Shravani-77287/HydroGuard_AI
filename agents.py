import os
import uuid
import math
import logging
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import TypedDict

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, END

# 1. SETUP & API KEY CHECK
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("HydroGuard")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise EnvironmentError(
        "GROQ_API_KEY is missing. Please add GROQ_API_KEY=your_key inside your .env file."
    )

IST = ZoneInfo("Asia/Kolkata")


def current_ist_timestamp() -> str:
    return datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST")


# 2. SHARED DATA BETWEEN DASHBOARD AND AI AGENTS
class WaterGridState(TypedDict, total=False):
    # Pipe & Sensor Inputs
    simulated_location: str
    pipe_type: str
    pipe_width_mm: int
    pipe_age_years: int
    measured_pressure_bar: float
    measured_flow_lpm: float
    dataset_row_ref: str

    # AI Agent Messages
    alert_message: str
    leak_location: str
    orchestrator_decision: str
    dispatch_ticket: str

    # Numbers Shown on Dashboard Cards
    severity_level: str
    calculated_loss_lpm: float
    estimated_nrw_loss_inr: float
    telemetry_timestamp: str

    # Future Pipe Check
    grid_data: str
    predictive_analysis: str


# 3. AI MODEL SETUP
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.2,
    api_key=GROQ_API_KEY,
    max_retries=2,
)


def safe_llm_invoke(prompt: str, fallback: str) -> str:
    try:
        response = llm.invoke(prompt)
        return response.content.strip()
    except Exception as exc:
        logger.error("AI call failed, using backup message: %s", exc)
        return fallback


# 4. EMERGENCY RESPONSE AI AGENTS (WRITTEN IN SIMPLE ENGLISH)
def sensor_agent(state: WaterGridState) -> WaterGridState:
    location = state.get("simulated_location", "Valve A and Valve B")
    pipe_type = state.get("pipe_type", "Cast Iron")
    pipe_width_mm = int(state.get("pipe_width_mm", 600))
    pipe_age = int(state.get("pipe_age_years", 25))
    current_pressure = float(state.get("measured_pressure_bar", 2.2))
    measured_flow = float(state.get("measured_flow_lpm", 780.0))
    row_ref = state.get("dataset_row_ref", "Live Sensor")
    timestamp = current_ist_timestamp()

    normal_pressure = 4.8
    pressure_drop = round(max(0.4, normal_pressure - current_pressure), 2)

    # Wider pipes lose much more water when they break
    width_factor = (pipe_width_mm / 300.0) ** 1.4
    flow_loss_lpm = round(max(measured_flow * 0.45, 180.0 * width_factor * math.sqrt(pressure_drop)), 1)

    # Cost of wasted treated water (~₹0.085 per litre)
    hourly_loss_inr = round(flow_loss_lpm * 60 * 0.085, 2)
    severity = "URGENT" if (pressure_drop >= 2.0 or pipe_width_mm >= 500) else "HIGH"

    alert = (
        f"[{severity} ALERT | {timestamp} | {row_ref}] "
        f"Water pressure suddenly dropped by {pressure_drop} Bar (now {current_pressure} Bar instead of {normal_pressure} Bar) "
        f"in the {pipe_width_mm}mm {pipe_type} pipe ({pipe_age} years old) near {location}. "
        f"About {flow_loss_lpm:,.0f} litres of water is leaking every minute, costing ₹{hourly_loss_inr:,.0f} per hour."
    )

    return {
        "alert_message": alert,
        "severity_level": severity,
        "calculated_loss_lpm": flow_loss_lpm,
        "estimated_nrw_loss_inr": hourly_loss_inr,
        "telemetry_timestamp": timestamp,
    }


def diagnostic_agent(state: WaterGridState) -> WaterGridState:
    alert = state.get("alert_message", "")
    location = state.get("simulated_location", "Valve A and Valve B")
    pipe_type = state.get("pipe_type", "Cast Iron")
    pipe_width_mm = state.get("pipe_width_mm", 600)
    pipe_age = state.get("pipe_age_years", 25)
    hourly_loss = state.get("estimated_nrw_loss_inr", 3500.0)

    prompt = (
        f"You are a helpful water supply engineer explaining a pipe leak to a city officer in very simple, everyday English. Avoid complex technical words.\n"
        f"Alert: '{alert}'\n"
        f"Pipe details: {pipe_width_mm}mm {pipe_type} pipe, {pipe_age} years old.\n"
        f"Write 2 short, easy-to-read sentences: (1) tell where the pipe broke and why a {pipe_age}-year-old {pipe_type} pipe usually cracks, "
        f"and (2) tell how much money (in ₹) will be wasted in 24 hours if not fixed."
    )
    fallback = (
        f"The leak is in the {pipe_age}-year-old {pipe_width_mm}mm {pipe_type} pipe at {location}, "
        f"which likely cracked due to old age and high water pressure. "
        f"If we do not stop this leak today, the city will lose ₹{hourly_loss * 24:,.0f} worth of clean water in 24 hours."
    )

    diagnosis = safe_llm_invoke(prompt, fallback)
    return {"leak_location": diagnosis}


def orchestrator_agent(state: WaterGridState) -> WaterGridState:
    leak_info = state.get("leak_location", "")
    pipe_width_mm = state.get("pipe_width_mm", 600)
    pipe_type = state.get("pipe_type", "Cast Iron")

    prompt = (
        f"You are a city water control room assistant. Explain in 2 very simple, clear sentences how to stop the leak without cutting water to the District Hospital.\n"
        f"Problem: '{leak_info}'\n"
        f"Important rule: Valve A supplies water to the District Hospital, so hospital water must stay ON. "
        f"Tell the operator to close Valve B slowly (so the {pipe_width_mm}mm {pipe_type} pipe does not burst from sudden pressure) and send water through the East Ring backup pipe."
    )
    fallback = (
        f"Close Valve B slowly in small steps so sudden pressure does not damage the {pipe_width_mm}mm {pipe_type} pipe, "
        f"while keeping Valve A open so the District Hospital never loses water. "
        f"Send water to nearby homes through the East Ring backup pipe until repairs finish."
    )

    decision = safe_llm_invoke(prompt, fallback)
    return {"orchestrator_decision": decision}


def dispatch_agent(state: WaterGridState) -> WaterGridState:
    decision = state.get("orchestrator_decision", "")
    location = state.get("simulated_location", "Valve A and Valve B")
    pipe_type = state.get("pipe_type", "Cast Iron")
    pipe_width_mm = state.get("pipe_width_mm", 600)
    severity = state.get("severity_level", "URGENT")
    hourly_loss = state.get("estimated_nrw_loss_inr", 3500.0)
    timestamp = state.get("telemetry_timestamp", current_ist_timestamp())
    ticket_id = f"JOB-{uuid.uuid4().hex[:5].upper()}"
    reach_mins = 20 if severity == "URGENT" else 45

    prompt = (
        f"Write a short, 4-line repair job slip in simple, clear English for a field plumbing team:\n"
        f"- Job ID: {ticket_id} | Time: {timestamp} | Priority: {severity} (Reach within {reach_mins} mins)\n"
        f"- Pipe: {pipe_width_mm}mm {pipe_type} at {location} | Saving: ₹{hourly_loss:,.0f}/hr\n"
        f"- Steps: '{decision}'\n"
        f"Include GPS location (Hyderabad) and the exact repair clamp/tools needed for a {pipe_width_mm}mm {pipe_type} pipe."
    )
    fallback = (
        f"REPAIR JOB #{ticket_id} | {severity} (Reach in {reach_mins} mins) | {timestamp}\n"
        f"WHERE TO GO: {location} (GPS: 17.4486° N, 78.3908° E)\n"
        f"WHAT TO DO: {decision}\n"
        f"TOOLS NEEDED: {pipe_width_mm}mm {pipe_type} Repair Clamp & Water Pump | Stops ₹{hourly_loss:,.0f}/hr loss."
    )

    ticket = safe_llm_invoke(prompt, fallback)
    return {"dispatch_ticket": ticket}


# 5. FUTURE PIPE CHECK AI AGENT
def predictive_agent(state: WaterGridState) -> WaterGridState:
    grid_data = state.get("grid_data", "")
    prompt = (
        f"You are advising a city commissioner in simple, everyday English. Avoid jargon.\n"
        f"City Pipe List:\n{grid_data}\n\n"
        f"In 3 short sentences: (1) point out which pipe is oldest and most likely to burst soon, "
        f"(2) explain how much money (in ₹) a burst could waste, and (3) suggest replacing or lining that pipe early."
    )
    fallback = (
        "The 31-year-old 600mm Cast Iron pipe between Valve A and Valve B is the weakest link and has a very high chance of bursting this month. "
        "If it breaks suddenly, the city could lose over ₹2.10 Lakhs in wasted water and road digging costs. "
        "We recommend repairing and strengthening this pipe section this week before an emergency happens."
    )

    analysis = safe_llm_invoke(prompt, fallback)
    return {"predictive_analysis": analysis}


# 6. WORKFLOW SETUP (PAUSES FOR HUMAN APPROVAL BEFORE SENDING CREW)
workflow = StateGraph(WaterGridState)
workflow.add_node("sensor", sensor_agent)
workflow.add_node("diagnostic", diagnostic_agent)
workflow.add_node("orchestrator", orchestrator_agent)
workflow.add_node("dispatch", dispatch_agent)
workflow.add_node("predictive", predictive_agent)

workflow.add_edge("sensor", "diagnostic")
workflow.add_edge("diagnostic", "orchestrator")
workflow.add_edge("orchestrator", "dispatch")
workflow.add_edge("dispatch", END)
workflow.add_edge("predictive", END)


def route_start(state: WaterGridState) -> str:
    if state.get("grid_data"):
        return "predictive"
    return "sensor"


workflow.set_conditional_entry_point(route_start)

memory = MemorySaver()
hydro_brain = workflow.compile(
    checkpointer=memory,
    interrupt_before=["dispatch"],
)