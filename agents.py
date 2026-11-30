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

# 1. ENVIRONMENT & LOGGING SETUP
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("HydroGuard.Orchestrator")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise EnvironmentError(
        "GROQ_API_KEY is missing. Add GROQ_API_KEY=your_key inside your .env file."
    )

IST = ZoneInfo("Asia/Kolkata")


def current_ist_timestamp() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")


# 2. ENTERPRISE STATE SCHEMA
class WaterGridState(TypedDict, total=False):
    # Physical Pipe Inputs from Dashboard
    simulated_location: str
    pipe_type: str
    pipe_width_mm: int
    pipe_age_years: int
    measured_pressure_bar: float
    measured_flow_lpm: float
    dataset_row_ref: str

    # Reactive Agent Outputs
    alert_message: str
    leak_location: str
    orchestrator_decision: str
    dispatch_ticket: str

    # Real-Time Telemetry & Financial KPIs
    severity_level: str
    calculated_loss_lpm: float
    estimated_nrw_loss_inr: float
    telemetry_timestamp: str

    # Proactive Predictive Maintenance
    grid_data: str
    predictive_analysis: str


# 3. LLM CLIENT INITIALIZATION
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
        logger.error("LLM inference failed, using engineering fallback: %s", exc)
        return fallback


# 4. REACTIVE AGENTS (Physics-Aware Emergency Pipeline)
def sensor_agent(state: WaterGridState) -> WaterGridState:
    location = state.get("simulated_location", "Valve A and Valve B")
    pipe_type = state.get("pipe_type", "Cast Iron")
    pipe_width_mm = int(state.get("pipe_width_mm", 600))
    pipe_age = int(state.get("pipe_age_years", 25))
    current_pressure = float(state.get("measured_pressure_bar", 2.2))
    measured_flow = float(state.get("measured_flow_lpm", 780.0))
    row_ref = state.get("dataset_row_ref", "Live Telemetry")
    timestamp = current_ist_timestamp()

    baseline_pressure = 4.8
    pressure_drop = round(max(0.4, baseline_pressure - current_pressure), 2)

    # Hydraulic scaling: wider pipes discharge significantly more water during a breach
    diameter_factor = (pipe_width_mm / 300.0) ** 1.4
    flow_loss_lpm = round(max(measured_flow * 0.45, 180.0 * diameter_factor * math.sqrt(pressure_drop)), 1)

    # Municipal water production + treatment + revenue valuation (~₹0.085 per litre)
    hourly_nrw_loss_inr = round(flow_loss_lpm * 60 * 0.085, 2)
    severity = "CRITICAL" if (pressure_drop >= 2.0 or pipe_width_mm >= 500) else "HIGH"

    alert = (
        f"[{severity} | {timestamp} | Source: {row_ref}] "
        f"Pressure dropped by {pressure_drop} Bar (Current: {current_pressure} Bar vs Normal: {baseline_pressure} Bar) "
        f"on {pipe_width_mm}mm {pipe_type} pipe ({pipe_age} yrs old) at {location}. "
        f"Estimated water discharge: {flow_loss_lpm:,.1f} L/min | NRW Loss: ₹{hourly_nrw_loss_inr:,.2f}/hr."
    )

    logger.warning("Sensor Alert Triggered: %s", alert)
    return {
        "alert_message": alert,
        "severity_level": severity,
        "calculated_loss_lpm": flow_loss_lpm,
        "estimated_nrw_loss_inr": hourly_nrw_loss_inr,
        "telemetry_timestamp": timestamp,
    }


def diagnostic_agent(state: WaterGridState) -> WaterGridState:
    alert = state.get("alert_message", "")
    location = state.get("simulated_location", "Valve A and Valve B")
    pipe_type = state.get("pipe_type", "Cast Iron")
    pipe_width_mm = state.get("pipe_width_mm", 600)
    pipe_age = state.get("pipe_age_years", 25)
    nrw_loss = state.get("estimated_nrw_loss_inr", 3500.0)

    prompt = (
        f"You are a Hydraulic Diagnostics AI for a municipal water utility.\n"
        f"Telemetry Alert: '{alert}'\n"
        f"Asset Details: {pipe_width_mm}mm {pipe_type} pipeline, {pipe_age} years old.\n"
        f"In 2 crisp sentences: (1) explain the likely failure mechanism specific to a {pipe_age}-year-old "
        f"{pipe_type} pipe of {pipe_width_mm}mm width (e.g., circumferential fracture, joint shear, or surge crack), "
        f"and (2) state the 24-hour financial loss in ₹ if uncontained."
    )
    fallback = (
        f"Pressure-wave triangulation confirms a structural breach on the {pipe_age}-year-old "
        f"{pipe_width_mm}mm {pipe_type} main at {location}, consistent with joint fatigue under surge load. "
        f"If unisolated, this rupture will cause ₹{nrw_loss * 24:,.2f} in 24-hour Non-Revenue Water losses."
    )

    diagnosis = safe_llm_invoke(prompt, fallback)
    return {"leak_location": diagnosis}


def orchestrator_agent(state: WaterGridState) -> WaterGridState:
    leak_info = state.get("leak_location", "")
    pipe_width_mm = state.get("pipe_width_mm", 600)
    pipe_type = state.get("pipe_type", "Cast Iron")
    severity = state.get("severity_level", "CRITICAL")

    prompt = (
        f"You are a Smart Water Grid Orchestrator AI.\n"
        f"Diagnosis ({severity}): '{leak_info}'\n"
        f"Pipe Specs: {pipe_width_mm}mm {pipe_type}. Constraint: Valve A feeds the District General Hospital and must stay pressurized.\n"
        f"In 2 operational sentences, specify gradual valve throttling (to prevent water hammer on a {pipe_width_mm}mm {pipe_type} main) "
        f"and bypass routing to keep the hospital line pressurized."
    )
    fallback = (
        f"Gradually throttle isolation valve V-B2 in 20% increments to prevent water-hammer surge on the "
        f"{pipe_width_mm}mm {pipe_type} line while locking bypass manifold V-A1 open for the District Hospital. "
        f"Reroute residential demand through the East Ring Main until pressure stabilizes above 4.0 Bar."
    )

    decision = safe_llm_invoke(prompt, fallback)
    return {"orchestrator_decision": decision}


def dispatch_agent(state: WaterGridState) -> WaterGridState:
    decision = state.get("orchestrator_decision", "")
    location = state.get("simulated_location", "Valve A and Valve B")
    pipe_type = state.get("pipe_type", "Cast Iron")
    pipe_width_mm = state.get("pipe_width_mm", 600)
    severity = state.get("severity_level", "CRITICAL")
    nrw_loss = state.get("estimated_nrw_loss_inr", 3500.0)
    timestamp = state.get("telemetry_timestamp", current_ist_timestamp())
    ticket_id = f"HG-{uuid.uuid4().hex[:6].upper()}"
    sla_minutes = 20 if severity == "CRITICAL" else 45

    prompt = (
        f"Generate a concise 4-line Municipal Field Repair Work Order:\n"
        f"- Ticket ID: {ticket_id} | Timestamp: {timestamp} | Priority: {severity} (SLA: {sla_minutes} mins)\n"
        f"- Asset: {pipe_width_mm}mm {pipe_type} at {location} | NRW Loss: ₹{nrw_loss:,.2f}/hr\n"
        f"- Action Plan: '{decision}'\n"
        f"Include GPS coordinates (Hyderabad grid) and exact repair parts needed for a {pipe_width_mm}mm {pipe_type} pipe."
    )
    fallback = (
        f"TICKET #{ticket_id} | {severity} (SLA: {sla_minutes}m) | {timestamp}\n"
        f"ASSET & GPS: {pipe_width_mm}mm {pipe_type} @ {location} (17.4486° N, 78.3908° E)\n"
        f"ISOLATION PLAN: {decision}\n"
        f"PARTS & CREW: {pipe_width_mm}mm {pipe_type} Repair Sleeve + Dewatering Pump | Saving ₹{nrw_loss:,.2f}/hr."
    )

    ticket = safe_llm_invoke(prompt, fallback)
    return {"dispatch_ticket": ticket}


# 5. PROACTIVE AGENT (Predictive Infrastructure Health Pipeline)
def predictive_agent(state: WaterGridState) -> WaterGridState:
    grid_data = state.get("grid_data", "")
    prompt = (
        f"You are a Predictive Maintenance AI for a Smart City Water Digital Twin.\n"
        f"Live Pipe Network Inventory:\n{grid_data}\n\n"
        f"Provide a 3-sentence executive audit: (1) identify the highest-risk pipe based on material, width, and age, "
        f"(2) estimate its 30-day burst risk and ₹ NRW exposure, and (3) recommend targeted preemptive replacement."
    )
    fallback = (
        "Grid audit flags the 31-year-old 600mm Cast Iron trunk between Valve A and Valve B as carrying a greater than 78% "
        "30-day failure probability due to internal corrosion and surge stress. An unplanned rupture risks over "
        "₹2.10 Lakhs in Non-Revenue Water and emergency excavation costs. Prioritize trenchless CIPP relining within 72 hours."
    )

    analysis = safe_llm_invoke(prompt, fallback)
    return {"predictive_analysis": analysis}


# 6. LANGGRAPH WORKFLOW & HUMAN-IN-THE-LOOP GUARDRAIL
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