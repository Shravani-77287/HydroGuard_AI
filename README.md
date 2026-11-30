# 💧 HydroGuard AI — Smart City Water Grid Orchestrator

HydroGuard AI is a real-time water leak detection and emergency response dashboard built with **Python, Streamlit, LangGraph, Groq LLM, and Machine Learning**. It helps municipal water teams detect underground pipe bursts early, protect hospital water supply, and reduce Non-Revenue Water (NRW) losses.

## Key Features
- **1,000-Row Sensor ML Lab:** Uses **Random Forest / Isolation Forest** on `water_leak_detection_1000_rows.csv` to separate normal flow from hidden pipe leaks.
- **Physics-Aware Leak Sizing:** Calculates water loss (Litres/min) and financial loss (₹/hour) based on pipe width (`100mm–1200mm`), material (`Cast Iron`, `HDPE`, `Ductile Iron`, `PVC`, `Steel`), age, and pressure drop.
- **4-Agent LangGraph Workflow:**
  1. **Sensor Agent:** Detects pressure drops and calculates hourly ₹ losses.
  2. **Diagnostic Agent:** Identifies why the pipe cracked and 24-hour cost exposure.
  3. **Orchestrator Agent:** Plans valve closures and backup routing so the **District Hospital** never loses water.
  4. **Dispatch Agent (Human-in-the-Loop):** Pauses for duty engineer approval before generating a GPS repair job slip.
- **Public Health & Future Budget Planner:** Calculates emergency 10,000L water tankers, drafts English/Telugu citizen boil-water alerts, and models 5-year savings aligned with India's **AMRUT 2.0** (<20% water loss) target.

## How to Run Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt