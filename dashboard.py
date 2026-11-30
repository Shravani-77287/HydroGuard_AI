import os
import uuid
from datetime import datetime
from zoneinfo import ZoneInfo

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agents import hydro_brain

try:
    from sklearn.ensemble import IsolationForest
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

# ==============================================================================
# 1. PAGE CONFIG & HIGH-CONTRAST COMMAND CENTER STYLING
# ==============================================================================
st.set_page_config(
    page_title="HydroGuard AI | Smart Water Grid Command Center",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Force Crisp Light Workspace & Guaranteed Dark Text */
    [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #EEF2F6 !important;
        color: #0F172A !important;
    }
    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4,
    [data-testid="stMain"] p,
    [data-testid="stMain"] li,
    [data-testid="stMain"] label,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"],
    [data-testid="stMain"] [data-testid="stMetricValue"],
    [data-testid="stMain"] [data-testid="stExpander"] summary {
        color: #0F172A !important;
    }
    [data-testid="stMain"] [data-testid="stCaptionContainer"],
    [data-testid="stMain"] [data-testid="stMetricLabel"] {
        color: #475569 !important;
    }

    /* Styled Tab Bar */
    div[data-baseweb="tab-list"] {
        background-color: #FFFFFF;
        padding: 6px 10px;
        border-radius: 12px;
        border: 1px solid #CBD5E1;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        gap: 6px;
    }
    button[data-baseweb="tab"] {
        border-radius: 8px !important;
        padding: 8px 14px !important;
    }
    button[data-baseweb="tab"] p {
        color: #475569 !important;
        font-weight: 600 !important;
        font-size: 0.90rem !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #EFF6FF !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] p {
        color: #1D4ED8 !important;
    }

    /* Alert & Info Boxes */
    [data-testid="stMain"] [data-testid="stAlert"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 12px !important;
    }
    [data-testid="stMain"] [data-testid="stAlert"] p,
    [data-testid="stMain"] [data-testid="stAlert"] span {
        color: #0F172A !important;
    }

    /* Primary Buttons */
    button[kind="primary"] {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
        border: none !important;
        border-radius: 8px !important;
        box-shadow: 0 4px 10px rgba(37, 99, 235, 0.25) !important;
    }
    button[kind="primary"] p {
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }

    /* Dark Command Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B1120 0%, #111827 100%) !important;
        border-right: 1px solid #1E293B;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #F8FAFC !important;
    }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #94A3B8 !important;
    }
    [data-testid="stSidebar"] [data-testid="stAlert"] {
        background-color: #1E293B !important;
        border: 1px solid #334155 !important;
    }
    [data-testid="stSidebar"] [data-testid="stAlert"] p {
        color: #F8FAFC !important;
    }

    /* Pulsing Live Beacon Animation */
    @keyframes pulse-dot {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
        70% { transform: scale(1); box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }
    @keyframes pulse-red {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.8); }
        70% { transform: scale(1); box-shadow: 0 0 0 8px rgba(239, 68, 68, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
    }
    .dot-green {
        display: inline-block; width: 10px; height: 10px; border-radius: 50%;
        background: #10B981; margin-right: 7px; animation: pulse-dot 2s infinite;
    }
    .dot-red {
        display: inline-block; width: 10px; height: 10px; border-radius: 50%;
        background: #EF4444; margin-right: 7px; animation: pulse-red 1.4s infinite;
    }

    /* Executive Hero Banner */
    .hero-banner {
        background: linear-gradient(125deg, #0B1120 0%, #1E293B 55%, #1E3A8A 100%);
        padding: 22px 28px;
        border-radius: 16px;
        margin-bottom: 18px;
        border: 1px solid #334155;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.16);
    }
    .hero-banner, .hero-banner * {
        color: #FFFFFF !important;
    }
    .hero-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
    }
    .hero-title {
        font-size: 1.60rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .hero-badge-live {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid #475569;
        padding: 6px 14px;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #CBD5E1 !important;
        margin-top: 6px;
    }
    .pill-row {
        margin-top: 14px;
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .pill {
        background: rgba(255, 255, 255, 0.10);
        border: 1px solid rgba(255, 255, 255, 0.20);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 500;
    }

    /* KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border-radius: 14px;
        padding: 16px 20px;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #2563EB;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
        height: 100%;
    }
    .kpi-card.crit { border-top-color: #DC2626; background: #FFFBFB; }
    .kpi-card.warn { border-top-color: #D97706; background: #FFFDF7; }
    .kpi-card.safe { border-top-color: #059669; }
    .kpi-title {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B !important;
    }
    .kpi-num {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0F172A !important;
        margin: 6px 0 4px 0;
    }
    .kpi-foot {
        font-size: 0.80rem;
        color: #475569 !important;
    }

    /* Custom AI Agent Cards */
    .agent-card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-left: 5px solid #2563EB;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 12px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .agent-card.sensor { border-left-color: #DC2626; }
    .agent-card.diag { border-left-color: #D97706; }
    .agent-card.orch { border-left-color: #059669; }
    .agent-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 6px;
    }
    .agent-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 6px;
        background: #F1F5F9;
        color: #334155 !important;
    }
    .agent-title {
        font-weight: 700;
        font-size: 0.92rem;
        color: #0F172A !important;
    }
    .agent-body {
        font-size: 0.88rem;
        line-height: 1.5;
        color: #1E293B !important;
    }

    /* Section Panel Container */
    .panel-header {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0F172A !important;
        margin-bottom: 8px;
        padding-bottom: 6px;
        border-bottom: 2px solid #E2E8F0;
    }

    /* 4-Stage Stepper */
    .step-box {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 10px;
        padding: 10px 12px;
        text-align: center;
        font-size: 0.82rem;
        font-weight: 600;
        color: #64748B !important;
    }
    .step-active {
        background: #EFF6FF;
        border: 1.5px solid #2563EB;
        color: #1D4ED8 !important;
        box-shadow: 0 2px 8px rgba(37, 99, 235, 0.12);
    }
    .step-done {
        background: #ECFDF5;
        border: 1.5px solid #10B981;
        color: #047857 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

IST = ZoneInfo("Asia/Kolkata")


def now_ist() -> str:
    return datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST")


# ==============================================================================
# 2. SESSION STATE INITIALIZATION
# ==============================================================================
defaults = {
    "thread_id": f"grid-{uuid.uuid4().hex[:8]}",
    "incident_state": None,
    "awaiting_approval": False,
    "active_segment": "Valve A and Valve B (Hospital Trunk)",
    "predictive_result": None,
    "dispatch_history": [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ==============================================================================
# 3. HYDRAULIC NETWORK METADATA & VISUAL CHARTS
# ==============================================================================
PIPE_SEGMENTS = {
    "Valve A and Valve B (Hospital Trunk)": {
        "nodes": ("Valve A", "Valve B"),
        "dma": "DMA-01 Central Medical Zone",
        "households": 4200,
        "pipe_spec": "600mm Cast Iron | 31 yrs old",
        "hospital_risk": "High (Adjacent to District General Hospital)",
    },
    "Main Reservoir to Valve A (Primary Feeder)": {
        "nodes": ("Main Reservoir", "Valve A"),
        "dma": "DMA-00 Bulk Transmission",
        "households": 11500,
        "pipe_spec": "900mm Prestressed Concrete | 28 yrs old",
        "hospital_risk": "Critical (Primary Hospital Source)",
    },
    "Valve B to Madhapur Sector 4": {
        "nodes": ("Valve B", "Madhapur Sector 4"),
        "dma": "DMA-02 West Residential",
        "households": 6800,
        "pipe_spec": "450mm Ductile Iron | 19 yrs old",
        "hospital_risk": "Low (Isolated via Valve B)",
    },
    "East Ring Main to Gachibowli Hub": {
        "nodes": ("East Ring Main", "Gachibowli Hub"),
        "dma": "DMA-03 IT Corridor & Commercial",
        "households": 5400,
        "pipe_spec": "500mm Steel | 14 yrs old",
        "hospital_risk": "Low (Independent Ring Feed)",
    },
}


def build_scada_gauges(is_burst: bool, is_isolated: bool) -> go.Figure:
    pressure_val = 2.2 if (is_burst and not is_isolated) else (4.35 if is_isolated else 4.8)
    flow_surge_val = 840 if (is_burst and not is_isolated) else (340 if is_isolated else 310)
    hospital_val = 4.15 if is_burst else 4.25

    fig = go.Figure()

    fig.add_trace(
        go.Indicator(
            mode="gauge+number+delta",
            value=pressure_val,
            delta={"reference": 4.8, "valueformat": ".2f"},
            title={"text": "Trunk Pressure (Bar)", "font": {"size": 13, "color": "#0F172A"}},
            number={"font": {"size": 24, "color": "#0F172A"}, "suffix": " Bar"},
            domain={"x": [0.0, 0.30], "y": [0, 1]},
            gauge={
                "axis": {"range": [0, 6], "tickcolor": "#475569"},
                "bar": {"color": "#DC2626" if pressure_val < 3.0 else "#2563EB"},
                "steps": [
                    {"range": [0, 2.5], "color": "#FEE2E2"},
                    {"range": [2.5, 4.0], "color": "#FEF3C7"},
                    {"range": [4.0, 6.0], "color": "#DCFCE7"},
                ],
            },
        )
    )

    fig.add_trace(
        go.Indicator(
            mode="gauge+number+delta",
            value=flow_surge_val,
            delta={"reference": 310, "increasing": {"color": "#DC2626"}, "decreasing": {"color": "#059669"}},
            title={"text": "Grid Flow Rate (L/min)", "font": {"size": 13, "color": "#0F172A"}},
            number={"font": {"size": 24, "color": "#0F172A"}},
            domain={"x": [0.35, 0.65], "y": [0, 1]},
            gauge={
                "axis": {"range": [0, 1000], "tickcolor": "#475569"},
                "bar": {"color": "#DC2626" if flow_surge_val > 600 else "#0284C7"},
                "steps": [
                    {"range": [0, 450], "color": "#E0F2FE"},
                    {"range": [450, 700], "color": "#FEF3C7"},
                    {"range": [700, 1000], "color": "#FEE2E2"},
                ],
            },
        )
    )

    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=hospital_val,
            title={"text": "Hospital Feed (Bar)", "font": {"size": 13, "color": "#0F172A"}},
            number={"font": {"size": 24, "color": "#059669"}, "suffix": " Bar"},
            domain={"x": [0.70, 1.0], "y": [0, 1]},
            gauge={
                "axis": {"range": [0, 6], "tickcolor": "#475569"},
                "bar": {"color": "#059669"},
                "steps": [
                    {"range": [0, 3.5], "color": "#FEE2E2"},
                    {"range": [3.5, 6.0], "color": "#DCFCE7"},
                ],
            },
        )
    )

    fig.update_layout(
        height=185,
        margin=dict(l=15, r=15, t=30, b=10),
        paper_bgcolor="#FFFFFF",
    )
    return fig


def build_digital_twin_map(breached_segment: str | None = None, isolated: bool = False) -> go.Figure:
    nodes = {
        "Main Reservoir": {"pos": (0.0, 2.2), "role": "Treated Water Source", "p": "5.2 Bar"},
        "Valve A": {"pos": (2.0, 3.0), "role": "Hospital Priority Junction", "p": "4.8 Bar"},
        "District Hospital": {"pos": (4.0, 3.9), "role": "Critical Facility (24x7)", "p": "4.2 Bar"},
        "Valve B": {"pos": (4.0, 2.0), "role": "Distribution Control Valve", "p": "4.5 Bar"},
        "East Ring Main": {"pos": (2.0, 0.7), "role": "Redundant Bypass Line", "p": "4.6 Bar"},
        "Madhapur Sector 4": {"pos": (6.2, 2.5), "role": "Residential DMA-02", "p": "3.9 Bar"},
        "Gachibowli Hub": {"pos": (6.2, 0.7), "role": "Commercial DMA-03", "p": "4.0 Bar"},
    }

    edges = [
        ("Main Reservoir", "Valve A", "28 yrs | Primary Feeder"),
        ("Main Reservoir", "East Ring Main", "12 yrs | Bypass Feeder"),
        ("Valve A", "District Hospital", "8 yrs | Protected Hospital Line"),
        ("Valve A", "Valve B", "31 yrs | Aging Cast Iron Trunk"),
        ("East Ring Main", "Valve B", "10 yrs | Emergency Cross-Connect"),
        ("Valve B", "Madhapur Sector 4", "19 yrs | Distribution Main"),
        ("East Ring Main", "Gachibowli Hub", "14 yrs | Commercial Main"),
    ]

    breached_pair = set(PIPE_SEGMENTS[breached_segment]["nodes"]) if breached_segment else set()
    fig = go.Figure()

    for u, v, spec in edges:
        x0, y0 = nodes[u]["pos"]
        x1, y1 = nodes[v]["pos"]
        is_hit = bool(breached_pair) and ({u, v} == breached_pair)

        if is_hit and not isolated:
            color, width, dash, label = "#DC2626", 7, "dash", "ACTIVE BURST (PRESSURE DROP)"
        elif is_hit and isolated:
            color, width, dash, label = "#D97706", 5, "dot", "ISOLATED (CREW DISPATCHED)"
        elif {u, v} == {"Valve A", "District Hospital"}:
            color, width, dash, label = "#059669", 6, "solid", "PROTECTED HOSPITAL FEED"
        elif is_isolated and {u, v} == {"East Ring Main", "Valve B"}:
            color, width, dash, label = "#2563EB", 5, "solid", "ACTIVE BYPASS REROUTE"
        else:
            color, width, dash, label = "#94A3B8", 3.5, "solid", "NORMAL FLOW"

        fig.add_trace(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(color=color, width=width, dash=dash),
                hoverinfo="text",
                text=f"<b>{u} ↔ {v}</b><br>{spec}<br>Status: {label}",
                showlegend=False,
            )
        )

    nx_x, nx_y, nx_hover, nx_col, nx_size = [], [], [], [], []
    for name, attr in nodes.items():
        x, y = attr["pos"]
        nx_x.append(x)
        nx_y.append(y)
        nx_hover.append(f"<b>{name}</b><br>{attr['role']}<br>Nominal Pressure: {attr['p']}")
        if name == "District Hospital":
            nx_col.append("#059669")
            nx_size.append(28)
        elif name == "Main Reservoir":
            nx_col.append("#1D4ED8")
            nx_size.append(28)
        elif name in breached_pair:
            nx_col.append("#DC2626" if not isolated else "#D97706")
            nx_size.append(24)
        else:
            nx_col.append("#1E293B")
            nx_size.append(20)

    # Outer halo ring for visual depth
    fig.add_trace(
        go.Scatter(
            x=nx_x,
            y=nx_y,
            mode="markers",
            marker=dict(size=[s + 12 for s in nx_size], color=nx_col, opacity=0.18),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    fig.add_trace(
        go.Scatter(
            x=nx_x,
            y=nx_y,
            mode="markers+text",
            text=list(nodes.keys()),
            textposition="top center",
            textfont=dict(size=11.5, color="#0F172A", family="Inter"),
            marker=dict(size=nx_size, color=nx_col, line=dict(width=3, color="#FFFFFF")),
            hoverinfo="text",
            hovertext=nx_hover,
            showlegend=False,
        )
    )

    fig.update_layout(
        height=350,
        margin=dict(l=15, r=15, t=15, b=15),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        xaxis=dict(showgrid=True, gridcolor="#E2E8F0", zeroline=False, showticklabels=False, range=[-0.7, 7.0]),
        yaxis=dict(showgrid=True, gridcolor="#E2E8F0", zeroline=False, showticklabels=False, range=[0.1, 4.5]),
    )
    return fig


def build_pressure_trend_chart(is_burst: bool, is_isolated: bool) -> go.Figure:
    hours = [f"{h:02d}:00" for h in range(0, 24)]
    normal_pressure = [
        4.9, 5.0, 5.1, 5.1, 4.9, 4.6, 4.3, 4.1, 4.2, 4.4, 4.5, 4.6,
        4.6, 4.5, 4.5, 4.6, 4.4, 4.2, 4.1, 4.3, 4.5, 4.7, 4.8, 4.9,
    ]
    live_pressure = list(normal_pressure)
    if is_burst and not is_isolated:
        for i in range(18, 24):
            live_pressure[i] = round(2.1 + (i % 2) * 0.2, 2)
    elif is_isolated:
        live_pressure[18] = 2.2
        live_pressure[19] = 2.4
        for i in range(20, 24):
            live_pressure[i] = 4.35

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=normal_pressure,
            name="Expected Baseline (Bar)",
            line=dict(color="#64748B", width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=live_pressure,
            name="Live SCADA Sensor (Bar)",
            line=dict(color="#DC2626" if (is_burst and not is_isolated) else "#2563EB", width=3),
            fill="tozeroy",
            fillcolor="rgba(220, 38, 38, 0.10)" if (is_burst and not is_isolated) else "rgba(37, 99, 235, 0.10)",
        )
    )
    fig.add_hline(
        y=2.0,
        line_dash="dash",
        line_color="#D97706",
        annotation_text="Backflow Contamination Limit (2.0 Bar)",
        annotation_position="bottom right",
    )
    fig.update_layout(
        height=240,
        margin=dict(l=15, r=15, t=25, b=15),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        yaxis_title="Pressure (Bar)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ==============================================================================
# 4. ML ANOMALY ENGINE (USES water_leak_detection_1000_rows.csv)
# ==============================================================================
@st.cache_data
def load_and_score_sensors(csv_path: str = "water_leak_detection_1000_rows.csv", contamination: float = 0.06) -> pd.DataFrame:
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        rng = np.random.default_rng(42)
        df = pd.DataFrame(
            {
                "Sensor_ID": [f"HYD-S{i:03d}" for i in range(1, 251)],
                "Zone": rng.choice(["DMA-01 Central", "DMA-02 Madhapur", "DMA-03 Gachibowli"], 250),
                "Pressure_Bar": np.round(rng.normal(4.6, 0.45, 250), 2),
                "Flow_Rate_LPM": np.round(rng.normal(320, 40, 250), 1),
                "Acoustic_Noise_dB": np.round(rng.normal(38, 6, 250), 1),
            }
        )
        df.loc[[12, 48, 95, 144, 210], "Pressure_Bar"] = [1.85, 2.05, 1.70, 2.15, 1.90]
        df.loc[[12, 48, 95, 144, 210], "Flow_Rate_LPM"] = [810.0, 760.0, 920.0, 740.0, 860.0]

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) >= 2:
        X = df[num_cols].fillna(df[num_cols].median())
        if HAS_SKLEARN:
            model = IsolationForest(contamination=contamination, random_state=42)
            preds = model.fit_predict(X)
            scores = -model.score_samples(X)
            df["Risk_Score"] = np.round((scores - scores.min()) / (scores.max() - scores.min() + 1e-6) * 100, 1)
            df["AI_Classification"] = np.where(preds == -1, "Leak Anomaly", "Normal")
        else:
            z = np.abs((X - X.mean()) / (X.std() + 1e-6)).max(axis=1)
            df["Risk_Score"] = np.round(np.clip(z * 25, 0, 100), 1)
            df["AI_Classification"] = np.where(z > 2.3, "Leak Anomaly", "Normal")
    else:
        df["Risk_Score"] = 10.0
        df["AI_Classification"] = "Normal"

    return df


def trigger_emergency_pipeline(segment_name: str):
    st.session_state.active_segment = segment_name
    st.session_state.thread_id = f"grid-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    with st.spinner("Executing Sensor → Diagnostic → Orchestrator AI Agents..."):
        res = hydro_brain.invoke({"simulated_location": segment_name}, config=config)
        st.session_state.incident_state = res
        st.session_state.awaiting_approval = True


# ==============================================================================
# 5. SIDEBAR CONTROL CONSOLE
# ==============================================================================
with st.sidebar:
    st.markdown("## 💧 HydroGuard AI")
    st.caption("Smart City Water Digital Twin & Autonomous Grid Orchestrator")
    st.divider()

    st.markdown("### 🚨 Emergency Burst Simulator")
    chosen_segment = st.selectbox(
        "Target Pipeline Segment",
        options=list(PIPE_SEGMENTS.keys()),
        index=list(PIPE_SEGMENTS.keys()).index(st.session_state.active_segment),
    )
    seg_meta = PIPE_SEGMENTS[chosen_segment]
    st.caption(
        f"**Zone:** {seg_meta['dma']}  \n"
        f"**Pipe Spec:** {seg_meta['pipe_spec']}  \n"
        f"**Population Served:** ~{seg_meta['households']:,} homes"
    )

    c_btn1, c_btn2 = st.columns(2)
    with c_btn1:
        if st.button("Simulate Burst", type="primary", use_container_width=True):
            trigger_emergency_pipeline(chosen_segment)
            st.rerun()
    with c_btn2:
        if st.button("Reset Grid", use_container_width=True):
            st.session_state.incident_state = None
            st.session_state.awaiting_approval = False
            st.session_state.thread_id = f"grid-{uuid.uuid4().hex[:8]}"
            st.rerun()

    st.divider()
    st.markdown("### 🛡️ Active Guardrails")
    st.success("Hospital Priority Lock: **ENABLED**")
    st.info("Human Approval Gate: **ENFORCED**")
    st.caption(f"Session ID: `{st.session_state.thread_id}`")


# ==============================================================================
# 6. TOP HERO COMMAND BANNER & 4-STAGE WORKFLOW STEPPER
# ==============================================================================
state = st.session_state.incident_state
is_burst = state is not None
is_isolated = is_burst and not st.session_state.awaiting_approval

beacon_html = (
    '<span class="dot-red"></span>ALERT: ACTIVE BREACH'
    if (is_burst and not is_isolated)
    else '<span class="dot-green"></span>SCADA TELEMETRY ONLINE'
)

st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-top">
            <div class="hero-title">💧 HydroGuard AI — Municipal Water Grid Command Center</div>
            <div class="hero-badge-live">{beacon_html} | {now_ist()}</div>
        </div>
        <div class="hero-sub">Autonomous Leak Isolation, Non-Revenue Water (NRW) Protection & Urban Infrastructure Decision Support</div>
        <div class="pill-row">
            <span class="pill">🏥 District Hospital Feed: Protected (4.2 Bar)</span>
            <span class="pill">🎯 AMRUT 2.0 Benchmark: <20% NRW Loss</span>
            <span class="pill">🤖 Engine: LangGraph Multi-Agent + Isolation Forest ML</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

s1_cls = "step-done" if is_burst else "step-active"
s2_cls = "step-done" if is_burst else "step-box"
s3_cls = "step-active" if st.session_state.awaiting_approval else ("step-done" if is_isolated else "step-box")
s4_cls = "step-done" if is_isolated else "step-box"

st1, st2, st3, st4 = st.columns(4)
st1.markdown(f'<div class="step-box {s1_cls}">① SCADA & ML Anomaly Detection</div>', unsafe_allow_html=True)
st2.markdown(f'<div class="step-box {s2_cls}">② AI Hydraulic Valve Isolation</div>', unsafe_allow_html=True)
st3.markdown(f'<div class="step-box {s3_cls}">③ Duty Engineer Safety Sign-Off</div>', unsafe_allow_html=True)
st4.markdown(f'<div class="step-box {s4_cls}">④ Field Crew & Citizen Dispatch</div>', unsafe_allow_html=True)

st.write("")

# ==============================================================================
# 7. EXECUTIVE KPI CARDS
# ==============================================================================
nrw_hr = state.get("estimated_nrw_loss_inr", 0.0) if state else 0.0
severity = state.get("severity_level", "NOMINAL") if state else "NOMINAL"
affected_homes = PIPE_SEGMENTS[st.session_state.active_segment]["households"] if is_burst else 0

k1, k2, k3, k4 = st.columns(4)
with k1:
    card_cls = "crit" if (is_burst and not is_isolated) else ("warn" if is_isolated else "safe")
    sub_txt = "⚠️ Active pipe rupture detected" if (is_burst and not is_isolated) else ("🛠️ Breached main isolated" if is_isolated else "✅ All 7 network nodes balanced")
    st.markdown(
        f'<div class="kpi-card {card_cls}"><div class="kpi-title">Grid Alert Status</div><div class="kpi-num">{severity}</div><div class="kpi-foot">{sub_txt}</div></div>',
        unsafe_allow_html=True,
    )
with k2:
    p_val = "2.20 Bar" if (is_burst and not is_isolated) else ("4.35 Bar" if is_isolated else "4.80 Bar")
    p_sub = "🔻 Critical drop (Target: 4.8 Bar)" if (is_burst and not is_isolated) else "✅ Operating inside safe 4.0–5.0 Bar"
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-title">Trunk Line Pressure</div><div class="kpi-num">{p_val}</div><div class="kpi-foot">{p_sub}</div></div>',
        unsafe_allow_html=True,
    )
with k3:
    nrw_cls = "crit" if (is_burst and not is_isolated) else "safe"
    nrw_sub = f"24h Exposure: ₹{nrw_hr * 24:,.0f} if uncontained" if (is_burst and not is_isolated) else (f"Saved ₹{nrw_hr * 24:,.0f}/day via isolation" if is_isolated else "₹0 active burst leakage")
    st.markdown(
        f'<div class="kpi-card {nrw_cls}"><div class="kpi-title">NRW Revenue Loss Rate</div><div class="kpi-num">₹{nrw_hr:,.0f}/hr</div><div class="kpi-foot">{nrw_sub}</div></div>',
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f'<div class="kpi-card safe"><div class="kpi-title">Hospital & Citizen Impact</div><div class="kpi-num">100% Safe</div><div class="kpi-foot">Hospital 4.2 Bar | Affected Homes: {affected_homes:,}</div></div>',
        unsafe_allow_html=True,
    )

st.write("")

# ==============================================================================
# 8. FIVE OPERATIONAL WORKSPACES
# ==============================================================================
tab_cmd, tab_ml, tab_citizen, tab_policy, tab_audit = st.tabs(
    [
        "🗺️ Live Digital Twin & AI Command",
        "🤖 ML Anomaly Lab (1,000 Sensors)",
        "🚰 Water Quality & Citizen Alerts",
        "📊 Future Policy & AMRUT 2.0 Planner",
        "📋 Work Orders & Audit Trail",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: LIVE DIGITAL TWIN, SCADA DIAL GAUGES & AI AGENT CARDS
# ------------------------------------------------------------------------------
with tab_cmd:
    st.markdown('<div class="panel-header">Live SCADA Telemetry Gauges</div>', unsafe_allow_html=True)
    st.plotly_chart(build_scada_gauges(is_burst, is_isolated), use_container_width=True)

    col_left, col_right = st.columns([1.15, 1.0], gap="large")

    with col_left:
        st.markdown('<div class="panel-header">Interactive Hydraulic Network Digital Twin</div>', unsafe_allow_html=True)
        active_seg = st.session_state.active_segment if is_burst else None
        st.plotly_chart(build_digital_twin_map(active_seg, is_isolated), use_container_width=True)
        st.caption("🟢 Protected Hospital Line | 🔴 Active Leak | 🟠 Isolated Segment | 🔵 Bypass Reroute")

        st.markdown('<div class="panel-header">24-Hour Pressure Telemetry & Backflow Threshold</div>', unsafe_allow_html=True)
        st.plotly_chart(build_pressure_trend_chart(is_burst, is_isolated), use_container_width=True)

    with col_right:
        st.markdown('<div class="panel-header">Autonomous Multi-Agent Reasoning Chain</div>', unsafe_allow_html=True)
        if not state:
            st.info(
                "**All Pipelines Nominal.** To run a live emergency drill:\n"
                "1. Pick a pipeline segment in the left sidebar and click **Simulate Burst**, OR\n"
                "2. Open **ML Anomaly Lab** and escalate a real anomalous sensor row here."
            )

            dma_df = pd.DataFrame(
                [
                    {"Zone": "DMA-00 Bulk Transmission", "Pressure (Bar)": 5.1, "Health": 94, "Status": "Optimal"},
                    {"Zone": "DMA-01 Central Medical", "Pressure (Bar)": 4.8, "Health": 82, "Status": "Aging Pipe Watch"},
                    {"Zone": "DMA-02 Madhapur West", "Pressure (Bar)": 4.4, "Health": 91, "Status": "Optimal"},
                    {"Zone": "DMA-03 Gachibowli Hub", "Pressure (Bar)": 4.5, "Health": 96, "Status": "Optimal"},
                ]
            )
            st.markdown("**District Metered Area (DMA) Live Scorecard**")
            st.dataframe(
                dma_df,
                column_config={
                    "Health": st.column_config.ProgressColumn("Pipe Health", min_value=0, max_value=100, format="%d%%"),
                },
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.markdown(
                f"""
                <div class="agent-card sensor">
                    <div class="agent-header">
                        <span class="agent-title">1. SCADA Sensor Telemetry Agent</span>
                        <span class="agent-tag">{state.get('severity_level', 'CRITICAL')}</span>
                    </div>
                    <div class="agent-body">{state.get('alert_message', '')}</div>
                </div>
                <div class="agent-card diag">
                    <div class="agent-header">
                        <span class="agent-title">2. Hydraulic Root-Cause Diagnostic Agent</span>
                        <span class="agent-tag">TRIANGULATED</span>
                    </div>
                    <div class="agent-body">{state.get('leak_location', '')}</div>
                </div>
                <div class="agent-card orch">
                    <div class="agent-header">
                        <span class="agent-title">3. Grid Orchestrator & Hospital Protection Agent</span>
                        <span class="agent-tag">BYPASS READY</span>
                    </div>
                    <div class="agent-body">{state.get('orchestrator_decision', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.session_state.awaiting_approval:
                st.warning(
                    "**🛡️ Duty Engineer Sign-Off Required:** Execution is paused before shutting main isolation valves and dispatching field crews."
                )
                if st.button("✅ Approve Valve Isolation & Dispatch Field Crew", type="primary", use_container_width=True):
                    config = {"configurable": {"thread_id": st.session_state.thread_id}}
                    with st.spinner("Issuing GPS Field Work Order..."):
                        final_res = hydro_brain.invoke(None, config=config)
                        st.session_state.incident_state = final_res
                        st.session_state.awaiting_approval = False
                        st.session_state.dispatch_history.insert(
                            0,
                            {
                                "Timestamp": final_res.get("telemetry_timestamp", now_ist()),
                                "Segment": st.session_state.active_segment,
                                "DMA_Zone": PIPE_SEGMENTS[st.session_state.active_segment]["dma"],
                                "Severity": final_res.get("severity_level", "HIGH"),
                                "NRW_Saved_INR_Hr": final_res.get("estimated_nrw_loss_inr", 0.0),
                                "Ticket": final_res.get("dispatch_ticket", ""),
                            },
                        )
                        st.rerun()
            else:
                st.markdown("#### 🚚 4. Approved Field Repair Dispatch Ticket")
                st.code(state.get("dispatch_ticket", ""), language="text")

# ------------------------------------------------------------------------------
# TAB 2: ML ANOMALY DETECTION ON 1,000-ROW SENSOR DATASET
# ------------------------------------------------------------------------------
with tab_ml:
    st.markdown('<div class="panel-header">Machine Learning Leak Detection (water_leak_detection_1000_rows.csv)</div>', unsafe_allow_html=True)
    sens_sensitivity = st.slider(
        "ML Anomaly Sensitivity (Expected Leak Rate %)",
        min_value=2,
        max_value=15,
        value=6,
        help="Adjusts the Isolation Forest threshold to flag subtle underground leaks vs. major pipe bursts.",
    )
    df_sensors = load_and_score_sensors(contamination=sens_sensitivity / 100.0)
    anomalies_df = df_sensors[df_sensors["AI_Classification"] == "Leak Anomaly"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sensors Monitored", f"{len(df_sensors):,}")
    m2.metric("ML Flagged Leaks", f"{len(anomalies_df):,}")
    m3.metric("Detection Algorithm", "Isolation Forest" if HAS_SKLEARN else "Multi-Axis Z-Score")
    m4.metric("Grid Reliability Score", f"{round(100 - (len(anomalies_df) / max(len(df_sensors), 1)) * 100, 1)}%")

    c_plot, c_action = st.columns([1.3, 1.0], gap="large")
    num_cols = [c for c in df_sensors.select_dtypes(include=[np.number]).columns if c != "Risk_Score"]

    with c_plot:
        if len(num_cols) >= 2:
            x_col, y_col = num_cols[0], num_cols[1]
            fig_ml = go.Figure()
            for label, col in [("Normal", "#3B82F6"), ("Leak Anomaly", "#DC2626")]:
                sub = df_sensors[df_sensors["AI_Classification"] == label]
                fig_ml.add_trace(
                    go.Scatter(
                        x=sub[x_col],
                        y=sub[y_col],
                        mode="markers",
                        name=label,
                        marker=dict(color=col, size=9 if label == "Leak Anomaly" else 5, opacity=0.82),
                    )
                )
            fig_ml.update_layout(
                title=f"Sensor Telemetry Cluster ({x_col} vs {y_col})",
                xaxis_title=x_col,
                yaxis_title=y_col,
                height=350,
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#F8FAFC",
            )
            st.plotly_chart(fig_ml, use_container_width=True)

    with c_action:
        st.markdown("#### 🚨 Escalate Flagged Anomaly to AI Command")
        st.caption("Select any anomalous row from your CSV dataset to trigger the live LangGraph response.")
        if not anomalies_df.empty:
            selected_idx = st.selectbox(
                "Flagged Sensor Row",
                options=anomalies_df.index.tolist(),
                format_func=lambda i: f"Row #{i} — ML Risk Score: {anomalies_df.loc[i, 'Risk_Score']}/100",
            )
            st.dataframe(anomalies_df.loc[[selected_idx]], use_container_width=True)
            target_seg = st.selectbox("Map Sensor to Physical Pipe", options=list(PIPE_SEGMENTS.keys()), key="ml_map_seg")
            if st.button("⚡ Escalate Sensor Alert to AI Agents", type="primary", use_container_width=True):
                trigger_emergency_pipeline(target_seg)
                st.success("Escalated! Switch to the **Live Digital Twin & AI Command** tab to approve isolation.")
        else:
            st.success("No anomalies detected at current sensitivity threshold.")

    with st.expander("View Full Flagged Anomalies Data Table"):
        st.dataframe(anomalies_df.sort_values("Risk_Score", ascending=False), use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 3: PUBLIC HEALTH, WATER QUALITY & BILINGUAL CITIZEN ADVISORIES
# ------------------------------------------------------------------------------
with tab_citizen:
    st.markdown('<div class="panel-header">Public Health Protection & Bilingual Citizen Communication</div>', unsafe_allow_html=True)
    st.caption(
        "When pipe pressure drops below 2.0 Bar, groundwater can seep into drinking mains. "
        "HydroGuard automatically calculates emergency water tankers and drafts citizen advisories."
    )

    seg_info = PIPE_SEGMENTS[st.session_state.active_segment]
    homes = seg_info["households"] if is_burst else 0
    litres_needed = homes * 600
    tankers_needed = int(np.ceil(litres_needed / 10000)) if homes > 0 else 0

    q1, q2, q3 = st.columns(3)
    q1.metric("Affected Households", f"{homes:,}")
    q2.metric("Backflow Contamination Risk", "HIGH (Boil Advisory)" if (is_burst and not is_isolated) else ("MODERATE (Flushing)" if is_isolated else "LOW (Safe)"))
    q3.metric("10,000L Emergency Tankers Needed", f"{tankers_needed}")

    st.divider()
    col_sms, col_tanker = st.columns(2, gap="large")
    with col_sms:
        lang_choice = st.radio("Citizen Broadcast Language", ["English", "తెలుగు (Telugu)"], horizontal=True)
        if is_burst:
            if lang_choice == "English":
                advisory_text = (
                    f"[MUNICIPAL WATER ALERT - {seg_info['dma']}]\n"
                    f"Emergency pipeline repair is underway near {st.session_state.active_segment}. "
                    f"Supply is diverted for ~3 hours (District Hospital supply remains unaffected). "
                    f"Please boil tap water before drinking for 12 hours after supply resumes. Helpline: 155313."
                )
            else:
                advisory_text = (
                    f"[మున్సిపల్ నీటి సరఫరా హెచ్చరిక - {seg_info['dma']}]\n"
                    f"{st.session_state.active_segment} వద్ద అత్యవసర పైప్‌లైన్ మరమ్మత్తు జరుగుతోంది. "
                    f"సుమారు 3 గంటల పాటు నీటి సరఫరా నిలిపివేయబడుతుంది (ఆసుపత్రి సరఫరాకు అంతరాయం లేదు). "
                    f"సరఫరా పునరుద్ధరించిన తర్వాత 12 గంటల పాటు నీటిని కాచి వడపోసి త్రాగగలరు. హెల్ప్‌లైన్: 155313."
                )
        else:
            advisory_text = (
                "[MUNICIPAL WATER UPDATE]\n"
                "All water supply zones are operating at normal pressure and meeting IS 10500 drinking water quality standards."
            )
        st.text_area("Ready-to-Broadcast Citizen SMS / WhatsApp", value=advisory_text, height=160)

    with col_tanker:
        st.markdown("#### 🚛 Emergency Tanker & Ward Relief Logistics")
        if is_burst:
            st.warning(
                f"**Dispatch Plan for {seg_info['dma']}:**\n"
                f"- Deploy **{tankers_needed} water tankers** (10,000L capacity each) to serve **{homes:,} households**.\n"
                f"- Perform residual chlorine checks at tail-end valves before restoring full pressure.\n"
                f"- Estimated restoration window: **2.5 to 3.5 hours**."
            )
        else:
            st.success("No emergency water tankers required. Normal piped supply active across all zones.")

# ------------------------------------------------------------------------------
# TAB 4: FUTURE POLICY, CAPEX & PREDICTIVE INFRASTRUCTURE PLANNER
# ------------------------------------------------------------------------------
with tab_policy:
    st.markdown('<div class="panel-header">Future Decision Support: 5-Year NRW Reduction & Pipe Renewal Planner</div>', unsafe_allow_html=True)
    st.caption("Aligned with Government of India AMRUT 2.0 Mission Guidelines (Target: Bring Urban Non-Revenue Water below 20%).")

    p_col1, p_col2 = st.columns([1.0, 1.3], gap="large")

    with p_col1:
        st.markdown("#### 🎛️ City Water Policy Simulator")
        daily_mld = st.slider("City Daily Water Supply (MLD - Million Litres/Day)", 50, 1000, 250, step=25)
        current_nrw_pct = st.slider("Current Water Loss / NRW (%)", 20, 55, 38)
        target_nrw_pct = st.slider("Target NRW % (AMRUT 2.0 Goal: ≤20%)", 10, 30, 18)
        tariff_per_kl = st.number_input("Water Production + Revenue Cost (₹ per 1,000 Litres)", min_value=10, max_value=100, value=35)
        capex_crores = st.number_input("Proposed Smart Grid & Pipe Upgrade Budget (₹ Crores)", min_value=1.0, max_value=200.0, value=18.0, step=1.0)

        saved_mld = max(0.0, daily_mld * (current_nrw_pct - target_nrw_pct) / 100.0)
        annual_savings_cr = (saved_mld * 1000 * tariff_per_kl * 365) / 1e7
        payback_yrs = round(capex_crores / annual_savings_cr, 1) if annual_savings_cr > 0 else 0.0

        st.success(
            f"**Projected 5-Year Policy Impact:**\n"
            f"- **Water Saved Daily:** {saved_mld:.1f} Million Litres/day (~{int(saved_mld * 1e6 / 135):,} citizens served)\n"
            f"- **Annual Financial Recovery:** ₹{annual_savings_cr:.2f} Crores/year\n"
            f"- **Estimated Capital Payback:** {payback_yrs} years"
        )

    with p_col2:
        st.markdown("#### 📈 5-Year Cumulative Financial Recovery vs. CapEx")
        years = ["Year 1", "Year 2", "Year 3", "Year 4", "Year 5"]
        ramp = [0.35, 0.65, 0.85, 1.0, 1.0]
        cum_savings = np.cumsum([annual_savings_cr * r for r in ramp])
        budget_line = [capex_crores] * 5

        fig_roi = go.Figure()
        fig_roi.add_trace(go.Bar(x=years, y=np.round(cum_savings, 2), name="Cumulative Revenue Saved (₹ Cr)", marker_color="#059669"))
        fig_roi.add_trace(go.Scatter(x=years, y=budget_line, name="Initial CapEx Investment (₹ Cr)", line=dict(color="#DC2626", width=3, dash="dash")))
        fig_roi.update_layout(
            height=280,
            margin=dict(l=15, r=15, t=20, b=15),
            yaxis_title="₹ Crores",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#F8FAFC",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_roi, use_container_width=True)

        st.markdown("#### 🔮 AI Predictive Pipe Replacement Priority")
        grid_inventory = st.text_area(
            "Aging Pipe Asset Register",
            value=(
                "Valve A to Valve B | Age: 31 yrs | Material: Cast Iron | Night-Flow Drift: +19%\n"
                "Main Reservoir to Valve A | Age: 28 yrs | Material: Concrete | Pressure Stress: High\n"
                "Valve B to Madhapur Sector 4 | Age: 19 yrs | Material: Ductile Iron | Condition: Stable\n"
                "East Ring Main to Gachibowli | Age: 14 yrs | Material: Steel | Condition: Optimal"
            ),
            height=105,
        )
        if st.button("🧠 Generate AI CapEx Replacement Recommendation", type="primary", use_container_width=True):
            with st.spinner("Predictive Agent ranking pipe failure risk..."):
                out = hydro_brain.invoke({"grid_data": grid_inventory}, config={"configurable": {"thread_id": f"capex-{uuid.uuid4().hex[:6]}"}})
                st.session_state.predictive_result = out.get("predictive_analysis", "")
        if st.session_state.predictive_result:
            st.warning(st.session_state.predictive_result)

# ------------------------------------------------------------------------------
# TAB 5: FIELD WORK ORDERS & AUDIT TRAIL
# ------------------------------------------------------------------------------
with tab_audit:
    st.markdown('<div class="panel-header">Approved Field Work Orders & Municipal Audit Log</div>', unsafe_allow_html=True)
    if not st.session_state.dispatch_history:
        st.info("No work orders logged yet in this session. Trigger and approve an incident in Tab 1 to record an audit trail.")
    else:
        hist_df = pd.DataFrame(st.session_state.dispatch_history)
        st.dataframe(hist_df[["Timestamp", "DMA_Zone", "Segment", "Severity", "NRW_Saved_INR_Hr"]], use_container_width=True)
        st.download_button(
            "⬇️ Export Municipal Incident Audit (CSV)",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name="hydroguard_municipal_audit.csv",
            mime="text/csv",
        )
        for i, row in enumerate(st.session_state.dispatch_history, 1):
            with st.expander(f"Work Order #{i} | {row['Segment']} ({row['Timestamp']})"):
                st.code(row["Ticket"], language="text")