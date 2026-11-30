import os
import uuid
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agents import hydro_brain

try:
    from sklearn.ensemble import IsolationForest, RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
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

    /* Crisp Light Main Workspace & High-Contrast Dark Text */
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

    /* Styled Tab Navigation */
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

    /* Pulsing Live Beacon */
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
        padding: 20px 26px;
        border-radius: 16px;
        margin-bottom: 16px;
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
        font-size: 1.55rem;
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
        font-size: 0.76rem;
    }
    .hero-sub {
        font-size: 0.90rem;
        color: #CBD5E1 !important;
        margin-top: 6px;
    }
    .pill-row {
        margin-top: 12px;
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .pill {
        background: rgba(255, 255, 255, 0.10);
        border: 1px solid rgba(255, 255, 255, 0.20);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 500;
    }

    /* KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border-radius: 14px;
        padding: 15px 18px;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #2563EB;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
        height: 100%;
    }
    .kpi-card.crit { border-top-color: #DC2626; background: #FFFBFB; }
    .kpi-card.warn { border-top-color: #D97706; background: #FFFDF7; }
    .kpi-card.safe { border-top-color: #059669; }
    .kpi-title {
        font-size: 0.73rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B !important;
    }
    .kpi-num {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0F172A !important;
        margin: 5px 0 3px 0;
    }
    .kpi-foot {
        font-size: 0.78rem;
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

    .panel-header {
        font-size: 1.04rem;
        font-weight: 700;
        color: #0F172A !important;
        margin-bottom: 10px;
        padding-bottom: 6px;
        border-bottom: 2px solid #CBD5E1;
    }

    .step-box {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 10px;
        padding: 10px 12px;
        text-align: center;
        font-size: 0.81rem;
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
    "pipe_type": "Cast Iron",
    "pipe_width_mm": 600,
    "pipe_age_years": 31,
    "input_pressure_bar": 2.1,
    "input_flow_lpm": 820.0,
    "dataset_row_ref": "Manual Pipe Simulator",
    "predictive_result": None,
    "dispatch_history": [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ==============================================================================
# 3. LOAD & ANALYZE THE 1,000-ROW DATASET (water_leak_detection_1000_rows.csv)
# ==============================================================================
def find_matching_col(df: pd.DataFrame, keywords: list[str]) -> str | None:
    for col in df.columns:
        low = col.lower()
        if any(k in low for k in keywords):
            return col
    return None


@st.cache_data
def load_and_train_dataset(csv_path: str = "water_leak_detection_1000_rows.csv", contamination: float = 0.08):
    csv_found = os.path.exists(csv_path)
    if csv_found:
        df = pd.read_csv(csv_path)
    else:
        rng = np.random.default_rng(42)
        df = pd.DataFrame(
            {
                "Sensor_ID": [f"S-{i:04d}" for i in range(1, 1001)],
                "Pipe_Material": rng.choice(["Cast Iron", "Ductile Iron", "HDPE", "PVC", "Steel"], 1000),
                "Pipe_Diameter_mm": rng.choice([150, 300, 450, 600, 900], 1000),
                "Pipe_Age_Years": rng.integers(3, 40, 1000),
                "Pressure_Bar": np.round(rng.normal(4.5, 0.7, 1000), 2),
                "Flow_Rate_LPM": np.round(rng.normal(350, 110, 1000), 1),
                "Leak_Status": rng.choice([0, 1], 1000, p=[0.88, 0.12]),
            }
        )

    # Identify key columns dynamically regardless of exact CSV header naming
    p_col = find_matching_col(df, ["pressure"])
    f_col = find_matching_col(df, ["flow"])
    mat_col = find_matching_col(df, ["material", "type", "pipe_type"])
    wid_col = find_matching_col(df, ["diameter", "width", "size"])
    age_col = find_matching_col(df, ["age", "year"])
    target_col = find_matching_col(df, ["leak", "burst", "target", "status", "label", "anomaly"])

    # Prepare numeric matrix for ML scoring
    X_encoded = pd.get_dummies(df.drop(columns=[target_col], errors="ignore"), drop_first=True)
    num_X = X_encoded.select_dtypes(include=[np.number, bool]).fillna(0)

    model_info = {"algo": "Z-Score Threshold", "accuracy": None, "csv_found": csv_found}

    if HAS_SKLEARN and len(num_X.columns) >= 2:
        # 1) Unsupervised Isolation Forest Risk Score (0-100) for all 1,000 rows
        iso = IsolationForest(contamination=contamination, random_state=42)
        iso_preds = iso.fit_predict(num_X)
        raw_scores = -iso.score_samples(num_X)
        df["ML_Risk_Score"] = np.round(
            (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-6) * 100, 1
        )
        df["ML_Prediction"] = np.where(iso_preds == -1, "Leak Detected", "Normal")
        model_info["algo"] = "Isolation Forest (1,000 rows)"

        # 2) If CSV contains a ground-truth Leak label column, also train Random Forest Classifier
        if target_col is not None and df[target_col].nunique() == 2:
            y = df[target_col]
            if y.dtype == object:
                y = y.astype(str).str.lower().isin(["1", "yes", "true", "leak", "anomaly"]).astype(int)
            X_train, X_test, y_train, y_test = train_test_split(num_X, y, test_size=0.2, random_state=42)
            rf = RandomForestClassifier(n_estimators=100, random_state=42)
            rf.fit(X_train, y_train)
            acc = accuracy_score(y_test, rf.predict(X_test))
            probs = rf.predict_proba(num_X)[:, 1]
            df["ML_Risk_Score"] = np.round(probs * 100, 1)
            df["ML_Prediction"] = np.where(probs >= 0.5, "Leak Detected", "Normal")
            model_info["algo"] = f"Random Forest Classifier ({len(df):,} rows)"
            model_info["accuracy"] = round(acc * 100, 1)
    else:
        z = np.abs((num_X - num_X.mean()) / (num_X.std() + 1e-6)).max(axis=1)
        df["ML_Risk_Score"] = np.round(np.clip(z * 25, 0, 100), 1)
        df["ML_Prediction"] = np.where(z > 2.2, "Leak Detected", "Normal")

    col_map = {
        "pressure": p_col,
        "flow": f_col,
        "material": mat_col,
        "width": wid_col,
        "age": age_col,
        "target": target_col,
    }
    return df, col_map, model_info


# ==============================================================================
# 4. HYDRAULIC NETWORK METADATA & CHARTS
# ==============================================================================
PIPE_SEGMENTS = {
    "Valve A and Valve B (Hospital Trunk)": {
        "nodes": ("Valve A", "Valve B"),
        "dma": "DMA-01 Central Medical Zone",
        "households": 4200,
    },
    "Main Reservoir to Valve A (Primary Feeder)": {
        "nodes": ("Main Reservoir", "Valve A"),
        "dma": "DMA-00 Bulk Transmission",
        "households": 11500,
    },
    "Valve B to Madhapur Sector 4": {
        "nodes": ("Valve B", "Madhapur Sector 4"),
        "dma": "DMA-02 West Residential",
        "households": 6800,
    },
    "East Ring Main to Gachibowli Hub": {
        "nodes": ("East Ring Main", "Gachibowli Hub"),
        "dma": "DMA-03 IT Corridor & Commercial",
        "households": 5400,
    },
}

PIPE_MATERIALS = [
    "Cast Iron",
    "Ductile Iron",
    "HDPE",
    "PVC",
    "Prestressed Concrete",
    "Galvanized Steel",
]


def build_scada_gauges(is_burst: bool, is_isolated: bool, pressure_bar: float, flow_lpm: float) -> go.Figure:
    disp_pressure = pressure_bar if (is_burst and not is_isolated) else (4.35 if is_isolated else 4.80)
    disp_flow = flow_lpm if (is_burst and not is_isolated) else (340.0 if is_isolated else 310.0)
    hospital_val = 4.15 if is_burst else 4.25

    fig = go.Figure()
    fig.add_trace(
        go.Indicator(
            mode="gauge+number+delta",
            value=disp_pressure,
            delta={"reference": 4.8, "valueformat": ".2f"},
            title={"text": "Trunk Pressure (Bar)", "font": {"size": 13, "color": "#0F172A"}},
            number={"font": {"size": 24, "color": "#0F172A"}, "suffix": " Bar"},
            domain={"x": [0.0, 0.30], "y": [0, 1]},
            gauge={
                "axis": {"range": [0, 6], "tickcolor": "#475569"},
                "bar": {"color": "#DC2626" if disp_pressure < 3.0 else "#2563EB"},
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
            value=disp_flow,
            delta={"reference": 310, "increasing": {"color": "#DC2626"}, "decreasing": {"color": "#059669"}},
            title={"text": "Grid Flow Rate (L/min)", "font": {"size": 13, "color": "#0F172A"}},
            number={"font": {"size": 24, "color": "#0F172A"}},
            domain={"x": [0.35, 0.65], "y": [0, 1]},
            gauge={
                "axis": {"range": [0, 1200], "tickcolor": "#475569"},
                "bar": {"color": "#DC2626" if disp_flow > 600 else "#0284C7"},
                "steps": [
                    {"range": [0, 450], "color": "#E0F2FE"},
                    {"range": [450, 750], "color": "#FEF3C7"},
                    {"range": [750, 1200], "color": "#FEE2E2"},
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
    fig.update_layout(height=180, margin=dict(l=15, r=15, t=30, b=10), paper_bgcolor="#FFFFFF")
    return fig


def build_digital_twin_map(
    breached_segment: str | None,
    isolated: bool,
    pipe_type: str,
    pipe_width_mm: int,
    pipe_age: int,
) -> go.Figure:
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
        ("Main Reservoir", "Valve A", "Primary Feeder"),
        ("Main Reservoir", "East Ring Main", "Bypass Feeder"),
        ("Valve A", "District Hospital", "Protected Hospital Line"),
        ("Valve A", "Valve B", "Hospital Trunk Main"),
        ("East Ring Main", "Valve B", "Emergency Cross-Connect"),
        ("Valve B", "Madhapur Sector 4", "Residential Distribution"),
        ("East Ring Main", "Gachibowli Hub", "Commercial Main"),
    ]

    breached_pair = set(PIPE_SEGMENTS[breached_segment]["nodes"]) if breached_segment else set()
    fig = go.Figure()

    for u, v, role in edges:
        x0, y0 = nodes[u]["pos"]
        x1, y1 = nodes[v]["pos"]
        is_hit = bool(breached_pair) and ({u, v} == breached_pair)

        if is_hit and not isolated:
            color, width, dash = "#DC2626", 7, "dash"
            spec_txt = f"ACTIVE BURST | {pipe_width_mm}mm {pipe_type} ({pipe_age} yrs)"
        elif is_hit and isolated:
            color, width, dash = "#D97706", 5, "dot"
            spec_txt = f"ISOLATED | {pipe_width_mm}mm {pipe_type} ({pipe_age} yrs)"
        elif {u, v} == {"Valve A", "District Hospital"}:
            color, width, dash, spec_txt = "#059669", 6, "solid", "PROTECTED HOSPITAL FEED"
        elif is_isolated and {u, v} == {"East Ring Main", "Valve B"}:
            color, width, dash, spec_txt = "#2563EB", 5, "solid", "ACTIVE BYPASS REROUTE"
        else:
            color, width, dash, spec_txt = "#94A3B8", 3.5, "solid", f"{role} | NORMAL"

        fig.add_trace(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(color=color, width=width, dash=dash),
                hoverinfo="text",
                text=f"<b>{u} ↔ {v}</b><br>{spec_txt}",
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
        height=340,
        margin=dict(l=15, r=15, t=15, b=15),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        xaxis=dict(showgrid=True, gridcolor="#E2E8F0", zeroline=False, showticklabels=False, range=[-0.7, 7.0]),
        yaxis=dict(showgrid=True, gridcolor="#E2E8F0", zeroline=False, showticklabels=False, range=[0.1, 4.5]),
    )
    return fig


def trigger_emergency_pipeline(
    segment_name: str,
    pipe_type: str,
    pipe_width_mm: int,
    pipe_age_years: int,
    pressure_bar: float,
    flow_lpm: float,
    row_ref: str = "Manual Pipe Simulator",
):
    st.session_state.active_segment = segment_name
    st.session_state.pipe_type = pipe_type
    st.session_state.pipe_width_mm = pipe_width_mm
    st.session_state.pipe_age_years = pipe_age_years
    st.session_state.input_pressure_bar = pressure_bar
    st.session_state.input_flow_lpm = flow_lpm
    st.session_state.dataset_row_ref = row_ref
    st.session_state.thread_id = f"grid-{uuid.uuid4().hex[:8]}"

    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    payload = {
        "simulated_location": segment_name,
        "pipe_type": pipe_type,
        "pipe_width_mm": int(pipe_width_mm),
        "pipe_age_years": int(pipe_age_years),
        "measured_pressure_bar": float(pressure_bar),
        "measured_flow_lpm": float(flow_lpm),
        "dataset_row_ref": row_ref,
    }
    with st.spinner(f"AI Agents analyzing {pipe_width_mm}mm {pipe_type} breach..."):
        res = hydro_brain.invoke(payload, config=config)
        st.session_state.incident_state = res
        st.session_state.awaiting_approval = True


# ==============================================================================
# 5. LOAD DATASET & SIDEBAR PIPE ENGINEERING CONTROLS
# ==============================================================================
df_sensors, col_map, model_info = load_and_train_dataset()
leaks_only_df = df_sensors[df_sensors["ML_Prediction"] == "Leak Detected"]

with st.sidebar:
    st.markdown("## 💧 HydroGuard AI")
    st.caption("Smart City Water Digital Twin & Autonomous Grid Orchestrator")
    st.divider()

    st.markdown("### 🔧 Pipe Engineering Parameters")
    chosen_segment = st.selectbox(
        "Target Pipeline Segment",
        options=list(PIPE_SEGMENTS.keys()),
        index=list(PIPE_SEGMENTS.keys()).index(st.session_state.active_segment),
    )

    chosen_pipe_type = st.selectbox(
        "Pipe Material / Type",
        options=PIPE_MATERIALS,
        index=PIPE_MATERIALS.index(st.session_state.pipe_type) if st.session_state.pipe_type in PIPE_MATERIALS else 0,
    )

    chosen_pipe_width = st.slider(
        "Pipe Width / Diameter (mm)",
        min_value=100,
        max_value=1200,
        value=int(st.session_state.pipe_width_mm),
        step=50,
    )

    chosen_pipe_age = st.slider(
        "Pipe Age (Years)",
        min_value=1,
        max_value=50,
        value=int(st.session_state.pipe_age_years),
    )

    c_p, c_f = st.columns(2)
    with c_p:
        chosen_pressure = st.number_input(
            "Pressure (Bar)",
            min_value=0.5,
            max_value=6.0,
            value=float(st.session_state.input_pressure_bar),
            step=0.1,
        )
    with c_f:
        chosen_flow = st.number_input(
            "Flow (L/min)",
            min_value=50.0,
            max_value=1500.0,
            value=float(st.session_state.input_flow_lpm),
            step=25.0,
        )

    c_btn1, c_btn2 = st.columns(2)
    with c_btn1:
        if st.button("Simulate Burst", type="primary", use_container_width=True):
            trigger_emergency_pipeline(
                chosen_segment,
                chosen_pipe_type,
                chosen_pipe_width,
                chosen_pipe_age,
                chosen_pressure,
                chosen_flow,
                row_ref=f"Custom ({chosen_pipe_width}mm {chosen_pipe_type})",
            )
            st.rerun()
    with c_btn2:
        if st.button("Reset Grid", use_container_width=True):
            st.session_state.incident_state = None
            st.session_state.awaiting_approval = False
            st.session_state.thread_id = f"grid-{uuid.uuid4().hex[:8]}"
            st.rerun()

    st.divider()
    st.markdown("### 📂 1,000-Row CSV Status")
    st.success(f"Loaded **{len(df_sensors):,}** sensor records")
    st.caption(f"ML Engine: {model_info['algo']}")
    if model_info["accuracy"] is not None:
        st.caption(f"Validation Accuracy: **{model_info['accuracy']}%**")


# ==============================================================================
# 6. TOP HERO BANNER & 4-STAGE STEPPER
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
        <div class="hero-sub">Physics-Aware Leak Isolation, 1,000-Sensor ML Diagnostics & Non-Revenue Water (NRW) Decision Support</div>
        <div class="pill-row">
            <span class="pill">📊 Dataset: {len(df_sensors):,} Sensor Rows Active</span>
            <span class="pill">🔧 Selected Pipe: {chosen_pipe_width}mm {chosen_pipe_type} ({chosen_pipe_age} yrs)</span>
            <span class="pill">🏥 District Hospital Feed: Protected</span>
            <span class="pill">🎯 AMRUT 2.0 Goal: <20% NRW Loss</span>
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
st1.markdown(f'<div class="step-box {s1_cls}">① Pipe & CSV Telemetry Input</div>', unsafe_allow_html=True)
st2.markdown(f'<div class="step-box {s2_cls}">② AI Hydraulic Valve Isolation</div>', unsafe_allow_html=True)
st3.markdown(f'<div class="step-box {s3_cls}">③ Duty Engineer Safety Sign-Off</div>', unsafe_allow_html=True)
st4.markdown(f'<div class="step-box {s4_cls}">④ Field Crew & Citizen Dispatch</div>', unsafe_allow_html=True)

st.write("")

# ==============================================================================
# 7. EXECUTIVE KPI CARDS
# ==============================================================================
nrw_hr = state.get("estimated_nrw_loss_inr", 0.0) if state else 0.0
loss_lpm = state.get("calculated_loss_lpm", 0.0) if state else 0.0
severity = state.get("severity_level", "NOMINAL") if state else "NOMINAL"

k1, k2, k3, k4 = st.columns(4)
with k1:
    card_cls = "crit" if (is_burst and not is_isolated) else ("warn" if is_isolated else "safe")
    sub_txt = f"Source: {st.session_state.dataset_row_ref}" if is_burst else "✅ All 7 network nodes balanced"
    st.markdown(
        f'<div class="kpi-card {card_cls}"><div class="kpi-title">Grid Alert Status</div><div class="kpi-num">{severity}</div><div class="kpi-foot">{sub_txt}</div></div>',
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-title">Active Pipe Asset</div><div class="kpi-num">{chosen_pipe_width}mm</div><div class="kpi-foot">{chosen_pipe_type} | Age: {chosen_pipe_age} yrs</div></div>',
        unsafe_allow_html=True,
    )
with k3:
    nrw_cls = "crit" if (is_burst and not is_isolated) else "safe"
    nrw_sub = f"Water Loss: {loss_lpm:,.0f} L/min (₹{nrw_hr * 24:,.0f}/day)" if is_burst else "₹0 active burst leakage"
    st.markdown(
        f'<div class="kpi-card {nrw_cls}"><div class="kpi-title">NRW Financial Loss</div><div class="kpi-num">₹{nrw_hr:,.0f}/hr</div><div class="kpi-foot">{nrw_sub}</div></div>',
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f'<div class="kpi-card safe"><div class="kpi-title">1,000-Row CSV Telemetry</div><div class="kpi-num">{len(leaks_only_df)} Leaks</div><div class="kpi-foot">Flagged across {len(df_sensors):,} sensor rows</div></div>',
        unsafe_allow_html=True,
    )

st.write("")

# ==============================================================================
# 8. FIVE OPERATIONAL WORKSPACES
# ==============================================================================
tab_cmd, tab_ml, tab_citizen, tab_policy, tab_audit = st.tabs(
    [
        "🗺️ Live Digital Twin & AI Command",
        "🤖 1,000-Row Dataset & ML Lab",
        "🚰 Water Quality & Citizen Alerts",
        "📊 Future Policy & AMRUT 2.0 Planner",
        "📋 Work Orders & Audit Trail",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: LIVE DIGITAL TWIN + DIRECT 1,000-ROW CSV TESTER + AI AGENTS
# ------------------------------------------------------------------------------
with tab_cmd:
    st.markdown('<div class="panel-header">Live SCADA Telemetry Gauges</div>', unsafe_allow_html=True)
    st.plotly_chart(
        build_scada_gauges(is_burst, is_isolated, st.session_state.input_pressure_bar, st.session_state.input_flow_lpm),
        use_container_width=True,
    )

    col_left, col_right = st.columns([1.15, 1.0], gap="large")

    with col_left:
        st.markdown('<div class="panel-header">Interactive Hydraulic Network Digital Twin</div>', unsafe_allow_html=True)
        active_seg = st.session_state.active_segment if is_burst else None
        st.plotly_chart(
            build_digital_twin_map(
                active_seg,
                is_isolated,
                st.session_state.pipe_type,
                st.session_state.pipe_width_mm,
                st.session_state.pipe_age_years,
            ),
            use_container_width=True,
        )
        st.caption("🟢 Protected Hospital Line | 🔴 Active Leak | 🟠 Isolated Segment | 🔵 Bypass Reroute")

        # Direct 1,000-Row Dataset Feeder right on Tab 1
        st.markdown('<div class="panel-header">📂 Load Real Sensor Record from water_leak_detection_1000_rows.csv</div>', unsafe_allow_html=True)
        filter_mode = st.radio(
            "Filter 1,000-Row Dataset:",
            ["All 1,000 Rows", f"ML Flagged Leak Rows ({len(leaks_only_df)})"],
            horizontal=True,
        )
        selectable_df = leaks_only_df if "Flagged" in filter_mode and not leaks_only_df.empty else df_sensors
        chosen_row_idx = st.selectbox(
            "Select Sensor Record from CSV",
            options=selectable_df.index.tolist(),
            format_func=lambda idx: f"Row #{idx} | Risk: {df_sensors.loc[idx, 'ML_Risk_Score']}% ({df_sensors.loc[idx, 'ML_Prediction']})",
        )
        st.dataframe(df_sensors.loc[[chosen_row_idx]], hide_index=True, use_container_width=True)

        if st.button("⚡ Run AI Agents on Selected CSV Row", type="primary", use_container_width=True):
            row = df_sensors.loc[chosen_row_idx]
            row_pressure = float(row[col_map["pressure"]]) if col_map["pressure"] and pd.notna(row[col_map["pressure"]]) else 2.1
            row_flow = float(row[col_map["flow"]]) if col_map["flow"] and pd.notna(row[col_map["flow"]]) else 790.0
            row_mat = str(row[col_map["material"]]) if col_map["material"] and str(row[col_map["material"]]) in PIPE_MATERIALS else chosen_pipe_type
            row_wid = int(float(row[col_map["width"]])) if col_map["width"] and pd.notna(row[col_map["width"]]) else chosen_pipe_width
            row_age = int(float(row[col_map["age"]])) if col_map["age"] and pd.notna(row[col_map["age"]]) else chosen_pipe_age

            trigger_emergency_pipeline(
                chosen_segment,
                row_mat,
                max(100, min(1200, row_wid)),
                max(1, min(50, row_age)),
                round(row_pressure, 2),
                round(row_flow, 1),
                row_ref=f"CSV Row #{chosen_row_idx}",
            )
            st.rerun()

    with col_right:
        st.markdown('<div class="panel-header">Autonomous Multi-Agent Reasoning Chain</div>', unsafe_allow_html=True)
        if not state:
            st.info(
                "**How to Test Your System:**\n"
                "1. Adjust **Pipe Material, Pipe Width (mm), Age, Pressure, and Flow** in the left sidebar and click **Simulate Burst**, OR\n"
                "2. Select any record from **water_leak_detection_1000_rows.csv** below the map and click **Run AI Agents on Selected CSV Row**."
            )

            dma_df = pd.DataFrame(
                [
                    {"Zone": "DMA-00 Bulk Transmission", "Width": "900 mm", "Material": "Concrete", "Health": 94},
                    {"Zone": "DMA-01 Central Medical", "Width": "600 mm", "Material": "Cast Iron", "Health": 82},
                    {"Zone": "DMA-02 Madhapur West", "Width": "450 mm", "Material": "Ductile Iron", "Health": 91},
                    {"Zone": "DMA-03 Gachibowli Hub", "Width": "500 mm", "Material": "Steel", "Health": 96},
                ]
            )
            st.markdown("**District Metered Area (DMA) Pipe Asset Matrix**")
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
                        <span class="agent-tag">{state.get('pipe_width_mm', 600)}mm {state.get('pipe_type', 'Cast Iron')}</span>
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
                                "Source": final_res.get("dataset_row_ref", "Manual"),
                                "Segment": st.session_state.active_segment,
                                "Pipe_Spec": f"{final_res.get('pipe_width_mm')}mm {final_res.get('pipe_type')}",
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
# TAB 2: FULL 1,000-ROW DATASET & MACHINE LEARNING ANALYTICS
# ------------------------------------------------------------------------------
with tab_ml:
    st.markdown('<div class="panel-header">Full 1,000-Row Sensor Dataset Analytics (water_leak_detection_1000_rows.csv)</div>', unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Dataset Rows", f"{len(df_sensors):,}")
    m2.metric("ML Detected Leaks", f"{len(leaks_only_df):,}")
    m3.metric("ML Model Used", model_info["algo"].split("(")[0].strip())
    m4.metric(
        "Model Accuracy / Health",
        f"{model_info['accuracy']}%" if model_info["accuracy"] is not None else f"{round(100 - len(leaks_only_df) / len(df_sensors) * 100, 1)}%",
    )

    num_cols = [c for c in df_sensors.select_dtypes(include=[np.number]).columns if c != "ML_Risk_Score"]
    c_plot, c_table = st.columns([1.15, 1.0], gap="large")

    with c_plot:
        if len(num_cols) >= 2:
            x_axis = st.selectbox("X-Axis Feature", options=num_cols, index=0)
            y_axis = st.selectbox("Y-Axis Feature", options=num_cols, index=min(1, len(num_cols) - 1))
            fig_ml = go.Figure()
            for label, col in [("Normal", "#3B82F6"), ("Leak Detected", "#DC2626")]:
                sub = df_sensors[df_sensors["ML_Prediction"] == label]
                fig_ml.add_trace(
                    go.Scatter(
                        x=sub[x_axis],
                        y=sub[y_axis],
                        mode="markers",
                        name=f"{label} ({len(sub)})",
                        marker=dict(color=col, size=8 if label == "Leak Detected" else 5, opacity=0.78),
                    )
                )
            fig_ml.update_layout(
                title=f"1,000-Row Sensor Distribution: {x_axis} vs {y_axis}",
                xaxis_title=x_axis,
                yaxis_title=y_axis,
                height=360,
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#F8FAFC",
            )
            st.plotly_chart(fig_ml, use_container_width=True)

    with c_table:
        st.markdown("#### Top High-Risk Leak Records in Dataset")
        top_leaks = df_sensors.sort_values("ML_Risk_Score", ascending=False).head(15)
        st.dataframe(top_leaks, height=390, use_container_width=True)

    with st.expander("Browse All 1,000 Rows of water_leak_detection_1000_rows.csv"):
        st.dataframe(df_sensors, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 3: PUBLIC HEALTH, WATER QUALITY & BILINGUAL CITIZEN ADVISORIES
# ------------------------------------------------------------------------------
with tab_citizen:
    st.markdown('<div class="panel-header">Public Health Protection & Bilingual Citizen Communication</div>', unsafe_allow_html=True)
    seg_info = PIPE_SEGMENTS[st.session_state.active_segment]
    homes = seg_info["households"] if is_burst else 0
    tankers_needed = int(np.ceil((homes * 600) / 10000)) if homes > 0 else 0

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
                    f"Emergency repair on {st.session_state.pipe_width_mm}mm {st.session_state.pipe_type} pipeline at {st.session_state.active_segment}. "
                    f"Supply diverted for ~3 hours (District Hospital supply remains unaffected). "
                    f"Please boil tap water for 12 hours after restoration. Helpline: 155313."
                )
            else:
                advisory_text = (
                    f"[మున్సిపల్ నీటి సరఫరా హెచ్చరిక - {seg_info['dma']}]\n"
                    f"{st.session_state.active_segment} వద్ద {st.session_state.pipe_width_mm}mm పైప్‌లైన్ మరమ్మత్తు జరుగుతోంది. "
                    f"సుమారు 3 గంటల పాటు నీటి సరఫరా నిలిపివేయబడుతుంది (ఆసుపత్రి సరఫరాకు అంతరాయం లేదు). "
                    f"సరఫరా పునరుద్ధరించిన తర్వాత 12 గంటల పాటు నీటిని కాచి త్రాగగలరు. హెల్ప్‌లైన్: 155313."
                )
        else:
            advisory_text = "[MUNICIPAL WATER UPDATE]\nAll zones operating at normal pressure under IS 10500 drinking water standards."
        st.text_area("Ready-to-Broadcast Citizen SMS / WhatsApp", value=advisory_text, height=150)

    with col_tanker:
        st.markdown("#### 🚛 Emergency Tanker & Ward Relief Logistics")
        if is_burst:
            st.warning(
                f"**Action Plan for {seg_info['dma']}:**\n"
                f"- Deploy **{tankers_needed} water tankers** (10,000L each) for **{homes:,} households**.\n"
                f"- Flush repaired **{st.session_state.pipe_width_mm}mm {st.session_state.pipe_type}** section and verify chlorine residual before reopening."
            )
        else:
            st.success("No emergency water tankers required. Normal piped supply active.")

# ------------------------------------------------------------------------------
# TAB 4: FUTURE POLICY, CAPEX & PREDICTIVE INFRASTRUCTURE PLANNER
# ------------------------------------------------------------------------------
with tab_policy:
    st.markdown('<div class="panel-header">Future Decision Support: 5-Year NRW Reduction & Pipe Renewal Planner</div>', unsafe_allow_html=True)
    p_col1, p_col2 = st.columns([1.0, 1.3], gap="large")

    with p_col1:
        daily_mld = st.slider("City Daily Water Supply (MLD)", 50, 1000, 250, step=25)
        current_nrw_pct = st.slider("Current Water Loss / NRW (%)", 20, 55, 38)
        target_nrw_pct = st.slider("Target NRW % (AMRUT 2.0 Goal: ≤20%)", 10, 30, 18)
        tariff_per_kl = st.number_input("Production + Revenue Cost (₹ per 1,000L)", min_value=10, max_value=100, value=35)
        capex_crores = st.number_input("Smart Grid & Pipe Renewal Budget (₹ Crores)", min_value=1.0, max_value=200.0, value=18.0, step=1.0)

        saved_mld = max(0.0, daily_mld * (current_nrw_pct - target_nrw_pct) / 100.0)
        annual_savings_cr = (saved_mld * 1000 * tariff_per_kl * 365) / 1e7
        payback_yrs = round(capex_crores / annual_savings_cr, 1) if annual_savings_cr > 0 else 0.0

        st.success(
            f"**Projected Impact:**\n"
            f"- **Water Saved:** {saved_mld:.1f} MLD (~{int(saved_mld * 1e6 / 135):,} citizens served)\n"
            f"- **Annual Recovery:** ₹{annual_savings_cr:.2f} Crores/year | **Payback:** {payback_yrs} yrs"
        )

    with p_col2:
        years = ["Year 1", "Year 2", "Year 3", "Year 4", "Year 5"]
        cum_savings = np.cumsum([annual_savings_cr * r for r in [0.35, 0.65, 0.85, 1.0, 1.0]])
        fig_roi = go.Figure()
        fig_roi.add_trace(go.Bar(x=years, y=np.round(cum_savings, 2), name="Cumulative Revenue Saved (₹ Cr)", marker_color="#059669"))
        fig_roi.add_trace(go.Scatter(x=years, y=[capex_crores] * 5, name="CapEx Budget (₹ Cr)", line=dict(color="#DC2626", width=3, dash="dash")))
        fig_roi.update_layout(height=260, margin=dict(l=15, r=15, t=20, b=15), yaxis_title="₹ Crores", paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC")
        st.plotly_chart(fig_roi, use_container_width=True)

        grid_inventory = st.text_area(
            "Aging Pipe Asset Register",
            value=(
                f"{chosen_segment} | Width: {chosen_pipe_width}mm | Material: {chosen_pipe_type} | Age: {chosen_pipe_age} yrs\n"
                "Main Reservoir to Valve A | Width: 900mm | Material: Prestressed Concrete | Age: 28 yrs\n"
                "Valve B to Madhapur Sector 4 | Width: 450mm | Material: Ductile Iron | Age: 19 yrs\n"
                "East Ring Main to Gachibowli | Width: 500mm | Material: Galvanized Steel | Age: 14 yrs"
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
        st.dataframe(hist_df[["Timestamp", "Source", "Segment", "Pipe_Spec", "Severity", "NRW_Saved_INR_Hr"]], use_container_width=True)
        st.download_button(
            "⬇️ Export Municipal Incident Audit (CSV)",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name="hydroguard_municipal_audit.csv",
            mime="text/csv",
        )
        for i, row in enumerate(st.session_state.dispatch_history, 1):
            with st.expander(f"Work Order #{i} | {row['Pipe_Spec']} — {row['Segment']} ({row['Timestamp']})"):
                st.code(row["Ticket"], language="text")