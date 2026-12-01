import plotly.graph_objects as go

# 1. CITY WATER ZONES & PIPE MATERIAL OPTIONS
PIPE_SEGMENTS = {
    "Valve A and Valve B (Hospital Main Pipe)": {
        "nodes": ("Valve A", "Valve B"),
        "zone": "Zone 1: Central Hospital Area",
        "households": 4200,
    },
    "Main Reservoir to Valve A (Main Supply Pipe)": {
        "nodes": ("Main Reservoir", "Valve A"),
        "zone": "Zone 0: Main Water Tank Line",
        "households": 11500,
    },
    "Valve B to Madhapur Sector 4": {
        "nodes": ("Valve B", "Madhapur Sector 4"),
        "zone": "Zone 2: Madhapur Homes",
        "households": 6800,
    },
    "East Ring Backup to Gachibowli Hub": {
        "nodes": ("East Ring Backup", "Gachibowli Hub"),
        "zone": "Zone 3: Gachibowli Offices & Homes",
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


# 2. LIVE PRESSURE & WATER SPEED METERS
def build_scada_gauges(
    is_burst: bool,
    is_isolated: bool,
    pressure_bar: float,
    flow_lpm: float,
) -> go.Figure:
    disp_pressure = pressure_bar if (is_burst and not is_isolated) else (4.35 if is_isolated else 4.80)
    disp_flow = flow_lpm if (is_burst and not is_isolated) else (340.0 if is_isolated else 310.0)
    hospital_val = 4.15 if is_burst else 4.25

    fig = go.Figure()
    fig.add_trace(
        go.Indicator(
            mode="gauge+number+delta",
            value=disp_pressure,
            delta={"reference": 4.8, "valueformat": ".2f"},
            title={"text": "Main Pipe Pressure (Bar)", "font": {"size": 13, "color": "#0F172A"}},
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
            title={"text": "Water Speed (Litres/min)", "font": {"size": 13, "color": "#0F172A"}},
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
            title={"text": "Hospital Water Pressure", "font": {"size": 13, "color": "#0F172A"}},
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


# 3. INTERACTIVE CITY PIPE NETWORK MAP
def build_digital_twin_map(
    breached_segment: str | None,
    isolated: bool,
    pipe_type: str,
    pipe_width_mm: int,
    pipe_age: int,
) -> go.Figure:
    nodes = {
        "Main Reservoir": {"pos": (0.0, 2.2), "role": "Main City Water Tank", "p": "5.2 Bar"},
        "Valve A": {"pos": (2.0, 3.0), "role": "Hospital Junction Valve", "p": "4.8 Bar"},
        "District Hospital": {"pos": (4.0, 3.9), "role": "Hospital (24x7 Priority)", "p": "4.2 Bar"},
        "Valve B": {"pos": (4.0, 2.0), "role": "Area Control Valve", "p": "4.5 Bar"},
        "East Ring Backup": {"pos": (2.0, 0.7), "role": "Backup Water Pipe", "p": "4.6 Bar"},
        "Madhapur Sector 4": {"pos": (6.2, 2.5), "role": "Residential Area", "p": "3.9 Bar"},
        "Gachibowli Hub": {"pos": (6.2, 0.7), "role": "Offices & Homes", "p": "4.0 Bar"},
    }

    edges = [
        ("Main Reservoir", "Valve A", "Main Supply Pipe"),
        ("Main Reservoir", "East Ring Backup", "Backup Supply Pipe"),
        ("Valve A", "District Hospital", "Hospital Protected Pipe"),
        ("Valve A", "Valve B", "Hospital Main Pipe"),
        ("East Ring Backup", "Valve B", "Emergency Backup Link"),
        ("Valve B", "Madhapur Sector 4", "Madhapur Area Pipe"),
        ("East Ring Backup", "Gachibowli Hub", "Gachibowli Area Pipe"),
    ]

    breached_pair = set(PIPE_SEGMENTS[breached_segment]["nodes"]) if breached_segment else set()
    fig = go.Figure()

    for u, v, role in edges:
        x0, y0 = nodes[u]["pos"]
        x1, y1 = nodes[v]["pos"]
        is_hit = bool(breached_pair) and ({u, v} == breached_pair)

        if is_hit and not isolated:
            color, width, dash = "#DC2626", 7, "dash"
            spec_txt = f"PIPE BROKEN! | {pipe_width_mm}mm {pipe_type} ({pipe_age} yrs old)"
        elif is_hit and isolated:
            color, width, dash = "#D97706", 5, "dot"
            spec_txt = f"VALVE CLOSED FOR REPAIR | {pipe_width_mm}mm {pipe_type}"
        elif {u, v} == {"Valve A", "District Hospital"}:
            color, width, dash, spec_txt = "#059669", 6, "solid", "HOSPITAL WATER PROTECTED"
        elif is_isolated and {u, v} == {"East Ring Backup", "Valve B"}:
            color, width, dash, spec_txt = "#2563EB", 5, "solid", "BACKUP WATER ROUTE ON"
        else:
            color, width, dash, spec_txt = "#94A3B8", 3.5, "solid", f"{role} | Working Fine"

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
        nx_hover.append(f"<b>{name}</b><br>{attr['role']}<br>Normal Pressure: {attr['p']}")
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