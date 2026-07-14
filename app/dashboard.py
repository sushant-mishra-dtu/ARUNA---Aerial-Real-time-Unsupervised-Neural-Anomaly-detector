"""ARUNA live operations console (Streamlit).

Polls the detector's state file (written at 10 Hz) and renders the live picture:
status banner, true-vs-reported flight path, anomaly-score timeline, per-channel
attribution, telemetry, a simulated automated response, and the edge-footprint
panel.  Attack buttons write the control file the publisher polls.

The dashboard is a *viewer* — it runs no model.  It reads the same decoupled
state file a real ground station would, which is why the whole pipeline would
work unchanged against live hardware.

Run: ``streamlit run app/dashboard.py``  (or ``scripts/run_dashboard.ps1``)
"""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def load_config() -> dict:
    import yaml

    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


CFG = load_config()
STATE_PATH = REPO_ROOT / CFG["paths"]["detector_state"]
CONTROL_PATH = REPO_ROOT / CFG["paths"]["publisher_control"]
FOOTPRINT_PATH = REPO_ROOT / "artifacts" / "edge_footprint.json"
STALE_AFTER_S = 2.0

TIER_STYLE = {
    "NOMINAL": {"color": "#16c60c", "label": "● NOMINAL", "sub": "All channels within trained envelope"},
    "SUSPICIOUS": {"color": "#ffb000", "label": "▲ SUSPICIOUS", "sub": "Reconstruction error above threshold"},
    "CONFIRMED": {"color": "#ff3b3b", "label": "■ INTRUSION DETECTED", "sub": "Confirmed anomaly — response engaged"},
}
CHANNEL_ORDER = ["gps", "motion", "power", "link", "protocol"]

RESPONSE = {
    "gps": "NAV — GPS flagged untrusted. Recommend INS / dead-reckoning hold and Return-To-Launch.",
    "motion": "DYNAMICS — implausible motion. Cross-checking IMU against GPS solution.",
    "power": "POWER — anomalous power signature. Monitoring for tamper / brownout.",
    "link": "LINK — flood detected. Throttling ingest and rejecting out-of-spec packets.",
    "protocol": "TELEMETRY — stale / replayed frames. Rejecting frozen sequence; requesting fresh fix.",
}


# ---------------------------------------------------------------------------
# Page setup + theme
# ---------------------------------------------------------------------------

st.set_page_config(page_title="ARUNA Console", layout="wide", page_icon="🛰")

st.markdown(
    """
    <style>
      .stApp { background: #0a0e14; }
      html, body, [class*="css"] { font-family: 'JetBrains Mono','Consolas',monospace; }
      .block-container { padding-top: 1.2rem; padding-bottom: 1rem; max-width: 1500px; }
      h1,h2,h3,h4 { color:#e6edf3; letter-spacing:.02em; }
      .aruna-banner { border-radius:10px; padding:18px 26px; margin:6px 0 14px;
                      font-weight:700; border:1px solid rgba(255,255,255,.08); }
      .aruna-panel { background:#121822; border:1px solid #1e2733; border-radius:10px;
                     padding:14px 16px; height:100%; }
      .aruna-metric { background:#121822; border:1px solid #1e2733; border-radius:8px;
                      padding:10px 14px; text-align:center; }
      .aruna-metric .v { font-size:1.55rem; font-weight:700; color:#e6edf3; }
      .aruna-metric .k { font-size:.72rem; color:#7d8896; text-transform:uppercase; letter-spacing:.08em; }
      .aruna-resp { background:#1a0f10; border:1px solid #ff3b3b55; border-left:4px solid #ff3b3b;
                    border-radius:8px; padding:12px 16px; color:#ffb4b4; }
      .aruna-note { color:#5a6672; font-size:.76rem; }
      .stButton>button { width:100%; font-family:inherit; font-weight:600; border-radius:8px;
                         border:1px solid #2a3644; background:#161d28; color:#c9d1d9; }
      .stButton>button:hover { border-color:#3aa0ff; color:#fff; }
    </style>
    """,
    unsafe_allow_html=True,
)


def read_state() -> tuple[dict | None, bool]:
    """Return (state, is_stale). Stale if the file is missing or older than 2 s."""
    try:
        mtime = STATE_PATH.stat().st_mtime
        with open(STATE_PATH) as f:
            return json.load(f), (time.time() - mtime) > STALE_AFTER_S
    except (FileNotFoundError, json.JSONDecodeError):
        return None, True


def write_attack(name: str | None) -> None:
    from aruna.sim.control import write_control

    write_control(CONTROL_PATH, name)


@st.cache_data
def load_footprint() -> dict | None:
    try:
        with open(FOOTPRINT_PATH) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------------------
# Header + attack controls (top level → clicks write the control file)
# ---------------------------------------------------------------------------

st.markdown("## 🛰 ARUNA — Telemetry Intrusion Detection Console")
st.markdown(
    "<span class='aruna-note'><b>A</b>erial <b>R</b>eal-time <b>U</b>nsupervised "
    "<b>N</b>eural <b>A</b>nomaly-detector &nbsp;·&nbsp; unsupervised LSTM-autoencoder IDS on a "
    "live MAVLink-style telemetry link. Airframe & link are simulated; the detector, attacks, "
    "and pipeline are real and would run unchanged on hardware.</span>",
    unsafe_allow_html=True,
)

ctrl = st.columns([1, 1, 1, 1, 3])
if ctrl[0].button("🛰 GPS Spoof"):
    write_attack("gps_spoof")
if ctrl[1].button("📡 Packet Flood"):
    write_attack("packet_flood")
if ctrl[2].button("⟳ Replay"):
    write_attack("replay")
if ctrl[3].button("✓ Clear"):
    write_attack(None)


# ---------------------------------------------------------------------------
# Live section (self-refreshing fragment)
# ---------------------------------------------------------------------------

if "tele_hist" not in st.session_state:
    st.session_state.tele_hist = deque(maxlen=200)
    st.session_state.last_t = None


@st.fragment(run_every=0.5)
def live_view() -> None:
    state, stale = read_state()

    if state is None:
        st.info("Waiting for detector state… start the detector and publisher "
                "(`scripts/run_detector.ps1`, `scripts/run_sim.ps1`).")
        return
    if stale:
        st.warning("⚠ Detector state is stale — is the detector still running?")

    tier = state["tier"]
    ts = TIER_STYLE[tier]
    attack_note = ""
    if state.get("attack_active"):
        lat = state.get("detection_latency_s")
        attack_note = f" &nbsp;|&nbsp; ground-truth: {state['attack_type']}" + (
            f", detected in {lat}s" if lat is not None else ""
        )

    # --- Status banner ---
    st.markdown(
        f"<div class='aruna-banner' style='background:{ts['color']}1a;border-color:{ts['color']}55;"
        f"color:{ts['color']}'>"
        f"<span style='font-size:1.5rem'>{ts['label']}</span> &nbsp; "
        f"<span style='color:#c9d1d9;font-weight:400'>{ts['sub']}{attack_note}</span></div>",
        unsafe_allow_html=True,
    )

    # --- Metric row ---
    m = st.columns(5)
    metrics = [
        ("score", f"{state['score']:.3f}"),
        ("threshold", f"{state['threshold']:.3f}"),
        ("top channel", state["top_channel"].upper() if tier != "NOMINAL" else "—"),
        ("detect latency", f"{state['detection_latency_s']}s" if state.get("detection_latency_s") is not None else "—"),
        ("inference", f"{state['inference_ms']:.1f} ms"),
    ]
    for col, (k, v) in zip(m, metrics, strict=True):
        col.markdown(f"<div class='aruna-metric'><div class='v'>{v}</div><div class='k'>{k}</div></div>",
                     unsafe_allow_html=True)

    # --- Accumulate telemetry history for sparklines ---
    if state["t"] != st.session_state.last_t:
        st.session_state.tele_hist.append({"t": state["t"], **state["telemetry"]})
        st.session_state.last_t = state["t"]

    trail = state.get("trail", [])

    # --- Map + score timeline ---
    left, right = st.columns([1, 1])
    with left:
        st.markdown("##### Flight path — true (green) vs reported (red)")
        _render_map(trail, state)
    with right:
        st.markdown("##### Anomaly score")
        _render_score(trail, state)

    # --- Attribution + telemetry ---
    left2, right2 = st.columns([1, 1])
    with left2:
        st.markdown("##### Per-channel attribution")
        _render_attribution(state)
    with right2:
        st.markdown("##### Telemetry")
        _render_telemetry()

    # --- Automated response (Differentiator #1) ---
    if tier == "CONFIRMED":
        chan = state["top_channel"]
        st.markdown(
            f"<div class='aruna-resp'><b>⚙ AUTOMATED RESPONSE — SIMULATED ADVISORY</b><br>"
            f"{RESPONSE.get(chan, 'Anomaly confirmed — operator review advised.')}<br>"
            f"<span class='aruna-note'>Advisory logic only — not commanding a real airframe.</span>"
            f"</div>",
            unsafe_allow_html=True,
        )


def _render_map(trail: list, state: dict) -> None:
    if len(trail) < 2:
        st.caption("gathering path…")
        return
    true_path = [[r[2], r[1]] for r in trail]   # [lon, lat]
    rep_path = [[r[4], r[3]] for r in trail]
    layers = [
        pdk.Layer("PathLayer", data=[{"path": true_path}], get_path="path",
                  get_color=[22, 198, 12], width_min_pixels=3),
        pdk.Layer("PathLayer", data=[{"path": rep_path}], get_path="path",
                  get_color=[255, 59, 59], width_min_pixels=3),
    ]
    view = pdk.ViewState(latitude=state["true_lat"], longitude=state["true_lon"], zoom=13.5, pitch=0)
    st.pydeck_chart(
        pdk.Deck(layers=layers, initial_view_state=view, map_style=None),
        width="stretch",
    )


def _render_score(trail: list, state: dict) -> None:
    if not trail:
        st.caption("gathering scores…")
        return
    t = [r[0] for r in trail]
    scores = [r[5] for r in trail]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=scores, mode="lines", line=dict(color="#3aa0ff", width=2),
                             name="score"))
    fig.add_hline(y=state["threshold"], line=dict(color="#ffb000", dash="dash"),
                  annotation_text="threshold", annotation_font_color="#ffb000")
    fig.add_hline(y=state["confirm_threshold"], line=dict(color="#ff3b3b", dash="dot"),
                  annotation_text="confirm", annotation_font_color="#ff3b3b")
    _style(fig, height=260, ytitle="window MSE")
    fig.update_yaxes(type="log")
    st.plotly_chart(fig, width="stretch", key="score_chart")


def _render_attribution(state: dict) -> None:
    attr = state.get("attribution", {})
    chans = [c for c in CHANNEL_ORDER if c in attr]
    vals = [max(attr[c], 0.0) for c in chans]
    top = state["top_channel"]
    colors = ["#ff3b3b" if (c == top and state["tier"] != "NOMINAL") else "#3a4657" for c in chans]
    fig = go.Figure(go.Bar(x=vals, y=[c.upper() for c in chans], orientation="h",
                           marker_color=colors))
    _style(fig, height=260, ytitle="")
    fig.update_xaxes(title="excess reconstruction error")
    st.plotly_chart(fig, width="stretch", key="attr_chart")


def _render_telemetry() -> None:
    hist = list(st.session_state.tele_hist)
    if len(hist) < 2:
        st.caption("gathering telemetry…")
        return
    t = [h["t"] for h in hist]
    fields = [("groundspeed", "#00d977"), ("alt", "#3aa0ff"),
              ("msg_rate", "#ffb000"), ("battery_voltage", "#c98bff")]
    fig = go.Figure()
    for name, color in fields:
        if name in hist[-1]:
            fig.add_trace(go.Scatter(x=t, y=[h.get(name) for h in hist], mode="lines",
                                     name=name, line=dict(color=color, width=1.6)))
    _style(fig, height=260, ytitle="")
    fig.update_layout(legend=dict(orientation="h", y=-0.25, font=dict(size=9)))
    st.plotly_chart(fig, width="stretch", key="tele_chart")


def _style(fig: go.Figure, *, height: int, ytitle: str) -> None:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0d1420",
        font=dict(color="#c9d1d9", family="monospace", size=11), showlegend=False,
    )
    fig.update_xaxes(gridcolor="#1e2733", zerolinecolor="#1e2733")
    fig.update_yaxes(gridcolor="#1e2733", zerolinecolor="#1e2733", title=ytitle)


live_view()


# ---------------------------------------------------------------------------
# Edge footprint panel (static)
# ---------------------------------------------------------------------------

st.markdown("---")
st.markdown("#### ⚡ Edge Footprint")
fp = load_footprint()
if fp is None:
    st.caption("Run `python -m aruna.quantize` to generate the edge-footprint report.")
else:
    e = st.columns(5)
    cells = [
        ("params", f"{fp['n_params']:,}"),
        ("float32", f"{fp['float32_size_kb']} KB"),
        ("int8", f"{fp['int8_size_kb']} KB  (−{fp['size_reduction_pct']:.0f}%)"),
        ("ONNX latency", f"{fp['onnx_latency_ms']['mean']} ms"),
        ("real-time headroom", f"{fp['realtime_headroom_x']}×"),
    ]
    for col, (k, v) in zip(e, cells, strict=True):
        col.markdown(f"<div class='aruna-metric'><div class='v'>{v}</div><div class='k'>{k}</div></div>",
                     unsafe_allow_html=True)
    st.markdown(
        f"<span class='aruna-note'>int8 model is {fp['int8_size_kb']} KB and runs in "
        f"{fp['onnx_latency_ms']['mean']} ms/window vs a {fp['telemetry_budget_ms']:.0f} ms telemetry "
        f"budget — {fp['realtime_headroom_x']}× headroom. This is the footprint we'd carry to an "
        f"MCU/FPGA. <b>Hardware deployment is future work — nothing here runs on silicon.</b></span>",
        unsafe_allow_html=True,
    )
