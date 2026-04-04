from __future__ import annotations

import html
import time
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import load_demo_data, load_uploaded_csv
from src.detection import MissionContext, analyze_mission, get_mission_profile_config
from src.exporter import alerts_to_csv_bytes, results_to_json_bytes
from src.playbook import build_playbook, calculate_playbook_penalty, extract_threat_keys
from src.simulation import simulate_attack
from src.visual_integrity import analyze_visual_integrity


st.set_page_config(
    page_title="Drone Pre-Flight Cybersecurity Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

KNOWN_OPERATORS = {"OP-17", "OP-22"}
SEVERITY_META = {
    "high": {"label": "Critical", "badge": "CRITICAL", "color": "#ef4444", "icon": "▲"},
    "medium": {"label": "Warning", "badge": "WARNING", "color": "#f59e0b", "icon": "■"},
    "low": {"label": "Info", "badge": "INFO", "color": "#22c55e", "icon": "●"},
}


def main() -> None:
    apply_app_theme()
    initialize_session_state()

    st.markdown('<div class="app-shell">', unsafe_allow_html=True)
    render_header()
    mission_context = render_mission_sidebar()
    telemetry = render_top_control_bar(mission_context)

    if telemetry is None:
        render_empty_state()
        st.markdown("</div>", unsafe_allow_html=True)
        return

    baseline_telemetry = st.session_state["telemetry"]
    baseline_alerts, baseline_summary = analyze_dataset(baseline_telemetry, mission_context)
    visual_result = get_visual_integrity_result(baseline_telemetry, mission_context)
    baseline_summary = apply_visual_risk_adjustment(baseline_summary, visual_result)
    baseline_actions = build_playbook(extract_threat_keys(baseline_alerts, visual_result))
    baseline_summary = apply_playbook_risk_adjustment(baseline_summary, baseline_actions)
    simulated_telemetry = st.session_state.get("simulated_telemetry")
    simulated_alerts = pd.DataFrame()
    simulated_summary: dict[str, Any] | None = None
    simulated_actions: list[dict] = []

    if simulated_telemetry is not None:
        simulated_alerts, simulated_summary = analyze_dataset(simulated_telemetry, mission_context)
        simulated_summary = apply_visual_risk_adjustment(simulated_summary, visual_result)
        simulated_actions = build_playbook(extract_threat_keys(simulated_alerts, visual_result))
        simulated_summary = apply_playbook_risk_adjustment(simulated_summary, simulated_actions)

    active_summary = baseline_summary
    active_alerts = baseline_alerts
    active_telemetry = baseline_telemetry
    active_actions = baseline_actions
    active_view_label = "Normal View"
    if simulated_summary is not None:
        active_view_label = render_simulation_view_switcher(
            baseline_summary,
            baseline_alerts,
            baseline_telemetry,
            simulated_summary,
            simulated_alerts,
            simulated_telemetry,
        )
        if active_view_label == "Attack Simulation":
            active_summary = simulated_summary
            active_alerts = simulated_alerts
            active_telemetry = simulated_telemetry
            active_actions = simulated_actions

    st.divider()
    render_mission_status_banner(active_summary)
    render_mission_explanation_summary(active_summary, active_alerts, active_actions)
    render_kpi_strip(active_summary, active_alerts, active_telemetry)
    render_alert_center(active_alerts)

    st.divider()
    render_dashboard_grid(active_telemetry, active_alerts, active_view_label)

    st.divider()
    render_visual_integrity_section(baseline_telemetry, mission_context, visual_result)

    st.divider()
    render_response_playbook(active_actions)

    st.divider()
    render_replay_section(active_telemetry, active_alerts)

    st.divider()
    render_export_section(active_summary, active_alerts)
    st.markdown("</div>", unsafe_allow_html=True)


def initialize_session_state() -> None:
    st.session_state.setdefault("telemetry", None)
    st.session_state.setdefault("simulated_telemetry", None)
    st.session_state.setdefault("simulation_notes", [])
    st.session_state.setdefault("visual_integrity_result", None)
    st.session_state.setdefault("view_mode", "Normal View")


def render_header() -> None:
    st.markdown(
        """
        <div class="hero-panel">
            <div class="eyebrow">Pre-Flight Cyber Assessment Cell</div>
            <div class="hero-rule"></div>
            <h1>Drone Pre-Flight Cybersecurity Assistant</h1>
            <p>
                Screen telemetry for navigation tampering, operator anomalies, and command abuse before mission launch.
                The interface is structured like a tactical mission-control review surface: disciplined, compact, and high-trust.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_mission_sidebar() -> MissionContext:
    with st.sidebar:
        st.markdown("## Mission Setup")
        st.caption("Configure the sortie profile here. Telemetry operations remain in the main console.")

        with st.container(border=True):
            st.markdown('<div class="sidebar-section-label">Aircraft & Control</div>', unsafe_allow_html=True)
            drone_id = st.text_input("Aircraft ID", value="DRN-204")
            operator_id = st.text_input("Operator Call Sign", value="OP-17")
            mission_type = st.selectbox(
                "Mission Profile",
                ["Reconnaissance", "Infrastructure Inspection", "Delivery", "Emergency Response"],
            )
            st.markdown('<div class="sidebar-section-label">Launch Parameters</div>', unsafe_allow_html=True)
            battery_level = st.slider("Battery Reserve (%)", 0, 100, 76)
            location = st.text_input("Mission Sector", value="Indianapolis Test Corridor")

            if battery_level < 30:
                st.markdown('<div class="status-pill warning">Reserve below mission threshold</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="status-pill safe">Reserve cleared for review</div>', unsafe_allow_html=True)

        with st.expander("Advanced Settings", expanded=False):
            st.caption("Reference-only controls for operator policy and mission-specific screening rules.")
            st.text_input("Approved Operator Roster", value=", ".join(sorted(KNOWN_OPERATORS)), disabled=True)
            st.text_input("Threat Engine Mode", value="Rule-Based Screening", disabled=True)

    return MissionContext(
        drone_id=drone_id,
        operator_id=operator_id,
        mission_type=mission_type,
        battery_level=battery_level,
        location=location,
    )


def render_top_control_bar(mission_context: MissionContext) -> pd.DataFrame | None:
    st.markdown("### Mission Status")
    st.caption("Load telemetry, stage a demo sortie, or inject a simulated compromise from one controlled action strip.")

    with st.container(border=True):
        upload_col, demo_col, simulate_col, status_col = st.columns([1.8, 1, 1, 1.2])

        with upload_col:
            upload = st.file_uploader("Telemetry CSV", type=["csv"], label_visibility="visible")
            if upload is not None:
                try:
                    st.session_state["telemetry"] = load_uploaded_csv(upload)
                    clear_simulation_state()
                except ValueError as error:
                    st.error(str(error))
                    return None

        with demo_col:
            st.caption("Demo sortie")
            if st.button("Load Demo", use_container_width=True):
                st.session_state["telemetry"] = load_demo_data()
                clear_simulation_state()

        with simulate_col:
            st.caption("Threat inject")
            disabled = st.session_state.get("telemetry") is None
            if st.button("Simulate Attack", type="primary", use_container_width=True, disabled=disabled):
                attacked_telemetry, anomalies = simulate_attack(st.session_state["telemetry"])
                st.session_state["simulated_telemetry"] = attacked_telemetry
                st.session_state["simulation_notes"] = anomalies
                st.session_state["view_mode"] = "Attack Simulation"

        with status_col:
            st.caption("Console state")
            if st.session_state.get("simulated_telemetry") is not None:
                st.markdown('<div class="status-pill danger">Simulation active</div>', unsafe_allow_html=True)
            elif st.session_state.get("telemetry") is not None:
                st.markdown('<div class="status-pill safe">Telemetry staged</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="status-pill neutral">Awaiting ingest</div>', unsafe_allow_html=True)

    telemetry = st.session_state.get("telemetry")
    profile = get_mission_profile_config(mission_context.mission_type)
    overview_col, threshold_col = st.columns([1.15, 1])
    with overview_col:
        st.markdown(
            f"""
            <div class="soft-panel command-panel">
                <div class="panel-title">Mission Profile</div>
                <div class="metric-pill neutral">{mission_context.mission_type.upper()}</div>
                <p class="panel-copy">{profile["description"]}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with threshold_col:
        st.markdown(
            """
            <div class="soft-panel command-panel">
                <div class="panel-title">Profile Effects</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for note in profile["threshold_notes"]:
            st.caption(f"• {note}")

    if telemetry is not None:
        with st.expander("Telemetry Preview", expanded=False):
            st.caption("Normalized telemetry after validation and derived field generation.")
            st.dataframe(telemetry, use_container_width=True, hide_index=True)
    return telemetry


def clear_simulation_state() -> None:
    st.session_state["simulated_telemetry"] = None
    st.session_state["simulation_notes"] = []
    st.session_state["view_mode"] = "Normal View"


def analyze_dataset(telemetry: pd.DataFrame, mission_context: MissionContext) -> tuple[pd.DataFrame, dict]:
    approved_operators = set(KNOWN_OPERATORS)
    approved_operators.add(mission_context.operator_id)
    return analyze_mission(telemetry, mission_context, known_operators=approved_operators)


def get_visual_integrity_result(telemetry: pd.DataFrame, mission_context: MissionContext) -> dict | None:
    image_file = st.session_state.get("visual_integrity_image")
    if image_file is None:
        st.session_state["visual_integrity_result"] = None
        return None
    result = analyze_visual_integrity(image_file.getvalue(), telemetry, mission_context, image_name=image_file.name)
    st.session_state["visual_integrity_result"] = result
    return result


def apply_visual_risk_adjustment(summary: dict, visual_result: dict | None) -> dict:
    adjusted_summary = summary.copy()
    adjusted_summary["visual_integrity"] = visual_result
    adjusted_summary["visual_penalty"] = 0
    if visual_result is None or visual_result["consistency"] != "Mismatch":
        return adjusted_summary

    penalty = 18 if visual_result["severity"] == "critical" else 10
    adjusted_score = max(0, min(100, adjusted_summary["score"] + penalty))
    adjusted_summary["score"] = adjusted_score
    adjusted_summary["visual_penalty"] = penalty
    adjusted_summary["score_explanation"] = (
        adjusted_summary["score_explanation"]
        + f" Visual integrity mismatch added a {penalty}-point {visual_result['severity']} penalty."
    )
    if adjusted_score >= 70:
        adjusted_summary["label"] = "HIGH"
    elif adjusted_score >= 35:
        adjusted_summary["label"] = "MEDIUM"
    else:
        adjusted_summary["label"] = "LOW"
    return adjusted_summary


def apply_playbook_risk_adjustment(summary: dict, actions: list[dict]) -> dict:
    adjusted_summary = summary.copy()
    adjusted_summary["playbook_actions"] = actions
    adjusted_summary["base_score"] = adjusted_summary["score"]
    adjusted_summary["playbook_penalty"] = calculate_playbook_penalty(actions)
    adjusted_summary["final_score"] = min(adjusted_summary["base_score"] + adjusted_summary["playbook_penalty"], 100)
    adjusted_summary["score"] = adjusted_summary["final_score"]
    adjusted_summary["label"] = get_mission_posture_label(adjusted_summary["final_score"])
    adjusted_summary["score_explanation"] = (
        adjusted_summary["score_explanation"]
        + " Final mission risk includes both detected threat severity and the seriousness of required response actions."
    )
    return adjusted_summary


def get_mission_posture_label(score: int) -> str:
    if score <= 24:
        return "LOW"
    if score <= 49:
        return "GUARDED"
    if score <= 74:
        return "ELEVATED"
    return "CRITICAL"


def render_empty_state() -> None:
    st.markdown(
        """
        <div class="empty-state">
            <h3>No telemetry loaded</h3>
            <p>Upload a mission CSV or load the bundled demo dataset to begin cybersecurity screening.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_simulation_view_switcher(
    baseline_summary: dict,
    baseline_alerts: pd.DataFrame,
    baseline_telemetry: pd.DataFrame,
    simulated_summary: dict,
    simulated_alerts: pd.DataFrame,
    simulated_telemetry: pd.DataFrame,
) -> str:
    st.markdown("### Simulation View")
    st.caption("Switch between the clean mission baseline and the injected attack scenario to compare how the threat posture changes.")

    selected_view = st.radio(
        "View Mode",
        ["Normal View", "Attack Simulation"],
        horizontal=True,
        label_visibility="collapsed",
        key="view_mode",
    )

    new_anomalies = sorted(set(simulated_alerts["alert_type"].dropna().tolist()) - set(baseline_alerts["alert_type"].dropna().tolist()))
    anomaly_delta = count_telemetry_anomalies(simulated_alerts, simulated_telemetry) - count_telemetry_anomalies(baseline_alerts, baseline_telemetry)
    delta_cards = [
        ("Risk Score Delta", f"{simulated_summary['score'] - baseline_summary['score']:+d}", "#b85b5b", "Final score change"),
        ("Alert Delta", f"{len(simulated_alerts) - len(baseline_alerts):+d}", "#c89a4b", "Net alert increase"),
        ("Telemetry Anomalies", f"{anomaly_delta:+d}", "#6ea4c9", "Flagged mission log rows"),
    ]
    for column, (title, value, accent, subtitle) in zip(st.columns(3), delta_cards):
        column.markdown(metric_card(title, value, accent, subtitle), unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="mission-summary-panel">
            <div class="panel-title">What Changed</div>
            <p class="panel-copy">
                Attack simulation injected {len(st.session_state.get("simulation_notes", []))} compromise patterns.
                New or elevated anomaly types: {", ".join(new_anomalies) if new_anomalies else "no new types, but severity increased"}.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return selected_view


def render_mission_status_banner(summary: dict) -> None:
    status_copy = {
        "LOW": "MISSION STATUS: STABLE — NO ACTIVE THREATS",
        "GUARDED": "MISSION STATUS: GUARDED — MONITORING REQUIRED",
        "ELEVATED": "MISSION STATUS: ELEVATED RISK — OPERATOR ATTENTION REQUIRED",
        "CRITICAL": "MISSION STATUS: CRITICAL — IMMEDIATE ACTION REQUIRED",
    }
    tone_class = {
        "LOW": "safe",
        "GUARDED": "warning",
        "ELEVATED": "warning",
        "CRITICAL": "danger",
    }
    posture = summary["label"]
    playbook_count = len(summary.get("playbook_actions", []))
    st.markdown(
        f"""
        <div class="mission-banner {tone_class[posture]}">
            <span class="mission-banner-text">{status_copy[posture]}</span>
            <span class="mission-banner-meta">FINAL SCORE {summary.get("final_score", summary["score"])} | PLAYBOOK ACTIONS {playbook_count}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def count_telemetry_anomalies(alerts: pd.DataFrame, telemetry: pd.DataFrame) -> int:
    if alerts is None or telemetry is None or alerts.empty or telemetry.empty:
        return 0
    if "timestamp" not in alerts.columns or "timestamp" not in telemetry.columns:
        return 0
    flagged_timestamps = set(alerts["timestamp"].dropna().tolist())
    return int(telemetry["timestamp"].isin(flagged_timestamps).sum())


def render_mission_explanation_summary(summary: dict, alerts: pd.DataFrame, actions: list[dict]) -> None:
    posture_reason = {
        "LOW": "Mission risk remains low because the threat engine has not identified material anomalies that would block launch.",
        "GUARDED": "Mission risk is guarded because a limited set of issues requires monitoring before launch approval.",
        "ELEVATED": "Mission risk is elevated because multiple anomalies or response burdens require operator attention before mission execution.",
        "CRITICAL": "Mission risk is critical because severe detections and required response actions indicate the mission should not proceed without intervention.",
    }[summary["label"]]

    key_threats = "no active threats"
    if alerts is not None and not alerts.empty and "alert_type" in alerts.columns:
        unique_alerts = list(dict.fromkeys(alerts["alert_type"].dropna().astype(str).tolist()))
        key_threats = ", ".join(unique_alerts[:3])

    recommended_actions = "No immediate response actions are required."
    if actions:
        action_titles = [action["action"] for action in actions[:2]]
        recommended_actions = "Recommended actions: " + "; ".join(action_titles) + "."

    summary_text = (
        f"{posture_reason} Key detected threats: {key_threats}. "
        f"{recommended_actions}"
    )

    st.markdown(
        f"""
        <div class="mission-summary-panel">
            <div class="panel-title">Mission Explanation Summary</div>
            <p class="panel-copy">{summary_text}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_strip(summary: dict, alerts: pd.DataFrame, telemetry: pd.DataFrame) -> None:
    st.markdown("### Threat Posture")
    st.caption("Command-panel indicators summarize mission readiness, cyber posture, and telemetry coverage at a glance.")
    st.caption(summary["score_explanation"])

    score_color = {
        "LOW": "#22c55e",
        "GUARDED": "#f59e0b",
        "ELEVATED": "#f97316",
        "CRITICAL": "#ef4444",
    }[summary["label"]]
    cards = [
        ("Base Risk Score", str(summary.get("base_score", summary["score"])), "#7f8c8d", "Detection-driven mission risk"),
        ("Playbook Impact", f"+{summary.get('playbook_penalty', 0)}", "#60a5fa", "Operator response penalty"),
        ("Final Mission Risk", str(summary.get("final_score", summary["score"])), score_color, "Combined risk outcome"),
        ("Mission Posture", summary["label"], score_color, "Dynamic mission status"),
    ]
    secondary_cards = [
        ("Total Alerts", str(len(alerts)), "#7f8c8d", "Detected anomalies and policy violations"),
        ("Telemetry Rows", str(len(telemetry)), "#8892a0", "Validated telemetry records"),
    ]
    visual_result = summary.get("visual_integrity")
    if visual_result is not None:
        secondary_cards.append(
            ("Visual Match Status", visual_result["consistency"], {"Match": "#4e9f6e", "Mismatch": "#b85b5b", "Advisory": "#c79a47"}[visual_result["consistency"]], "Sensor verification posture")
        )

    for column, (title, value, accent, subtitle) in zip(st.columns(4), cards):
        column.markdown(metric_card(title, value, accent, subtitle), unsafe_allow_html=True)
    for column, (title, value, accent, subtitle) in zip(st.columns(len(secondary_cards)), secondary_cards):
        column.markdown(metric_card(title, value, accent, subtitle), unsafe_allow_html=True)

    if visual_result is not None and visual_result["consistency"] == "Mismatch":
        if visual_result["severity"] == "critical":
            st.error(
                "Visual integrity mismatch increased mission risk. "
                + visual_result["explanation"]
            )
        else:
            st.warning(
                "Visual integrity warning increased mission risk. "
                + visual_result["explanation"]
            )

    threshold_cols = st.columns(len(summary["active_thresholds"]))
    for column, (label, value) in zip(threshold_cols, summary["active_thresholds"].items()):
        column.markdown(metric_card(label, value, "#8d998f", f"{summary['mission_profile']} threshold"), unsafe_allow_html=True)


def render_alert_center(alerts: pd.DataFrame) -> None:
    st.markdown("### Risk Explanations")
    st.caption("Alerts are grouped by severity for quick triage. Expand an item for the full explanation.")

    if alerts.empty:
        st.markdown(
            """
            <div class="soft-panel">
                <div class="badge success">SAFE</div>
                <p class="panel-copy">No active cyber anomalies detected in the current mission telemetry.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    for severity in ["high", "medium", "low"]:
        grouped = alerts[alerts["severity"] == severity]
        if grouped.empty:
            continue
        meta = SEVERITY_META[severity]
        st.markdown(
            f'<div class="severity-header"><span class="severity-dot" style="background:{meta["color"]};"></span>{meta["label"]} Alerts <span class="count-tag">{len(grouped)}</span></div>',
            unsafe_allow_html=True,
        )
        for alert in grouped.itertuples():
            title = f'{meta["icon"]} {alert.alert_type} | {alert.category}'
            with st.expander(title, expanded=False):
                st.markdown(
                    f"""
                    <div class="alert-card">
                        <div class="badge" style="background:{meta["color"]}22; color:{meta["color"]}; border-color:{meta["color"]}55;">{meta["badge"]}</div>
                        <div class="alert-meta">Timestamp: {format_timestamp(alert.timestamp)} | Operator: {alert.operator_id or "N/A"} | Command: {alert.command or "N/A"}</div>
                        <div class="alert-copy">{alert.explanation}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_dashboard_grid(telemetry: pd.DataFrame, alerts: pd.DataFrame, heading: str) -> None:
    st.markdown("### Tactical Overview")
    st.caption("The map and telemetry trend share a fixed grid so the review surface stays balanced on a laptop display.")

    map_col, chart_col = st.columns(2)
    with map_col:
        st.markdown('<div class="panel-title">Tactical Map</div>', unsafe_allow_html=True)
        map_fig, map_warning = build_telemetry_map(telemetry, alerts)
        if map_warning:
            render_tactical_notice("Map degraded", map_warning, tone="warning")
        st.plotly_chart(map_fig, use_container_width=True)
    with chart_col:
        st.markdown('<div class="panel-title">Telemetry Trend</div>', unsafe_allow_html=True)
        speed_fig, speed_warning = build_speed_chart(telemetry, alerts)
        if speed_warning:
            render_tactical_notice("Feed degraded", speed_warning, tone="warning")
        st.plotly_chart(speed_fig, use_container_width=True)


def render_visual_integrity_section(
    telemetry: pd.DataFrame,
    mission_context: MissionContext,
    visual_result: dict | None,
) -> None:
    st.markdown("### Visual Integrity Check")
    st.caption("Cross-check uploaded mission imagery against telemetry and mission context using lightweight visual heuristics.")

    upload_col, result_col = st.columns([1, 1.1])
    with upload_col:
        image_file = st.file_uploader(
            "Upload Drone Image",
            type=["jpg", "jpeg", "png"],
            key="visual_integrity_image",
        )
        if image_file is None:
            st.markdown(
                """
                <div class="soft-panel">
                    <div class="badge">IMAGE</div>
                    <p class="panel-copy">Upload a drone frame to compare visible terrain with telemetry-derived mission context.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        if visual_result is None:
            visual_result = analyze_visual_integrity(
                image_file.getvalue(),
                telemetry,
                mission_context,
                image_name=image_file.name,
            )
            st.session_state["visual_integrity_result"] = visual_result
        st.image(visual_result["image"], caption="Uploaded mission image", use_container_width=True)
        st.caption("Sensor frame submitted for environment consistency validation.")

    with result_col:
        status_color = {"Match": "#22c55e", "Mismatch": "#ef4444", "Advisory": "#f59e0b"}[visual_result["consistency"]]
        metric_row = st.columns(4)
        metric_row[0].markdown(
            metric_card("Detected Environment", visual_result["detected_environment"].title(), "#8d998f", "Image heuristic result"),
            unsafe_allow_html=True,
        )
        metric_row[1].markdown(
            metric_card("Expected Context", (visual_result["expected_environment"] or "Unknown").title(), "#7f8c8d", "Telemetry expectation"),
            unsafe_allow_html=True,
        )
        metric_row[2].markdown(
            metric_card("Confidence", f"{visual_result['confidence'] * 100:.0f}%", "#7f8c8d", "Heuristic confidence"),
            unsafe_allow_html=True,
        )
        metric_row[3].markdown(
            metric_card("Consistency", visual_result["consistency"], status_color, "Visual vs telemetry result"),
            unsafe_allow_html=True,
        )

        if visual_result["consistency"] == "Mismatch":
            if visual_result["severity"] == "critical":
                st.error(f"Critical visual mismatch: {visual_result['explanation']}")
            else:
                st.warning(f"Visual mismatch warning: {visual_result['explanation']}")

        st.markdown(
            f"""
            <div class="soft-panel command-panel">
                <div class="panel-title">Sensor Interpretation</div>
                <p class="panel-copy">{visual_result["explanation"]}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if visual_result["checks"]:
            with st.expander("Consistency Inputs", expanded=False):
                for item in visual_result["checks"]:
                    st.caption(f"• {item}")


def render_response_playbook(actions: list[dict]) -> None:
    st.markdown("### Response Playbook")
    st.caption("Detected threats are translated into operator mitigation steps so the dashboard supports response, not only detection.")

    if not actions:
        st.markdown(
            """
            <div class="soft-panel">
                <div class="badge success">SAFE</div>
                <p class="panel-copy">No response actions required. Mission posture is stable.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    for action in actions:
        priority_style = {
            "critical": ("#ef4444", "CRITICAL"),
            "recommended": ("#f59e0b", "RECOMMENDED"),
            "optional": ("#60a5fa", "OPTIONAL"),
        }[action["priority"]]
        color, badge = priority_style
        with st.expander(f"{badge} | {action['action']}", expanded=action["priority"] == "critical"):
            st.markdown(
                f"""
                <div class="alert-card playbook-card">
                    <div class="badge" style="background:{color}22; color:{color}; border-color:{color}55;">{badge}</div>
                    <div class="alert-meta">Impact: {action["impact"].upper()} | Threat key: {action["threat_key"]}</div>
                    <div class="alert-copy">{action["why"]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("**Operator Steps**")
            for step in action["how"]:
                st.caption(f"• {step}")


def build_telemetry_map(telemetry: pd.DataFrame, alerts: pd.DataFrame) -> tuple[go.Figure, str | None]:
    fig = go.Figure()
    required_map_columns = {"latitude", "longitude"}
    if not required_map_columns.issubset(telemetry.columns):
        fig.update_layout(height=430, margin=dict(l=0, r=0, t=0, b=0))
        return fig, "Map unavailable: telemetry is missing latitude/longitude columns."

    map_rows = telemetry.dropna(subset=["latitude", "longitude"]).copy()
    if map_rows.empty:
        fig.update_layout(height=430, margin=dict(l=0, r=0, t=0, b=0))
        return fig, "Map unavailable: telemetry does not contain valid latitude/longitude values."

    suspicious_points = pd.DataFrame(columns=["timestamp", "alert_type"])
    # Alerts generated from pre-flight checks may not have a timestamp. Guard
    # that case before filtering or grouping so the map stays usable.
    if "timestamp" in alerts.columns and "alert_type" in alerts.columns:
        suspicious_points = (
            alerts.dropna(subset=["timestamp"])[["timestamp", "alert_type"]]
            .groupby("timestamp")["alert_type"]
            .agg(lambda values: " | ".join(sorted(set(values))))
            .reset_index()
        )

    if "timestamp" in map_rows.columns and not suspicious_points.empty:
        mapped = map_rows.merge(suspicious_points, on="timestamp", how="left")
    else:
        mapped = map_rows.copy()
        mapped["alert_type"] = pd.NA
    mapped["point_class"] = mapped["alert_type"].fillna("Normal Path")

    fig.add_trace(
        go.Scattermapbox(
            lat=map_rows["latitude"],
            lon=map_rows["longitude"],
            mode="lines",
            line={"width": 4, "color": "#3b82f6"},
            name="Normal Path",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scattermapbox(
            lat=mapped[mapped["point_class"] == "Normal Path"]["latitude"],
            lon=mapped[mapped["point_class"] == "Normal Path"]["longitude"],
            mode="markers",
            marker={"size": 9, "color": "#cbd5e1"},
            name="Normal Points",
            text=mapped[mapped["point_class"] == "Normal Path"]["command"],
        )
        )

    anomalies = mapped[mapped["point_class"] != "Normal Path"]
    if not anomalies.empty:
        fig.add_trace(
            go.Scattermapbox(
                lat=anomalies["latitude"],
                lon=anomalies["longitude"],
                mode="markers",
                marker={"size": 14, "color": "#ef4444"},
                name="Suspicious Points",
                text=anomalies["alert_type"].astype(str) + " | " + anomalies["command"].astype(str),
            )
        )

    center = {"lat": map_rows["latitude"].mean(), "lon": map_rows["longitude"].mean()}
    fig.update_layout(
        height=430,
        margin=dict(l=0, r=0, t=0, b=0),
        mapbox=dict(style="carto-darkmatter", zoom=12, center=center),
        legend=dict(orientation="h", yanchor="bottom", y=0.02, xanchor="left", x=0.01),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    if "timestamp" not in map_rows.columns:
        return fig, "Timestamp column missing: showing route geometry without anomaly time correlation."
    return fig, None


def build_speed_chart(telemetry: pd.DataFrame, alerts: pd.DataFrame) -> tuple[go.Figure, str | None]:
    fig = go.Figure()
    if "speed_mps" not in telemetry.columns:
        fig.update_layout(height=430, margin=dict(l=0, r=0, t=0, b=0))
        return fig, "Speed chart unavailable: telemetry is missing the speed column."

    chart_rows = telemetry.copy()
    x_values = chart_rows["timestamp"] if "timestamp" in chart_rows.columns else list(range(len(chart_rows)))
    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=chart_rows["speed_mps"],
            mode="lines",
            name="Reported Speed",
            line={"color": "#60a5fa", "width": 3},
        )
    )
    if "derived_speed_mps" in chart_rows.columns:
        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=chart_rows["derived_speed_mps"],
                mode="lines",
                name="Derived Speed",
                line={"color": "#94a3b8", "dash": "dot", "width": 2},
            )
        )

    anomaly_slice = pd.DataFrame()
    if "timestamp" in chart_rows.columns and "timestamp" in alerts.columns:
        flagged_times = alerts.dropna(subset=["timestamp"])["timestamp"].drop_duplicates()
        anomaly_slice = chart_rows[chart_rows["timestamp"].isin(flagged_times)]

    if not anomaly_slice.empty and "timestamp" in anomaly_slice.columns:
        fig.add_trace(
            go.Scatter(
                x=anomaly_slice["timestamp"],
                y=anomaly_slice["speed_mps"],
                mode="markers",
                name="Anomaly Points",
                marker={"size": 11, "color": "#ef4444", "line": {"width": 1, "color": "#fecaca"}},
            )
        )
    fig.update_layout(
        height=430,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Timestamp" if "timestamp" in chart_rows.columns else "Telemetry Index",
        yaxis_title="Speed (m/s)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.14)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.14)")
    if "timestamp" not in chart_rows.columns:
        return fig, "Timestamp column missing: speed trend is plotted against row order."
    return fig, None


def build_comparison_chart(baseline_telemetry: pd.DataFrame, attacked_telemetry: pd.DataFrame) -> go.Figure:
    comparison = pd.DataFrame(
        {
            "timestamp": baseline_telemetry["timestamp"],
            "Baseline Speed": baseline_telemetry["speed_mps"],
            "Attacked Speed": attacked_telemetry["speed_mps"],
        }
    ).melt(id_vars="timestamp", var_name="Series", value_name="Speed (m/s)")
    fig = px.line(
        comparison,
        x="timestamp",
        y="Speed (m/s)",
        color="Series",
        color_discrete_map={"Baseline Speed": "#22c55e", "Attacked Speed": "#ef4444"},
        height=360,
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.14)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.14)")
    return fig


def render_replay_section(telemetry: pd.DataFrame, alerts: pd.DataFrame) -> None:
    st.markdown("### Telemetry Feed")
    st.caption("Step through the active telemetry stream and surface alerts as the mission log unfolds.")

    if telemetry is None or telemetry.empty:
        render_tactical_notice(
            "Feed unavailable",
            "No telemetry rows are available for replay.",
            tone="warning",
        )
        return

    if not st.button("Start Replay", use_container_width=False):
        return

    log_placeholder = st.empty()
    alert_placeholder = st.empty()
    timeline_alerts = alerts.dropna(subset=["timestamp"]).copy()
    replay_rows: list[dict[str, Any]] = []
    flagged_timestamps = set(timeline_alerts["timestamp"].dropna().tolist()) if "timestamp" in timeline_alerts.columns else set()

    log_placeholder.markdown(build_feed_panel_html([], flagged_timestamps), unsafe_allow_html=True)

    for _, row in telemetry.iterrows():
        replay_rows.append(
            {
                "timestamp": row["timestamp"],
                "command": row["command"],
                "operator_id": row["operator_id"],
                "speed_mps": row["speed_mps"],
                "latitude": row["latitude"],
                "longitude": row["longitude"],
            }
        )
        log_placeholder.markdown(build_feed_panel_html(replay_rows[-8:], flagged_timestamps), unsafe_allow_html=True)
        matching_alerts = timeline_alerts[timeline_alerts["timestamp"] == row["timestamp"]]
        if not matching_alerts.empty:
            alert_placeholder.markdown(
                f'<div class="feed-alert danger">{" | ".join(f"{item.alert_type}: {item.explanation}" for item in matching_alerts.itertuples())}</div>',
                unsafe_allow_html=True,
            )
        else:
            alert_placeholder.markdown(
                f'<div class="feed-alert neutral">{format_timestamp(row["timestamp"])} | no new threat alerts</div>',
                unsafe_allow_html=True,
            )
        time.sleep(0.35)


def build_feed_panel_html(rows: list[dict[str, Any]], flagged_timestamps: set[Any]) -> str:
    """Render trusted app-generated telemetry lines as HTML for the replay console."""
    if not rows:
        return (
            '<div class="feed-panel">'
            '<div class="feed-empty">Replay feed is standing by for mission log input.</div>'
            "</div>"
        )

    line_markup: list[str] = []
    for item in rows:
        line_class = "feed-line feed-line-alert" if item["timestamp"] in flagged_timestamps else "feed-line"
        timestamp_text = html.escape(format_timestamp(item["timestamp"]))
        command_text = html.escape(str(item["command"]))
        meta_text = html.escape(
            "OP "
            + str(item["operator_id"])
            + f" | SPD {item['speed_mps']:.1f} | LAT {item['latitude']:.4f} | LON {item['longitude']:.4f}"
        )
        line_markup.append(
            f'<div class="{line_class}">'
            f'<span class="feed-time">{timestamp_text}</span>'
            f'<span class="feed-command">{command_text}</span>'
            f'<span class="feed-meta">{meta_text}</span>'
            "</div>"
        )
    return '<div class="feed-panel">' + "".join(line_markup) + "</div>"


def render_export_section(summary: dict, alerts: pd.DataFrame) -> None:
    st.markdown("### Mission Report")
    st.caption("Package the current mission posture into portable report outputs for review or submission.")
    left, right = st.columns(2)
    with left:
        st.download_button(
            label="Export Alerts (CSV)",
            data=alerts_to_csv_bytes(alerts),
            file_name="mission_alerts.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with right:
        st.download_button(
            label="Export Mission Report (JSON)",
            data=results_to_json_bytes(summary, alerts),
            file_name="mission_summary.json",
            mime="application/json",
            use_container_width=True,
        )


def render_tactical_notice(title: str, message: str, tone: str = "neutral") -> None:
    st.markdown(
        f"""
        <div class="tactical-notice {tone}">
            <div class="notice-title">{title}</div>
            <div class="notice-copy">{message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(title: str, value: str, accent: str, subtitle: str) -> str:
    pill_class = "neutral"
    pill_text = "MONITOR"
    if value in {"LOW", "SAFE"}:
        pill_class = "safe"
        pill_text = value
    elif value in {"MEDIUM", "WARNING", "GUARDED"}:
        pill_class = "warning"
        pill_text = value
    elif value in {"HIGH", "CRITICAL", "ELEVATED"}:
        pill_class = "danger"
        pill_text = value
    return f"""
    <div class="metric-card">
        <div class="metric-title">{title}</div>
        <div class="metric-value" style="color:{accent};">{value}</div>
        <div class="metric-pill {pill_class}">{pill_text}</div>
        <div class="metric-subtitle">{subtitle}</div>
    </div>
    """


def format_timestamp(value: Any) -> str:
    if pd.isna(value):
        return "Pre-flight"
    return pd.to_datetime(value).strftime("%Y-%m-%d %H:%M:%S")


def apply_app_theme() -> None:
    st.markdown(
        """
        <style>
            :root {
                --bg-0: #0a1016;
                --bg-1: #111922;
                --border: rgba(128, 145, 156, 0.18);
                --accent: #6ea4c9;
                --accent-soft: #89b6c6;
                --olive: #7c8b6f;
                --warn: #c89a4b;
                --danger: #b85b5b;
                --safe: #5b8d6d;
                --ink: #e5edf5;
                --muted: #9aa7b4;
                --mono: "IBM Plex Mono", "SFMono-Regular", "Consolas", monospace;
                --sans: "Segoe UI", "Helvetica Neue", sans-serif;
            }
            .stApp {
                background:
                    linear-gradient(90deg, rgba(255,255,255,0.02) 0 1px, transparent 1px 100%),
                    linear-gradient(0deg, rgba(255,255,255,0.015) 0 1px, transparent 1px 100%),
                    radial-gradient(circle at top left, rgba(110,164,201,0.10), transparent 22%),
                    linear-gradient(180deg, var(--bg-0) 0%, var(--bg-1) 100%);
                background-size: 28px 28px, 28px 28px, auto, auto;
                color: var(--ink);
            }
            .app-shell { padding-bottom: 2rem; }
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, rgba(17,25,34,0.99) 0%, rgba(20,28,38,0.98) 100%);
                border-right: 1px solid var(--border);
            }
            [data-testid="stSidebar"] * { color: #dbe7f5; }
            [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.8rem; }
            [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
                background: linear-gradient(180deg, rgba(20,29,39,0.9), rgba(16,23,31,0.92));
            }
            [data-testid="stFileUploader"] section,
            [data-testid="stFileUploaderDropzone"] {
                background: rgba(15, 22, 30, 0.84);
                border: 1px dashed rgba(110,164,201,0.28);
            }
            h1, h2, h3 { letter-spacing: -0.02em; font-family: var(--sans); }
            .hero-panel,
            .soft-panel {
                background: linear-gradient(180deg, rgba(16,22,31,0.96), rgba(19,27,36,0.9));
                border: 1px solid var(--border);
                border-radius: 16px;
                padding: 1rem 1.1rem;
                box-shadow: inset 0 0 0 1px rgba(255,255,255,0.015), 0 10px 26px rgba(2, 6, 23, 0.24);
            }
            .hero-panel h1 {
                margin: 0.2rem 0 0.45rem 0;
                font-size: 2rem;
                color: #f8fafc;
            }
            .hero-rule {
                width: 100%;
                height: 1px;
                margin: 0.45rem 0 0.8rem 0;
                background: linear-gradient(90deg, rgba(110,164,201,0.0), rgba(110,164,201,0.75), rgba(110,164,201,0.0));
            }
            .mission-banner {
                width: 100%;
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 1rem;
                padding: 0.85rem 1rem;
                margin-bottom: 1rem;
                border-radius: 12px;
                border: 1px solid var(--border);
                background: linear-gradient(180deg, rgba(17,25,34,0.96), rgba(20,28,38,0.92));
                box-shadow: inset 0 0 0 1px rgba(255,255,255,0.015), 0 10px 24px rgba(2, 6, 23, 0.2);
            }
            .mission-banner.safe {
                border-color: rgba(91,141,109,0.34);
                box-shadow: inset 0 0 0 1px rgba(91,141,109,0.08), 0 10px 24px rgba(2, 6, 23, 0.2);
            }
            .mission-banner.warning {
                border-color: rgba(200,154,75,0.34);
                box-shadow: inset 0 0 0 1px rgba(200,154,75,0.08), 0 10px 24px rgba(2, 6, 23, 0.2);
            }
            .mission-banner.danger {
                border-color: rgba(184,91,91,0.34);
                box-shadow: inset 0 0 0 1px rgba(184,91,91,0.08), 0 10px 24px rgba(2, 6, 23, 0.2);
            }
            .mission-banner-text {
                color: var(--ink);
                font-family: var(--mono);
                font-size: 0.92rem;
                font-weight: 700;
                letter-spacing: 0.08em;
            }
            .mission-banner-meta {
                color: var(--muted);
                font-family: var(--mono);
                font-size: 0.78rem;
                letter-spacing: 0.06em;
                white-space: nowrap;
            }
            .mission-summary-panel {
                width: 100%;
                margin-bottom: 1rem;
                padding: 0.9rem 1rem;
                border-radius: 12px;
                border: 1px solid var(--border);
                background: linear-gradient(180deg, rgba(16,22,31,0.94), rgba(18,26,36,0.9));
                box-shadow: inset 0 0 0 1px rgba(255,255,255,0.01);
            }
            .hero-panel p, .panel-copy, .alert-copy, .alert-meta, .metric-subtitle, .eyebrow, .panel-title, .severity-header, .count-tag {
                font-family: var(--sans);
            }
            .hero-panel p, .panel-copy, .alert-copy, .alert-meta, .metric-subtitle { color: var(--muted); }
            .eyebrow {
                font-size: 0.76rem;
                text-transform: uppercase;
                letter-spacing: 0.14em;
                color: var(--accent-soft);
                font-family: var(--mono);
            }
            .sidebar-section-label {
                margin: 0.35rem 0 0.2rem 0;
                font-size: 0.72rem;
                text-transform: uppercase;
                letter-spacing: 0.14em;
                color: var(--olive);
                font-family: var(--mono);
            }
            .command-panel { position: relative; overflow: hidden; }
            .command-panel::before {
                content: "";
                position: absolute;
                inset: 0 auto auto 0;
                width: 100%;
                height: 1px;
                background: linear-gradient(90deg, rgba(110,164,201,0.0), rgba(110,164,201,0.38), rgba(110,164,201,0.0));
            }
            .metric-card {
                background: linear-gradient(180deg, rgba(17,25,34,0.98), rgba(21,30,40,0.92));
                border: 1px solid var(--border);
                border-radius: 14px;
                padding: 1.1rem 1.15rem;
                min-height: 154px;
                box-shadow: inset 0 0 0 1px rgba(255,255,255,0.018), inset 0 1px 0 rgba(110,164,201,0.04), 0 14px 32px rgba(2, 6, 23, 0.22);
            }
            .metric-title {
                font-size: 0.8rem;
                text-transform: uppercase;
                letter-spacing: 0.12em;
                color: #94a09d;
                font-family: var(--mono);
            }
            .metric-value {
                margin-top: 0.55rem;
                font-size: 2rem;
                font-weight: 700;
                line-height: 1.1;
                font-family: var(--mono);
            }
            .metric-pill {
                display: inline-block;
                margin-top: 0.55rem;
                padding: 0.18rem 0.55rem;
                border-radius: 999px;
                border: 1px solid rgba(130,143,136,0.22);
                font-size: 0.72rem;
                font-weight: 700;
                letter-spacing: 0.09em;
                color: #cbd5e1;
                background: rgba(100,116,139,0.10);
                font-family: var(--mono);
            }
            .metric-pill.safe { color: #9bcaa9; background: rgba(91,141,109,0.12); border-color: rgba(91,141,109,0.28); }
            .metric-pill.warning { color: #e3c27b; background: rgba(200,154,75,0.12); border-color: rgba(200,154,75,0.28); }
            .metric-pill.danger { color: #e1a0a0; background: rgba(184,91,91,0.12); border-color: rgba(184,91,91,0.28); }
            .metric-subtitle { margin-top: 0.6rem; font-size: 0.86rem; }
            .severity-header {
                display: flex;
                align-items: center;
                gap: 0.65rem;
                margin: 0.9rem 0 0.65rem 0;
                font-size: 0.98rem;
                font-weight: 600;
                color: #f8fafc;
            }
            .severity-dot { width: 10px; height: 10px; border-radius: 999px; display: inline-block; }
            .count-tag {
                margin-left: 0.35rem;
                padding: 0.1rem 0.45rem;
                border-radius: 999px;
                border: 1px solid rgba(148,163,184,0.2);
                color: #cbd5e1;
                font-size: 0.78rem;
                background: rgba(148,163,184,0.08);
                font-family: var(--mono);
            }
            .alert-card { padding: 0.35rem 0.1rem 0.25rem 0.1rem; }
            .playbook-card { border-left: 2px solid rgba(110,164,201,0.22); padding-left: 0.8rem; }
            .alert-meta { margin: 0.75rem 0 0.45rem 0; font-size: 0.84rem; font-family: var(--mono); }
            .badge {
                display: inline-block;
                padding: 0.18rem 0.52rem;
                border-radius: 999px;
                border: 1px solid rgba(148,163,184,0.2);
                font-size: 0.74rem;
                font-weight: 700;
                letter-spacing: 0.08em;
                font-family: var(--mono);
            }
            .badge.success { background: rgba(91,141,109,0.14); color: #9bcaa9; border-color: rgba(91,141,109,0.28); }
            .panel-title {
                margin-bottom: 0.65rem;
                font-size: 0.84rem;
                font-weight: 700;
                color: #e2e8f0;
                text-transform: uppercase;
                letter-spacing: 0.12em;
                font-family: var(--mono);
            }
            .status-pill {
                display: inline-block;
                margin-top: 0.35rem;
                padding: 0.35rem 0.65rem;
                border-radius: 999px;
                font-size: 0.82rem;
                font-weight: 600;
                border: 1px solid rgba(131,142,136,0.18);
                font-family: var(--mono);
            }
            .status-pill.safe { background: rgba(91,141,109,0.12); color: #9bcaa9; }
            .status-pill.warning { background: rgba(200,154,75,0.12); color: #e3c27b; }
            .status-pill.danger { background: rgba(184,91,91,0.12); color: #e1a0a0; }
            .status-pill.neutral { background: rgba(148,163,184,0.12); color: #cbd5e1; }
            .tactical-notice,
            .feed-panel {
                border-radius: 14px;
                border: 1px solid var(--border);
                background: linear-gradient(180deg, rgba(17,25,34,0.94), rgba(18,26,36,0.9));
                padding: 0.8rem 0.95rem;
                margin-bottom: 0.8rem;
            }
            .tactical-notice.warning { border-color: rgba(200,154,75,0.24); }
            .tactical-notice.danger { border-color: rgba(184,91,91,0.24); }
            .notice-title {
                color: var(--ink);
                font-size: 0.82rem;
                text-transform: uppercase;
                letter-spacing: 0.12em;
                font-family: var(--mono);
                margin-bottom: 0.35rem;
            }
            .notice-copy { color: var(--muted); font-size: 0.9rem; font-family: var(--sans); }
            .empty-state {
                margin-top: 1rem;
                padding: 2rem 1.4rem;
                text-align: center;
                border-radius: 16px;
                border: 1px dashed rgba(122,136,127,0.30);
                background: rgba(18,24,32,0.64);
            }
            .stDataFrame, .stPlotlyChart, .stExpander, [data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px; }
            [data-testid="stVerticalBlockBorderWrapper"] {
                border: 1px solid rgba(123,133,127,0.14);
                background: linear-gradient(180deg, rgba(18,24,32,0.78), rgba(15,20,28,0.64));
                box-shadow: inset 0 0 0 1px rgba(255,255,255,0.01);
            }
            [data-testid="stPlotlyChart"] {
                border: 1px solid var(--border);
                background: linear-gradient(180deg, rgba(17,25,34,0.7), rgba(18,26,36,0.55));
                padding: 0.45rem;
            }
            .stButton > button, .stDownloadButton > button {
                border-radius: 10px;
                padding-top: 0.55rem;
                padding-bottom: 0.55rem;
                background: linear-gradient(180deg, rgba(40,56,71,0.92), rgba(29,40,54,0.92));
                color: #e5edf7;
                border: 1px solid rgba(106,121,135,0.22);
                box-shadow: 0 8px 18px rgba(2, 6, 23, 0.18);
                font-family: var(--mono);
                letter-spacing: 0.04em;
            }
            .feed-panel { max-height: 320px; overflow: auto; }
            .feed-line {
                display: grid;
                grid-template-columns: 180px 120px 1fr;
                gap: 0.75rem;
                padding: 0.4rem 0;
                border-bottom: 1px solid rgba(128,145,156,0.08);
                font-family: var(--mono);
                font-size: 0.8rem;
                color: #d7e0ea;
            }
            .feed-line:last-child { border-bottom: none; }
            .feed-line-alert {
                background: rgba(184,91,91,0.08);
                border-left: 2px solid rgba(184,91,91,0.38);
                padding-left: 0.55rem;
            }
            .feed-time { color: #8cb4c6; }
            .feed-command { color: #e4ecef; font-weight: 700; }
            .feed-meta { color: #9ba8b5; }
            .feed-empty {
                color: #9ba8b5;
                font-family: var(--mono);
                font-size: 0.82rem;
                padding: 0.2rem 0;
            }
            .feed-alert {
                border-radius: 12px;
                padding: 0.65rem 0.8rem;
                font-family: var(--mono);
                font-size: 0.8rem;
                border: 1px solid var(--border);
                margin-bottom: 0.8rem;
            }
            .feed-alert.danger { background: rgba(184,91,91,0.14); color: #f0c4c4; border-color: rgba(184,91,91,0.28); }
            .feed-alert.neutral { background: rgba(110,164,201,0.08); color: #b6d1e3; border-color: rgba(110,164,201,0.18); }
            [data-testid="stImage"] img {
                border-radius: 14px;
                border: 1px solid var(--border);
                box-shadow: 0 10px 24px rgba(2, 6, 23, 0.24);
            }
            .stCaption, .stMarkdown p { font-family: var(--sans); }
            @media (max-width: 900px) {
                .mission-banner {
                    flex-direction: column;
                    align-items: flex-start;
                }
                .mission-banner-meta {
                    white-space: normal;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
