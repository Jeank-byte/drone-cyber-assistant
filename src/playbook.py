from __future__ import annotations

from typing import Iterable

import pandas as pd


PLAYBOOK = {
    "gps_spoofing": {
        "priority": "critical",
        "action": "Verify Navigation Source",
        "why": "GPS spoofing can redirect the aircraft or corrupt autonomous mission logic.",
        "how": [
            "Pause launch or switch the vehicle to a trusted manual hold state.",
            "Cross-check coordinates against an alternate navigation source or geofence plan.",
            "Revalidate GNSS integrity before resuming mission execution.",
        ],
        "impact": "high",
    },
    "unauthorized_operator": {
        "priority": "critical",
        "action": "Lock Control Authority",
        "why": "An unapproved operator indicates possible account misuse or control-plane compromise.",
        "how": [
            "Revoke remote control authority for unknown identities immediately.",
            "Confirm approved operator credentials and session ownership.",
            "Restart the mission only after access control is restored.",
        ],
        "impact": "high",
    },
    "visual_mismatch": {
        "priority": "recommended",
        "action": "Validate Scene-to-Telemetry Alignment",
        "why": "A visual mismatch suggests the drone image may not match the stated operating environment.",
        "how": [
            "Compare the uploaded image against expected mission sector imagery or maps.",
            "Reconfirm location, altitude, and mission profile assumptions with the operator.",
            "Escalate for manual review if the scene still conflicts with telemetry context.",
        ],
        "impact": "medium",
    },
    "abnormal_speed": {
        "priority": "recommended",
        "action": "Review Flight Envelope",
        "why": "Unexpected speed excursions can indicate tampered telemetry or unsafe mission conditions.",
        "how": [
            "Inspect recent speed spikes against the planned mission envelope.",
            "Check for environmental or sensor issues before launch.",
            "Reduce autonomy level until speed readings are consistent.",
        ],
        "impact": "medium",
    },
    "command_anomaly": {
        "priority": "recommended",
        "action": "Audit Command Stream",
        "why": "Unexpected or repeated commands can indicate command injection or mission tampering.",
        "how": [
            "Review the last command sequence for unauthorized actions or repetition.",
            "Reset the command queue and reload the approved mission plan.",
            "Require operator confirmation before executing critical commands.",
        ],
        "impact": "medium",
    },
}

PRIORITY_ORDER = {"critical": 0, "recommended": 1, "optional": 2}
PLAYBOOK_PRIORITY_PENALTY = {"critical": 15, "recommended": 7, "optional": 3}

ALERT_TYPE_TO_THREAT = {
    "GPS Spoofing": "gps_spoofing",
    "Unknown Operator": "unauthorized_operator",
    "Abnormal Speed": "abnormal_speed",
    "Unusual Command": "command_anomaly",
    "Repeated Commands": "command_anomaly",
}


def extract_threat_keys(alerts: pd.DataFrame, visual_result: dict | None = None) -> list[str]:
    """Translate live detection outputs into normalized playbook threat keys."""
    threat_keys: list[str] = []

    if alerts is not None and not alerts.empty and "alert_type" in alerts.columns:
        for alert_type in alerts["alert_type"].dropna().astype(str):
            mapped = ALERT_TYPE_TO_THREAT.get(alert_type)
            if mapped is not None:
                threat_keys.append(mapped)

    if visual_result is not None and visual_result.get("consistency") == "Mismatch":
        threat_keys.append("visual_mismatch")

    return threat_keys


def build_playbook(detected_threats: Iterable[str]) -> list[dict]:
    """Return unique, priority-sorted operator actions for active threats."""
    unique_threats = []
    for threat in detected_threats:
        if threat in PLAYBOOK and threat not in unique_threats:
            unique_threats.append(threat)

    actions = [
        {"threat_key": threat, **PLAYBOOK[threat]}
        for threat in unique_threats
    ]
    return sorted(actions, key=lambda item: (PRIORITY_ORDER[item["priority"]], item["action"]))


def calculate_playbook_penalty(actions: Iterable[dict]) -> int:
    """Translate operator response burden into additional mission risk."""
    total = sum(PLAYBOOK_PRIORITY_PENALTY.get(action.get("priority", ""), 0) for action in actions)
    return min(total, 30)
