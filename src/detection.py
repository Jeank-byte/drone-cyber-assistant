from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

ALERT_COLUMNS = [
    "timestamp",
    "severity",
    "category",
    "alert_type",
    "explanation",
    "drone_id",
    "operator_id",
    "command",
    "latitude",
    "longitude",
]


@dataclass(frozen=True)
class MissionContext:
    drone_id: str
    operator_id: str
    mission_type: str
    battery_level: int
    location: str


MISSION_PROFILES = {
    "Reconnaissance": {
        # Recon flights prioritize subtle route anomalies and spoofing because
        # they usually operate on disciplined, predictable paths.
        "description": "Balanced flight envelope with aggressive navigation anomaly screening.",
        "thresholds": {
            "speed_threshold_mps": 32.0,
            "gps_jump_distance_m": 250.0,
            "gps_spoof_speed_mps": 35.0,
            "route_deviation_distance_m": 180.0,
            "abrupt_movement_distance_m": 170.0,
            "abrupt_movement_speed_mps": 24.0,
            "repeat_command_count": 3,
            "hover_speed_limit_mps": 5.0,
            "hover_drift_limit_m": 22.0,
        },
        "category_weights": {
            "Pre-Flight": 1.0,
            "Navigation": 1.3,
            "Flight Dynamics": 1.0,
            "Access Control": 1.1,
            "Command Integrity": 1.0,
        },
        "threshold_notes": [
            "Medium speed threshold tuned for ISR movement profiles.",
            "GPS spoofing sensitivity raised for route deviation and large jumps.",
            "Route continuity checks are stricter than the default mission profile.",
        ],
    },
    "Infrastructure Inspection": {
        # Inspection flights should be stable and deliberate near assets, so
        # abrupt motion and poor hover behavior are treated aggressively.
        "description": "Low-speed inspection posture with strict hover and stability enforcement.",
        "thresholds": {
            "speed_threshold_mps": 24.0,
            "gps_jump_distance_m": 220.0,
            "gps_spoof_speed_mps": 30.0,
            "route_deviation_distance_m": 140.0,
            "abrupt_movement_distance_m": 120.0,
            "abrupt_movement_speed_mps": 18.0,
            "repeat_command_count": 3,
            "hover_speed_limit_mps": 3.0,
            "hover_drift_limit_m": 10.0,
        },
        "category_weights": {
            "Pre-Flight": 1.0,
            "Navigation": 1.15,
            "Flight Dynamics": 1.35,
            "Access Control": 1.0,
            "Command Integrity": 1.0,
        },
        "threshold_notes": [
            "Lower speed threshold reflects close-range inspection work.",
            "Hover commands are expected to remain stable with minimal drift.",
            "Abrupt movement sensitivity is increased around fixed infrastructure.",
        ],
    },
    "Delivery": {
        # Delivery missions accept brisk transit but rely on clean route
        # continuity and disciplined command flow.
        "description": "Transit-oriented delivery posture focused on route continuity and command integrity.",
        "thresholds": {
            "speed_threshold_mps": 40.0,
            "gps_jump_distance_m": 360.0,
            "gps_spoof_speed_mps": 42.0,
            "route_deviation_distance_m": 220.0,
            "abrupt_movement_distance_m": 210.0,
            "abrupt_movement_speed_mps": 30.0,
            "repeat_command_count": 2,
            "hover_speed_limit_mps": 6.0,
            "hover_drift_limit_m": 26.0,
        },
        "category_weights": {
            "Pre-Flight": 1.0,
            "Navigation": 1.15,
            "Flight Dynamics": 0.95,
            "Access Control": 1.05,
            "Command Integrity": 1.35,
        },
        "threshold_notes": [
            "Higher transit speed threshold supports package delivery tempo.",
            "Route continuity checks remain strict for waypoint adherence.",
            "Repeated or abnormal commands are weighted more heavily.",
        ],
    },
    "Emergency Response": {
        # Emergency response flights can maneuver aggressively, but operator and
        # command trust still remain non-negotiable.
        "description": "High-agility response posture that tolerates aggressive maneuvers but remains strict on trust violations.",
        "thresholds": {
            "speed_threshold_mps": 48.0,
            "gps_jump_distance_m": 420.0,
            "gps_spoof_speed_mps": 50.0,
            "route_deviation_distance_m": 260.0,
            "abrupt_movement_distance_m": 260.0,
            "abrupt_movement_speed_mps": 38.0,
            "repeat_command_count": 3,
            "hover_speed_limit_mps": 7.0,
            "hover_drift_limit_m": 32.0,
        },
        "category_weights": {
            "Pre-Flight": 1.0,
            "Navigation": 0.85,
            "Flight Dynamics": 0.8,
            "Access Control": 1.35,
            "Command Integrity": 1.35,
        },
        "threshold_notes": [
            "Higher speed threshold supports urgent response maneuvers.",
            "Aggressive movement is tolerated more than in routine sorties.",
            "Unauthorized operators and suspicious commands remain heavily penalized.",
        ],
    },
}


def get_mission_profile_config(mission_type: str) -> dict:
    return MISSION_PROFILES.get(mission_type, MISSION_PROFILES["Reconnaissance"])


def analyze_mission(
    telemetry: pd.DataFrame,
    context: MissionContext,
    known_operators: set[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    known_operators = known_operators or {context.operator_id}
    profile = get_mission_profile_config(context.mission_type)
    thresholds = profile["thresholds"]
    alerts: list[dict] = []

    if context.battery_level < 30:
        alerts.append(
            _alert(
                timestamp=None,
                severity="medium",
                category="Pre-Flight",
                alert_type="Low Battery",
                explanation=(
                    f"Battery is at {context.battery_level}%, below the recommended "
                    "pre-flight threshold."
                ),
            )
        )

    for _, row in telemetry.iterrows():
        if (
            row["location_delta_m"] > thresholds["gps_jump_distance_m"]
            and row["derived_speed_mps"] > thresholds["gps_spoof_speed_mps"]
        ):
            alerts.append(
                _alert(
                    row["timestamp"],
                    "high",
                    "Navigation",
                    "GPS Spoofing",
                    (
                        "GPS anomaly detected — drone moved unrealistically fast for the "
                        f"{context.mission_type} profile, suggesting possible spoofing."
                    ),
                    row,
                )
            )

        if max(row["speed_mps"], row["derived_speed_mps"]) > thresholds["speed_threshold_mps"]:
            alerts.append(
                _alert(
                    row["timestamp"],
                    "medium",
                    "Flight Dynamics",
                    "Abnormal Speed",
                    (
                        f"Speed spike detected at {max(row['speed_mps'], row['derived_speed_mps']):.1f} m/s, "
                        f"outside the expected {context.mission_type.lower()} mission envelope."
                    ),
                    row,
                )
            )

        if row["location_delta_m"] > thresholds["route_deviation_distance_m"]:
            alerts.append(
                _alert(
                    row["timestamp"],
                    "medium",
                    "Navigation",
                    "Route Deviation",
                    (
                        f"Route continuity deviation detected at {row['location_delta_m']:.1f} m, "
                        f"exceeding the {context.mission_type.lower()} route threshold."
                    ),
                    row,
                )
            )

        if (
            row["location_delta_m"] > thresholds["abrupt_movement_distance_m"]
            and row["derived_speed_mps"] > thresholds["abrupt_movement_speed_mps"]
        ):
            alerts.append(
                _alert(
                    row["timestamp"],
                    "medium",
                    "Flight Dynamics",
                    "Abrupt Movement",
                    (
                        "Abrupt positional shift exceeded the active mission stability threshold "
                        f"for {context.mission_type.lower()} operations."
                    ),
                    row,
                )
            )

        if row["command"] == "HOVER" and (
            row["speed_mps"] > thresholds["hover_speed_limit_mps"]
            or row["location_delta_m"] > thresholds["hover_drift_limit_m"]
        ):
            alerts.append(
                _alert(
                    row["timestamp"],
                    "medium",
                    "Flight Dynamics",
                    "Hover Instability",
                    (
                        "Hover command did not maintain expected stability for the active "
                        f"{context.mission_type.lower()} profile."
                    ),
                    row,
                )
            )

        if row["operator_id"] not in known_operators:
            alerts.append(
                _alert(
                    row["timestamp"],
                    "high",
                    "Access Control",
                    "Unknown Operator",
                    f"Telemetry references operator `{row['operator_id']}`, which is not in the approved mission roster.",
                    row,
                )
            )

        if (
            row["command_repeat_count"] >= thresholds["repeat_command_count"]
            and row["command"] not in {"HOVER", "TAKE_PHOTO"}
        ):
            alerts.append(
                _alert(
                    row["timestamp"],
                    "medium",
                    "Command Integrity",
                    "Repeated Commands",
                    (
                        f"Command `{row['command']}` repeated {int(row['command_repeat_count'])} times in sequence, "
                        f"beyond the {context.mission_type.lower()} command tolerance."
                    ),
                    row,
                )
            )

        if row["command"] == "LAND" and row.name < len(telemetry) - 2:
            alerts.append(
                _alert(
                    row["timestamp"],
                    "high",
                    "Command Integrity",
                    "Unusual Command",
                    "Unexpected LAND command issued before mission completion, indicating possible command tampering.",
                    row,
                )
            )

    # Keep a stable alert schema even when no findings are generated so the UI
    # can safely check optional fields like timestamp without KeyError.
    alert_frame = pd.DataFrame(alerts, columns=ALERT_COLUMNS)
    summary = build_risk_summary(alert_frame, context, profile)
    return alert_frame, summary


def build_risk_summary(alerts: pd.DataFrame, context: MissionContext, profile: dict | None = None) -> dict:
    profile = profile or get_mission_profile_config(context.mission_type)
    base_score = 5
    battery_penalty = 20 if context.battery_level < 30 else 0
    severity_weights = {"low": 6, "medium": 12, "high": 24}
    category_weights = profile["category_weights"]
    alert_penalty = 0

    if not alerts.empty:
        weighted_penalties = alerts["severity"].map(severity_weights) * alerts["category"].map(category_weights).fillna(1.0)
        alert_penalty = int(weighted_penalties.sum())

    score = max(0, min(100, base_score + battery_penalty + alert_penalty))
    label = "LOW"
    if score >= 70:
        label = "HIGH"
    elif score >= 35:
        label = "MEDIUM"

    breakdown = {
        "Pre-Flight": int((alerts["category"] == "Pre-Flight").sum()) if not alerts.empty else 0,
        "Navigation": int((alerts["category"] == "Navigation").sum()) if not alerts.empty else 0,
        "Flight Dynamics": int((alerts["category"] == "Flight Dynamics").sum()) if not alerts.empty else 0,
        "Access Control": int((alerts["category"] == "Access Control").sum()) if not alerts.empty else 0,
        "Command Integrity": int((alerts["category"] == "Command Integrity").sum()) if not alerts.empty else 0,
    }

    thresholds = profile["thresholds"]
    return {
        "score": score,
        "label": label,
        "breakdown": breakdown,
        "mission_profile": context.mission_type,
        "profile_description": profile["description"],
        "score_explanation": (
            f"Risk score weighted for the {context.mission_type} mission profile with category emphasis "
            "applied to the active threat posture."
        ),
        "threshold_notes": profile["threshold_notes"],
        "active_thresholds": {
            "Speed threshold": f"{thresholds['speed_threshold_mps']:.0f} m/s",
            "GPS jump threshold": f"{thresholds['gps_jump_distance_m']:.0f} m",
            "Route deviation threshold": f"{thresholds['route_deviation_distance_m']:.0f} m",
            "Repeat command tolerance": f"{thresholds['repeat_command_count']} repeats",
        },
    }


def _alert(
    timestamp,
    severity: str,
    category: str,
    alert_type: str,
    explanation: str,
    row: pd.Series | None = None,
) -> dict:
    return {
        "timestamp": timestamp,
        "severity": severity,
        "category": category,
        "alert_type": alert_type,
        "explanation": explanation,
        "drone_id": row["drone_id"] if row is not None else None,
        "operator_id": row["operator_id"] if row is not None else None,
        "command": row["command"] if row is not None else None,
        "latitude": row["latitude"] if row is not None else None,
        "longitude": row["longitude"] if row is not None else None,
    }
