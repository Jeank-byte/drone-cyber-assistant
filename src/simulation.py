from __future__ import annotations

import pandas as pd

from src.data_loader import prepare_telemetry


def simulate_attack(telemetry: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Inject representative anomalies for demos and describe the changes."""
    attacked = telemetry.copy()
    midpoint = max(2, len(attacked) // 2)
    injected_anomalies: list[str] = []

    attacked.loc[midpoint, "latitude"] = attacked.loc[midpoint - 1, "latitude"] + 0.08
    attacked.loc[midpoint, "longitude"] = attacked.loc[midpoint - 1, "longitude"] + 0.08
    attacked.loc[midpoint, "speed_mps"] = 58.0
    attacked.loc[midpoint, "command"] = "LAND"
    injected_anomalies.append("GPS jump and emergency LAND inserted at the mission midpoint.")

    intrusion_index = min(len(attacked) - 1, midpoint + 1)
    attacked.loc[intrusion_index, "operator_id"] = "intruder_x"
    attacked.loc[intrusion_index, "speed_mps"] = 41.0
    injected_anomalies.append("Unknown operator takeover injected on the following telemetry event.")

    repeat_index = min(len(attacked) - 1, midpoint + 2)
    attacked.loc[repeat_index:, "command"] = "RETURN_HOME"
    injected_anomalies.append("Repeated RETURN_HOME command sequence added to mimic command flooding.")

    return prepare_telemetry(attacked), injected_anomalies
