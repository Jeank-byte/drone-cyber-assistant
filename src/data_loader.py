from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd


REQUIRED_UPLOAD_COLUMNS = [
    "timestamp",
    "drone_id",
    "operator_id",
    "lat",
    "lon",
    "altitude",
    "speed",
    "command",
]

INTERNAL_COLUMN_MAP = {
    "timestamp": "timestamp",
    "drone_id": "drone_id",
    "operator_id": "operator_id",
    "lat": "latitude",
    "lon": "longitude",
    "altitude": "altitude_m",
    "speed": "speed_mps",
    "command": "command",
}

OPTIONAL_UPLOAD_ALIASES = {
    "time": "timestamp",
    "datetime": "timestamp",
    "date_time": "timestamp",
    "drone": "drone_id",
    "id": "drone_id",
    "operator": "operator_id",
    "pilot_id": "operator_id",
    "latitude": "lat",
    "lng": "lon",
    "long": "lon",
    "longitude": "lon",
    "altitude_m": "altitude",
    "height": "altitude",
    "speed_mps": "speed",
    "velocity": "speed",
    "cmd": "command",
}


def load_demo_data() -> pd.DataFrame:
    """Return the bundled telemetry dataset."""
    dataset_path = Path(__file__).resolve().parents[1] / "data" / "demo_telemetry.csv"
    return prepare_telemetry(pd.read_csv(dataset_path))


def load_uploaded_csv(file_obj: BytesIO) -> pd.DataFrame:
    """Load and normalize an uploaded telemetry CSV."""
    return prepare_telemetry(pd.read_csv(file_obj))


def prepare_telemetry(df: pd.DataFrame) -> pd.DataFrame:
    """Validate telemetry data, normalize columns, and derive helper fields."""
    telemetry = validate_and_normalize_upload(df)
    missing = [column for column in INTERNAL_COLUMN_MAP.values() if column not in telemetry.columns]
    if missing:
        raise ValueError(f"Telemetry CSV is missing normalized columns required by the app: {', '.join(missing)}.")

    telemetry["timestamp"] = pd.to_datetime(telemetry["timestamp"], errors="coerce")
    if telemetry["timestamp"].isna().all():
        raise ValueError("Telemetry CSV does not contain any valid timestamp values.")
    telemetry["command"] = telemetry["command"].astype(str).str.upper().str.strip()
    telemetry["operator_id"] = telemetry["operator_id"].astype(str).str.strip()
    telemetry["drone_id"] = telemetry["drone_id"].astype(str).str.strip()
    telemetry["latitude"] = pd.to_numeric(telemetry["latitude"], errors="coerce")
    telemetry["longitude"] = pd.to_numeric(telemetry["longitude"], errors="coerce")
    telemetry["altitude_m"] = pd.to_numeric(telemetry["altitude_m"], errors="coerce")
    telemetry["speed_mps"] = pd.to_numeric(telemetry["speed_mps"], errors="coerce").fillna(0.0)

    # Only drop fully empty records. Partially incomplete rows are preserved so
    # the rest of the dashboard can still use whatever fields remain available.
    telemetry = telemetry.dropna(how="all").reset_index(drop=True)
    telemetry = telemetry.sort_values("timestamp", na_position="last").reset_index(drop=True)
    telemetry["latitude_prev"] = telemetry["latitude"].shift(1)
    telemetry["longitude_prev"] = telemetry["longitude"].shift(1)
    telemetry["location_delta_m"] = telemetry.apply(_distance_from_previous, axis=1)
    telemetry["seconds_since_prev"] = (
        telemetry["timestamp"].diff().dt.total_seconds().fillna(0).clip(lower=0)
    )
    telemetry["derived_speed_mps"] = telemetry.apply(_derived_speed, axis=1)
    telemetry["command_repeat_count"] = (
        telemetry["command"].groupby((telemetry["command"] != telemetry["command"].shift()).cumsum()).cumcount() + 1
    )
    return telemetry.drop(columns=["latitude_prev", "longitude_prev"])


def validate_and_normalize_upload(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize upload headers and validate the expected telemetry schema."""
    normalized = df.copy()
    normalized.columns = [str(column).strip().lower().replace(" ", "_").replace("-", "_") for column in normalized.columns]

    alias_map: dict[str, str] = {}
    for column in normalized.columns:
        if column in OPTIONAL_UPLOAD_ALIASES:
            target = OPTIONAL_UPLOAD_ALIASES[column]
            if target not in normalized.columns:
                alias_map[column] = target
    normalized = normalized.rename(columns=alias_map)

    missing = [column for column in REQUIRED_UPLOAD_COLUMNS if column not in normalized.columns]
    if missing:
        raise ValueError(
            "Telemetry schema validation failed. Missing required columns: "
            f"{', '.join(missing)}."
        )

    return normalized.rename(columns=INTERNAL_COLUMN_MAP)


def _distance_from_previous(row: pd.Series) -> float:
    if row.name == 0:
        return 0.0
    return haversine_meters(
        row["latitude"],
        row["longitude"],
        row["latitude_prev"],
        row["longitude_prev"],
    )


def _derived_speed(row: pd.Series) -> float:
    seconds = row["seconds_since_prev"]
    if seconds <= 0:
        return 0.0
    return row["location_delta_m"] / seconds


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Approximate geodesic distance using the haversine formula."""
    from math import asin, cos, radians, sin, sqrt

    if pd.isna(lat1) or pd.isna(lon1) or pd.isna(lat2) or pd.isna(lon2):
        return 0.0

    earth_radius_m = 6_371_000
    lat1_rad, lon1_rad, lat2_rad, lon2_rad = map(radians, [lat1, lon1, lat2, lon2])
    delta_lat = lat2_rad - lat1_rad
    delta_lon = lon2_rad - lon1_rad
    a = (
        sin(delta_lat / 2) ** 2
        + cos(lat1_rad) * cos(lat2_rad) * sin(delta_lon / 2) ** 2
    )
    return 2 * earth_radius_m * asin(sqrt(a))
