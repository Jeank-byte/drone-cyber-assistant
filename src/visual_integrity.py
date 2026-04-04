from __future__ import annotations

from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image

from src.detection import MissionContext


def analyze_visual_integrity(
    image_bytes: bytes,
    telemetry: pd.DataFrame,
    mission_context: MissionContext,
    image_name: str | None = None,
) -> dict:
    """Run a lightweight image/telemetry consistency check for demos."""
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    features = extract_image_features(image)
    detected_environment, confidence = classify_environment(features)
    consistency = compare_visual_with_telemetry(
        detected_environment,
        confidence,
        telemetry,
        mission_context,
    )
    return {
        "image": image,
        # Raw PIL images are useful for rendering in Streamlit, but JSON export
        # must use plain metadata rather than binary/image objects.
        "image_metadata": {
            "filename": image_name or "uploaded_image",
            "width": int(image.width),
            "height": int(image.height),
        },
        "detected_environment": detected_environment,
        "expected_environment": consistency["expected_environment"],
        "confidence": confidence,
        "consistency": consistency["status"],
        "severity": consistency["severity"],
        "explanation": consistency["explanation"],
        "checks": consistency["checks"],
    }


def extract_image_features(image: Image.Image) -> dict:
    """Use simple color, edge, and structure heuristics instead of a heavy CV model."""
    resized = image.resize((224, 224))
    pixels = np.asarray(resized).astype(np.float32) / 255.0

    red = pixels[:, :, 0]
    green = pixels[:, :, 1]
    blue = pixels[:, :, 2]
    brightness = pixels.mean(axis=2)

    # Edge density is a simple proxy for man-made structure and clutter.
    gradient_x = np.abs(np.diff(brightness, axis=1))
    gradient_y = np.abs(np.diff(brightness, axis=0))
    edge_density = float((gradient_x.mean() + gradient_y.mean()) / 2.0)

    # Strong horizontal/vertical gradients are a lightweight stand-in for
    # building edges, rooftops, roads, and other rectilinear urban patterns.
    strong_edges_x = gradient_x > 0.12
    strong_edges_y = gradient_y > 0.12
    strong_edge_ratio = float((strong_edges_x.mean() + strong_edges_y.mean()) / 2.0)
    axis_aligned_ratio = float(
        (
            strong_edges_x.sum() + strong_edges_y.sum()
        ) / max(1, strong_edges_x.size + strong_edges_y.size)
    )

    # Built surfaces often appear neutral gray/tan rather than purely green.
    neutral_surface_ratio = float(
        (
            (np.abs(red - green) < 0.08)
            & (np.abs(green - blue) < 0.08)
            & (brightness > 0.22)
            & (brightness < 0.82)
        ).mean()
    )
    warm_surface_ratio = float(
        (
            (red > green * 0.92)
            & (green > blue * 0.92)
            & (brightness > 0.25)
            & (brightness < 0.8)
        ).mean()
    )

    return {
        "green_ratio": float((green > red + 0.05).mean()),
        "blue_ratio": float((blue > red + 0.04).mean()),
        "gray_ratio": float((np.abs(red - green) < 0.05).mean() * (np.abs(green - blue) < 0.05).mean()),
        "edge_density": edge_density,
        "strong_edge_ratio": strong_edge_ratio,
        "axis_aligned_ratio": axis_aligned_ratio,
        "neutral_surface_ratio": neutral_surface_ratio,
        "warm_surface_ratio": warm_surface_ratio,
        "brightness_mean": float(brightness.mean()),
    }


def classify_environment(features: dict) -> tuple[str, float]:
    """Map lightweight image features to a demo-friendly environment label."""
    green_ratio = features["green_ratio"]
    edge_density = features["edge_density"]
    gray_ratio = features["gray_ratio"]
    blue_ratio = features["blue_ratio"]
    strong_edge_ratio = features["strong_edge_ratio"]
    axis_aligned_ratio = features["axis_aligned_ratio"]
    neutral_surface_ratio = features["neutral_surface_ratio"]
    warm_surface_ratio = features["warm_surface_ratio"]

    # Urban aerial scenes are defined more by dense, structured edges and built
    # surfaces than by the absence of green. This prevents city blocks with
    # parks or tree cover from being mislabeled as rural.
    urban_structure_score = (
        edge_density * 2.8
        + strong_edge_ratio * 1.8
        + axis_aligned_ratio * 1.6
        + neutral_surface_ratio * 1.2
        + warm_surface_ratio * 0.6
    )
    rural_openness_score = (
        green_ratio * 2.2
        + max(0.0, 0.10 - edge_density) * 3.5
        + max(0.0, 0.08 - strong_edge_ratio) * 2.0
    )

    if urban_structure_score > 0.95 and strong_edge_ratio > 0.06 and axis_aligned_ratio > 0.04:
        return "urban", min(0.93, 0.5 + urban_structure_score * 0.24)
    if gray_ratio > 0.38 and edge_density > 0.10:
        return "infrastructure", min(0.91, 0.55 + gray_ratio)
    if rural_openness_score > 0.95 and green_ratio > 0.30 and edge_density < 0.11:
        return "rural", min(0.9, 0.45 + rural_openness_score * 0.22)
    if edge_density > 0.12 and (neutral_surface_ratio > 0.22 or blue_ratio > 0.18):
        return "urban", min(0.88, 0.45 + edge_density * 2.0)
    return "unknown", 0.46


def compare_visual_with_telemetry(
    detected_environment: str,
    confidence: float,
    telemetry: pd.DataFrame,
    mission_context: MissionContext,
) -> dict:
    checks: list[str] = []
    mismatches: list[str] = []
    severity = "warning"

    expected_environment, alternate_environments = infer_expected_environment(mission_context, telemetry)
    if expected_environment is not None:
        checks.append(f"Expected environment from telemetry/mission context: {expected_environment}.")
        if alternate_environments:
            checks.append(f"Secondary contextual cues: {', '.join(alternate_environments)}.")
        # Compare against the primary expected environment strictly so the app
        # never reports a Match when the detected terrain disagrees with the
        # strongest telemetry/mission-context signal.
        if detected_environment != "unknown" and detected_environment != expected_environment:
            mismatches.append(
                f"Image suggests `{detected_environment}` terrain while telemetry context expects `{expected_environment}`."
            )

    altitude_mean = derive_average_altitude(telemetry)
    if altitude_mean is not None:
        checks.append(f"Average telemetry altitude: {altitude_mean:.1f} m.")
        if mission_context.mission_type == "Infrastructure Inspection" and altitude_mean > 60:
            mismatches.append("Inspection profile is operating unusually high for close-asset imagery validation.")
        if mission_context.mission_type == "Emergency Response" and altitude_mean < 15:
            checks.append("Low-altitude emergency response flight is plausible but tightly constrained.")

    if detected_environment == "rural" and mission_context.mission_type == "Infrastructure Inspection":
        mismatches.append("Inspection mission usually expects visible built structures, not open rural terrain.")
    if detected_environment == "infrastructure" and mission_context.mission_type == "Delivery":
        checks.append("Built infrastructure is consistent with urban delivery corridors.")

    if confidence < 0.5:
        explanation = (
            "Visual environment classification confidence is low. Treat the image result as advisory only "
            "and rely more heavily on telemetry and mission context."
        )
        return {
            "status": "Advisory",
            "severity": "warning",
            "expected_environment": expected_environment,
            "explanation": explanation,
            "checks": checks,
        }

    if mismatches:
        severity = "critical" if confidence >= 0.8 else "warning"
        explanation = "Visual integrity mismatch detected. " + " ".join(mismatches)
        return {
            "status": "Mismatch",
            "severity": severity,
            "expected_environment": expected_environment,
            "explanation": explanation,
            "checks": checks,
        }

    explanation = (
        f"Visual integrity check is consistent. Image appears to show `{detected_environment}` terrain and does not "
        "conflict with mission profile, altitude, or available telemetry context."
    )
    return {
        "status": "Match",
        "severity": "info",
        "expected_environment": expected_environment,
        "explanation": explanation,
        "checks": checks,
    }


def infer_expected_environment(mission_context: MissionContext, telemetry: pd.DataFrame) -> tuple[str | None, list[str]]:
    expected: list[str] = []
    location_text = mission_context.location.lower()

    if any(keyword in location_text for keyword in ["urban", "city", "downtown", "corridor"]):
        expected.append("urban")
    if any(keyword in location_text for keyword in ["farm", "field", "rural", "forest"]):
        expected.append("rural")
    if any(keyword in location_text for keyword in ["plant", "bridge", "tower", "inspection", "facility", "industrial"]):
        expected.append("infrastructure")

    if mission_context.mission_type == "Infrastructure Inspection":
        expected.append("infrastructure")
    elif mission_context.mission_type == "Delivery":
        expected.extend(["urban", "infrastructure"])
    elif mission_context.mission_type == "Reconnaissance":
        expected.extend(["urban", "rural"])

    if telemetry is not None and {"latitude", "longitude"}.issubset(telemetry.columns):
        lat_span = float((telemetry["latitude"].max() - telemetry["latitude"].min()) if not telemetry.empty else 0.0)
        lon_span = float((telemetry["longitude"].max() - telemetry["longitude"].min()) if not telemetry.empty else 0.0)
        if lat_span < 0.004 and lon_span < 0.004 and mission_context.mission_type == "Infrastructure Inspection":
            expected.append("infrastructure")

    unique_expected = list(dict.fromkeys(expected))
    if not unique_expected:
        return None, []
    return unique_expected[0], unique_expected[1:]


def derive_average_altitude(telemetry: pd.DataFrame) -> float | None:
    if telemetry is None or "altitude_m" not in telemetry.columns or telemetry["altitude_m"].dropna().empty:
        return None
    return float(telemetry["altitude_m"].dropna().mean())
