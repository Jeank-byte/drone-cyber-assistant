from __future__ import annotations

import json
from datetime import date, datetime

import numpy as np
import pandas as pd
from PIL import Image


def alerts_to_csv_bytes(alerts: pd.DataFrame) -> bytes:
    return alerts.to_csv(index=False).encode("utf-8")


def results_to_json_bytes(summary: dict, alerts: pd.DataFrame) -> bytes:
    payload = {
        "mission_risk": summary,
        "alerts": json.loads(alerts.to_json(orient="records", date_format="iso")),
    }
    return json.dumps(sanitize_for_json(payload), indent=2).encode("utf-8")


def sanitize_for_json(obj):
    """Convert app objects into JSON-safe values before export.

    Raw image objects, pandas timestamps, and numpy scalars are convenient at
    runtime but cannot be serialized directly with json.dumps(...).
    """
    if isinstance(obj, dict):
        return {str(key): sanitize_for_json(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [sanitize_for_json(item) for item in obj]
    if isinstance(obj, tuple):
        return [sanitize_for_json(item) for item in obj]
    if isinstance(obj, set):
        return [sanitize_for_json(item) for item in sorted(obj)]
    if isinstance(obj, Image.Image):
        return {"type": "image", "width": int(obj.width), "height": int(obj.height)}
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if pd.isna(obj):
        return None
    return obj
