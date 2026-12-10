"""Configuration for Member 4 ML & ETA Prediction Service."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = BASE_DIR.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DATA_DIR = BASE_DIR / "data"
DAILY_LOGS_DIR = WORKSPACE_DIR / "daily_gps_logs"

# Real GPS Logger CSV exports located in the workspace root.
# Timestamps in BasicAirData GPS Logger CSVs are UTC; IST is UTC+05:30.
IST_OFFSET_MINUTES = 330

REAL_ROUTE_LOGS = [
    {
        "route_id": "route_yuvakshetra_1",
        "route_name": "Anicode - Yuvakshetra",
        "filename": "20261202-080728 - Yuvakshetra 1.txt",
        "inferred_terminal_name": "Yuvakshetra College (End)",
        "default_avg_speed_kmh": 34.9,
        "scheduled_departure_ist": "08:07",
    },
    {
        "route_id": "route_chittur_hajimahal",
        "route_name": "Chittur - Haji Mahal",
        "filename": "20261203-095236 - Chittur - haji mahal.txt",
        "inferred_terminal_name": "Haji Mahal (End)",
        "default_avg_speed_kmh": 25.0,
        "scheduled_departure_ist": "09:52",
    },
    {
        "route_id": "route_puthunagaram_chittur",
        "route_name": "Puthunagaram - Chittur",
        "filename": "20261203-140748 - Puthunagaram to chittur.txt",
        "inferred_terminal_name": None,
        "default_avg_speed_kmh": 28.0,
        "scheduled_departure_ist": "14:07",
    },
    {
        "route_id": "route_nemmara_college",
        "route_name": "Nemmara - Yuvakshetra (College)",
        "filename": "20261210-071455 - College.txt",
        "inferred_terminal_name": None,
        "default_avg_speed_kmh": 29.6,
        "scheduled_departure_ist": "07:14",
    },
]

# GPS filtering & fallback thresholds (SRS §3.3 & §4.4)
MAX_VALID_ACCURACY_M = 25.0
MAX_VALID_SPEED_KMH = 100.0
STATIONARY_SPEED_KMH = 2.0
MAX_OFF_ROUTE_DISTANCE_KM = 0.35
STOP_PASSED_RADIUS_KM = 0.06  # 60 meters
NEARBY_STOP_THRESHOLD_KM = 2.0
ROLLING_SPEED_WINDOW = 5

# Feature list aligned with SRS §3.3
FEATURE_COLUMNS = [
    "remaining_distance_km",
    "current_speed_kmh",
    "time_of_day_min",
    "day_of_week",
    "historical_travel_duration_min",
]
