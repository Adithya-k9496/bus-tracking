"""FastAPI + Socket.IO microservice exposing live ML ETA, delay, and map data."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import socketio
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .config import (
    ARTIFACTS_DIR,
    BASE_DIR,
    DAILY_LOGS_DIR,
    REAL_ROUTE_LOGS,
    ROLLING_SPEED_WINDOW,
    WORKSPACE_DIR,
)
from .eta_predictor import ETAPredictor, parse_timestamp_ist
from .preprocess import parse_gps_logger_csv

fastapi_app = FastAPI(
    title="Smart Bus ETA ML Agent",
    description=(
        "Random Forest + Conventional fallback ETA, delay, diversion, "
        "Socket.IO live tracking, and usual arrival schedule API for the Smart Bus Tracking System."
    ),
    version="1.1.0",
)

fastapi_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

sio = socketio.AsyncServer(async_mode="asgi", cors_allowed_origins="*")
predictor = ETAPredictor()

# In-memory live trip tracking keyed by bus_id
LIVE_BUS_STATE: Dict[str, Dict[str, Any]] = {}


class PredictETARequest(BaseModel):
    route_id: str = Field(..., description="Target route identifier, e.g. route_yuvakshetra_1")
    lat: float = Field(..., description="Current bus latitude")
    lon: float = Field(..., description="Current bus longitude")
    speed_kmh: Optional[float] = Field(
        None, description="Current bus speed in km/h (use either speed_kmh or speed_ms)"
    )
    speed_ms: Optional[float] = Field(
        None, description="Optional raw GPS speed in m/s (converted to km/h if speed_kmh omitted)"
    )
    timestamp: Optional[str] = Field(
        None, description="ISO timestamp (IST assumed if naive; UTC converted to IST)"
    )
    accuracy_m: Optional[float] = Field(
        None, description="GPS horizontal accuracy in meters (>25m triggers fallback)"
    )
    min_route_km: Optional[float] = Field(
        None, description="Optional monotonic minimum progress distance along route (km)"
    )
    recent_speeds_kmh: Optional[List[float]] = Field(
        None, description="Optional recent speed readings in km/h for rolling smoothing"
    )
    skipped_stop_ids: Optional[List[str]] = Field(
        None, description="Stop IDs marked not_served due to an active route diversion"
    )
    detour_extra_distance_km: float = Field(
        0.0, ge=0.0, description="Extra detour distance added by an active diversion (km)"
    )
    detour_polyline: Optional[List[List[float]]] = Field(
        None, description="Optional diverted polyline as [[lat, lon], ...]"
    )
    scheduled_departure_ist: Optional[str] = Field(
        None, description="Optional HH:MM trip departure time override (IST)"
    )
    fallback_remaining_distance_km: Optional[float] = Field(
        None, ge=0.0, description="Remaining distance hint when route_id is unseen"
    )
    detour_start_km: Optional[float] = Field(
        None, ge=0.0, description="Route km where the diversion begins (extra km applies from here)"
    )


@fastapi_app.get("/health")
def health() -> Dict[str, Any]:
    """Service readiness check."""
    selected_method = (
        predictor.bundle.get("selected_method") if predictor.bundle else "conventional"
    )
    return {
        "status": "ok",
        "model_loaded": predictor.bundle is not None,
        "routes_loaded": len(predictor.routes),
        "selected_method": selected_method,
    }


@fastapi_app.get("/routes")
def list_routes() -> Dict[str, Any]:
    """List all trained routes with distances and average speeds."""
    return {"routes": predictor.list_routes()}


@fastapi_app.get("/routes/{route_id}/schedule")
def get_route_schedule(
    route_id: str,
    scheduled_departure_ist: Optional[str] = Query(
        None, description="Optional HH:MM departure time override in IST"
    ),
) -> Dict[str, Any]:
    """Return railway-style scheduled & usual ('usually comes at') arrival times per stop."""
    schedule = predictor.get_route_schedule(
        route_id=route_id,
        scheduled_departure_ist=scheduled_departure_ist,
    )
    if schedule is None:
        raise HTTPException(status_code=404, detail=f"Unknown route_id: {route_id}")
    return schedule


@fastapi_app.post("/predict-eta")
def predict_eta(payload: PredictETARequest) -> Dict[str, Any]:
    """Predict per-stop ETA, expected clock time, delay, and diversion status."""
    if payload.speed_kmh is not None:
        resolved_speed_kmh = float(payload.speed_kmh)
    elif payload.speed_ms is not None:
        resolved_speed_kmh = float(payload.speed_ms) * 3.6
    else:
        resolved_speed_kmh = 0.0

    try:
        return predictor.predict_route_eta(
            route_id=payload.route_id,
            lat=payload.lat,
            lon=payload.lon,
            speed_kmh=resolved_speed_kmh,
            timestamp=payload.timestamp,
            accuracy_m=payload.accuracy_m,
            min_route_km=payload.min_route_km,
            recent_speeds_kmh=payload.recent_speeds_kmh,
            skipped_stop_ids=payload.skipped_stop_ids,
            detour_extra_distance_km=payload.detour_extra_distance_km,
            detour_polyline=payload.detour_polyline,
            scheduled_departure_ist=payload.scheduled_departure_ist,
            fallback_remaining_distance_km=payload.fallback_remaining_distance_km,
            detour_start_km=payload.detour_start_km,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _resolve_route_log_files(route_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """List primary and daily GPS logger CSV files available for UI selection/replay."""
    items: List[Dict[str, Any]] = []
    for cfg in REAL_ROUTE_LOGS:
        if route_id and cfg["route_id"] != route_id:
            continue
        primary_path = WORKSPACE_DIR / cfg["filename"]
        if primary_path.exists():
            items.append(
                {
                    "route_id": cfg["route_id"],
                    "route_name": cfg["route_name"],
                    "filename": cfg["filename"],
                    "source": "primary",
                    "scheduled_departure_ist": cfg["scheduled_departure_ist"],
                    "_path": primary_path,
                }
            )
        daily_dir = DAILY_LOGS_DIR / cfg["route_id"]
        if daily_dir.exists():
            for p in sorted(daily_dir.glob("*.txt")):
                if p.name == cfg["filename"]:
                    continue
                items.append(
                    {
                        "route_id": cfg["route_id"],
                        "route_name": cfg["route_name"],
                        "filename": p.name,
                        "source": "daily",
                        "scheduled_departure_ist": cfg["scheduled_departure_ist"],
                        "_path": p,
                    }
                )
    return items


@fastapi_app.get("/", response_class=HTMLResponse)
def live_dashboard() -> HTMLResponse:
    """Serve clean interactive Where-Is-My-Bus Live Tracker & ML ETA UI."""
    ui_path = BASE_DIR / "ui.html"
    if not ui_path.exists():
        raise HTTPException(status_code=404, detail="ui.html not found")
    return HTMLResponse(content=ui_path.read_text(encoding="utf-8"))


@fastapi_app.get("/gps-logs")
def list_gps_logs() -> Dict[str, Any]:
    """List selectable primary & daily GPS logger datasets."""
    logs = []
    for item in _resolve_route_log_files():
        logs.append({k: v for k, v in item.items() if k != "_path"})
    return {"logs": logs}


@fastapi_app.get("/gps-logs/{route_id}/replay")
def replay_gps_log(
    route_id: str,
    filename: Optional[str] = Query(None, description="Specific GPS logger .txt filename"),
    samples: int = Query(40, ge=5, le=120, description="Number of replay points along the trip"),
) -> Dict[str, Any]:
    """Return evenly sampled real GPS trackpoints for a selected GPS logger file."""
    matches = _resolve_route_log_files(route_id=route_id)
    if not matches:
        raise HTTPException(status_code=404, detail=f"No GPS logs found for route_id: {route_id}")

    chosen = matches[0]
    if filename:
        found = next((m for m in matches if m["filename"] == filename), None)
        if found is None:
            raise HTTPException(status_code=404, detail=f"GPS log not found: {filename}")
        chosen = found

    _, trackpoints = parse_gps_logger_csv(Path(chosen["_path"]))
    if trackpoints.empty:
        return {"route_id": route_id, "filename": chosen["filename"], "points": []}

    count = min(samples, len(trackpoints))
    indices = np.linspace(0, len(trackpoints) - 1, num=count, dtype=int)
    points: List[Dict[str, Any]] = []
    denom = max(1, len(trackpoints) - 1)
    for idx in indices:
        row = trackpoints.iloc[int(idx)]
        points.append(
            {
                "progress_pct": int(round((int(idx) / denom) * 100)),
                "timestamp_ist": row["timestamp_ist"].strftime("%Y-%m-%d %H:%M:%S"),
                "lat": round(float(row["lat"]), 7),
                "lon": round(float(row["lon"]), 7),
                "speed_kmh": round(float(row["smoothed_speed_kmh"]), 2),
                "accuracy_m": round(float(row["accuracy_m"]), 1),
            }
        )

    return {
        "route_id": route_id,
        "route_name": chosen["route_name"],
        "filename": chosen["filename"],
        "source": chosen["source"],
        "points": points,
    }


@fastapi_app.get("/predict-by-route")
def predict_by_route(
    route_id: Literal[
        "route_yuvakshetra_1",
        "route_chittur_hajimahal",
        "route_puthunagaram_chittur",
        "route_nemmara_college",
    ] = Query("route_yuvakshetra_1", description="Select GPS logger route"),
    progress_pct: int = Query(
        35, ge=0, le=95, description="Simulated position along recorded route (0-95%)"
    ),
    scheduled_departure_ist: Optional[str] = Query(
        None, description="Optional HH:MM trip departure time"
    ),
) -> Dict[str, Any]:
    """Clean, no-JSON route selector prediction for quick Swagger UI testing."""
    replay = replay_gps_log(route_id=route_id, filename=None, samples=25)
    pts = replay.get("points", [])
    if not pts:
        raise HTTPException(status_code=404, detail="No GPS points available for route")

    chosen_pt = min(pts, key=lambda p: abs(p["progress_pct"] - progress_pct))
    full = predictor.predict_route_eta(
        route_id=route_id,
        lat=chosen_pt["lat"],
        lon=chosen_pt["lon"],
        speed_kmh=chosen_pt["speed_kmh"],
        timestamp=chosen_pt["timestamp_ist"],
        accuracy_m=chosen_pt["accuracy_m"],
        scheduled_departure_ist=scheduled_departure_ist,
    )

    clean_stops = [
        {
            "stop": s["stop_name"],
            "status": s["status"],
            "remaining_km": s["remaining_distance_km"],
            "eta_min": s["eta_minutes"],
            "eta_text": s.get("eta_text"),
            "margin_min": s.get("error_margin_min"),
            "expected": s["expected_arrival_time"],
            "scheduled": s["scheduled_time"],
            "usually": s["usual_window"],
            "delay": s["delay_status"],
        }
        for s in full.get("stops", [])
    ]

    return {
        "route": full["route_name"],
        "gps_log_used": replay["filename"],
        "bus_progress": f"{full['current_route_km']:.2f} / {full['total_route_km']:.2f} km",
        "current_speed_kmh": full["current_speed_kmh"],
        "next_stop": full["next_stop_name"],
        "next_eta_min": full["next_stop_eta_min"],
        "expected_arrival": full["next_stop_expected_arrival"],
        "delay_status": full["overall_delay_status"],
        "engine": full["method_used"],
        "stops": clean_stops,
    }


@fastapi_app.get("/model-metrics")
def get_model_metrics() -> Dict[str, Any]:
    """Return MAE/RMSE evaluation comparing Random Forest vs Conventional ETA."""
    report_path = ARTIFACTS_DIR / "metrics_report.json"
    if not report_path.exists():
        raise HTTPException(
            status_code=404,
            detail="metrics_report.json not found; run python -m ml_eta.train_eval first.",
        )
    with report_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@fastapi_app.get("/accuracy-panel")
def get_accuracy_panel() -> Dict[str, Any]:
    """Data for the admin accuracy panel (SRS 3.6): per-route MAE/RMSE of both methods,
    the method currently selected, and the trend over time (one point per retraining)."""
    report_path = ARTIFACTS_DIR / "metrics_report.json"
    if not report_path.exists():
        raise HTTPException(
            status_code=404,
            detail="metrics_report.json not found; run python -m ml_eta.retrain_daily first.",
        )
    with report_path.open("r", encoding="utf-8") as fh:
        report = json.load(fh)

    held = report["held_out_trip_evaluation"]

    def mr(block: Dict[str, Any]) -> Dict[str, Any]:
        return {"mae_min": block["mae_min"], "rmse_min": block["rmse_min"]}

    routes = []
    for route_id, block in held["by_route"].items():
        item: Dict[str, Any] = {
            "route_id": route_id,
            "route_name": (predictor.routes.get(route_id) or {}).get("route_name", route_id),
            "random_forest": mr(block["random_forest"]),
            "conventional": mr(block["conventional"]),
            "lower_error_method": (
                "random_forest"
                if block["random_forest"]["mae_min"] <= block["conventional"]["mae_min"]
                else "conventional"
            ),
        }
        if "conventional_avg_speed" in block:
            item["conventional_avg_speed"] = mr(block["conventional_avg_speed"])
        routes.append(item)

    history_path = ARTIFACTS_DIR / "metrics_history.json"
    trend: List[Dict[str, Any]] = []
    if history_path.exists():
        try:
            with history_path.open("r", encoding="utf-8") as fh:
                raw = json.load(fh)
            trend = raw if isinstance(raw, list) else []
        except (json.JSONDecodeError, OSError):
            trend = []

    real_hold = (report.get("real_trip_holdout") or {}).get("overall")
    return {
        "selected_method": report["selected_method"],
        "overall": {m: mr(v) for m, v in held["overall"].items() if isinstance(v, dict) and "mae_min" in v},
        "routes": routes,
        "real_trip_holdout": ({m: mr(v) for m, v in real_hold.items()} if real_hold else None),
        "trend": trend,
        "data_note": report.get("held_out_set_note"),
    }


class LiveLocationRequest(PredictETARequest):
    bus_id: str = Field("bus_live_1", description="Bus identifier for live Socket.IO rooms")
    allow_backward: bool = Field(
        False, description="Allow backward scrubbing along route (used by replay simulator)"
    )
    record_for_training: bool = Field(
        False, description="Buffer trackpoints so completed trip can be saved to daily_gps_logs"
    )


def _safe_bus_slug(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip()).strip("_")
    return slug or "bus"


def _save_live_trip_csv(route_id: str, bus_id: str, points: List[Dict[str, Any]]) -> Optional[str]:
    """Save recorded live GPS points in BasicAirData CSV format for daily retraining."""
    if len(points) < 10:
        return None
    target_dir = DAILY_LOGS_DIR / route_id
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    filename = f"{stamp} - Live_{_safe_bus_slug(bus_id)}.txt"
    out_path = target_dir / filename

    lines = [
        "type,date time,latitude,longitude,accuracy(m),altitude(m),geoid_height(m),speed(m/s),bearing(deg),sat_used,sat_inview,name,desc"
    ]
    for pt in points:
        dt_utc = parse_timestamp_ist(pt.get("timestamp")).astimezone(timezone.utc)
        speed_ms = max(0.0, float(pt.get("speed_kmh", 0.0)) / 3.6)
        acc = float(pt.get("accuracy_m") if pt.get("accuracy_m") is not None else 10.0)
        lines.append(
            f"T,{dt_utc.strftime('%Y-%m-%d %H:%M:%S.000')},{float(pt['lat']):.8f},"
            f"{float(pt['lon']):.8f},{acc:.2f},,,{speed_ms:.3f},,,,,"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return filename


def _process_live_location(data: Dict[str, Any]) -> Dict[str, Any]:
    """Update stateful live bus tracking and compute per-stop ML/fallback ETAs."""
    route_id = str(data.get("route_id", "")).strip()
    if not route_id:
        raise ValueError("route_id is required")

    bus_id = str(data.get("bus_id") or f"bus_{route_id}")
    lat = float(data["lat"])
    lon = float(data["lon"])

    if data.get("speed_kmh") is not None:
        raw_speed_kmh = float(data["speed_kmh"])
    elif data.get("speed_ms") is not None:
        raw_speed_kmh = float(data["speed_ms"]) * 3.6
    else:
        raw_speed_kmh = 0.0

    accuracy_m = float(data["accuracy_m"]) if data.get("accuracy_m") is not None else None
    allow_backward = bool(data.get("allow_backward", False))
    record_for_training = bool(data.get("record_for_training", False))

    prev = LIVE_BUS_STATE.get(bus_id)
    if prev and prev.get("route_id") == route_id and prev.get("active"):
        recent_speeds: List[float] = list(prev.get("recent_speeds_kmh", []))
        min_route_km = None if allow_backward else prev.get("max_route_km")
        recorded_points: List[Dict[str, Any]] = list(prev.get("recorded_points", []))
    else:
        recent_speeds = []
        min_route_km = None
        recorded_points = []

    if data.get("recent_speeds_kmh"):
        recent_speeds = [float(s) for s in data["recent_speeds_kmh"]][-ROLLING_SPEED_WINDOW:]
    else:
        recent_speeds = (recent_speeds + [raw_speed_kmh])[-ROLLING_SPEED_WINDOW:]

    eta = predictor.predict_route_eta(
        route_id=route_id,
        lat=lat,
        lon=lon,
        speed_kmh=raw_speed_kmh,
        timestamp=data.get("timestamp"),
        accuracy_m=accuracy_m,
        min_route_km=min_route_km,
        recent_speeds_kmh=recent_speeds,
        skipped_stop_ids=data.get("skipped_stop_ids"),
        detour_extra_distance_km=float(data.get("detour_extra_distance_km") or 0.0),
        detour_polyline=data.get("detour_polyline"),
        scheduled_departure_ist=data.get("scheduled_departure_ist"),
        fallback_remaining_distance_km=data.get("fallback_remaining_distance_km"),
        detour_start_km=data.get("detour_start_km"),
    )

    if record_for_training and eta.get("gps_valid"):
        recorded_points.append(
            {
                "lat": lat,
                "lon": lon,
                "speed_kmh": raw_speed_kmh,
                "accuracy_m": accuracy_m if accuracy_m is not None else 10.0,
                "timestamp": eta["timestamp_ist"],
            }
        )

    cur_km = eta.get("current_route_km")
    prev_max = prev.get("max_route_km") if (prev and prev.get("route_id") == route_id) else None
    if allow_backward or prev_max is None or cur_km is None:
        new_max_km = cur_km
    else:
        new_max_km = max(float(prev_max), float(cur_km))

    enriched = {
        **eta,
        "bus_id": bus_id,
        "lat": round(lat, 7),
        "lon": round(lon, 7),
        "accuracy_m": accuracy_m,
        "live_active": True,
    }

    LIVE_BUS_STATE[bus_id] = {
        "bus_id": bus_id,
        "route_id": route_id,
        "active": True,
        "record_for_training": record_for_training,
        "max_route_km": new_max_km,
        "recent_speeds_kmh": recent_speeds,
        "recorded_points": recorded_points[-5000:],
        "last_eta": enriched,
    }
    return enriched


@fastapi_app.get("/routes/{route_id}/map")
def get_route_map(route_id: str) -> Dict[str, Any]:
    """Return full route polyline and stops for Leaflet + OpenStreetMap rendering."""
    meta = predictor.routes.get(route_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Unknown route_id: {route_id}")
    return {
        "route_id": route_id,
        "route_name": meta["route_name"],
        "total_distance_km": meta["total_distance_km"],
        "observed_avg_speed_kmh": meta["observed_avg_speed_kmh"],
        "scheduled_departure_ist": meta["scheduled_departure_ist"],
        "polyline": meta["polyline"],
        "stops": [
            {
                "stop_id": s["stop_id"],
                "stop_index": s["stop_index"],
                "stop_name": s["stop_name"],
                "lat": s["lat"],
                "lon": s["lon"],
                "distance_from_start_km": s["distance_from_start_km"],
            }
            for s in meta["stops"]
        ],
    }


@fastapi_app.get("/live/buses")
def get_live_buses(route_id: Optional[str] = Query(None)) -> Dict[str, Any]:
    """List currently active/recent live buses and their latest ETAs."""
    buses = []
    for state in LIVE_BUS_STATE.values():
        if route_id and state["route_id"] != route_id:
            continue
        if state.get("last_eta"):
            buses.append(state["last_eta"])
    return {"buses": buses}


@fastapi_app.post("/live/location")
async def post_live_location(payload: LiveLocationRequest) -> Dict[str, Any]:
    """HTTP bridge for Node.js/driver apps: computes live ETA and broadcasts via Socket.IO."""
    try:
        enriched = _process_live_location(payload.model_dump())
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    await sio.emit("bus:eta_update", enriched, room=f"route:{payload.route_id}")
    return enriched


@fastapi_app.post("/reload-model")
def reload_model() -> Dict[str, Any]:
    """Reload trained Random Forest model and route metadata after running retrain_daily."""
    predictor.reload()
    return {
        "status": "reloaded",
        "model_loaded": predictor.bundle is not None,
        "routes_loaded": len(predictor.routes),
    }


@sio.event
async def connect(sid: str, environ: Dict[str, Any]) -> None:
    await sio.emit("server:ready", {"status": "connected", "sid": sid}, to=sid)


@sio.event
async def disconnect(sid: str) -> None:
    return None


@sio.on("passenger:join")
async def on_passenger_join(sid: str, data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    route_id = str((data or {}).get("route_id", "")).strip()
    if not route_id:
        return {"ok": False, "error": "route_id is required"}

    room = f"route:{route_id}"
    await sio.enter_room(sid, room)

    latest = next(
        (
            state["last_eta"]
            for state in LIVE_BUS_STATE.values()
            if state["route_id"] == route_id and state.get("active") and state.get("last_eta")
        ),
        None,
    )
    if latest is not None:
        await sio.emit("bus:eta_update", latest, to=sid)
    return {"ok": True, "room": room, "has_live_bus": latest is not None}


@sio.on("passenger:leave")
async def on_passenger_leave(sid: str, data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    route_id = str((data or {}).get("route_id", "")).strip()
    if route_id:
        await sio.leave_room(sid, f"route:{route_id}")
    return {"ok": True}


@sio.on("driver:start_trip")
async def on_driver_start_trip(sid: str, data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    payload = data or {}
    route_id = str(payload.get("route_id", "")).strip()
    bus_id = str(payload.get("bus_id") or f"bus_{route_id}")
    if not route_id:
        return {"ok": False, "error": "route_id is required"}

    room = f"route:{route_id}"
    await sio.enter_room(sid, room)
    LIVE_BUS_STATE[bus_id] = {
        "bus_id": bus_id,
        "route_id": route_id,
        "active": True,
        "record_for_training": bool(payload.get("record_for_training", False)),
        "max_route_km": None,
        "recent_speeds_kmh": [],
        "recorded_points": [],
        "last_eta": None,
    }
    status_evt = {"status": "started", "route_id": route_id, "bus_id": bus_id}
    await sio.emit("bus:trip_status", status_evt, room=room)
    return {"ok": True, **status_evt}


@sio.on("driver:location")
async def on_driver_location(sid: str, data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    try:
        enriched = _process_live_location(data or {})
    except (ValueError, KeyError) as exc:
        err = {"ok": False, "error": str(exc)}
        await sio.emit("driver:error", err, to=sid)
        return err

    room = f"route:{enriched['route_id']}"
    await sio.enter_room(sid, room)
    await sio.emit("bus:eta_update", enriched, room=room)
    return {"ok": True, "eta": enriched}


@sio.on("driver:end_trip")
async def on_driver_end_trip(sid: str, data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    payload = data or {}
    route_id = str(payload.get("route_id", "")).strip()
    bus_id = str(payload.get("bus_id") or f"bus_{route_id}")
    save_flag = bool(payload.get("save_to_daily_logs", False))

    state = LIVE_BUS_STATE.get(bus_id)
    saved_file: Optional[str] = None
    if state:
        state["active"] = False
        if save_flag or state.get("record_for_training"):
            saved_file = _save_live_trip_csv(
                route_id or state["route_id"],
                bus_id,
                state.get("recorded_points", []),
            )

    target_route = route_id or (state["route_id"] if state else "")
    status_evt = {
        "status": "ended",
        "route_id": target_route,
        "bus_id": bus_id,
        "saved_log_file": saved_file,
    }
    if target_route:
        await sio.emit("bus:trip_status", status_evt, room=f"route:{target_route}")
    return {"ok": True, **status_evt}


# Expose Socket.IO + FastAPI together for `uvicorn ml_eta.api:app` and `TestClient(app)`
app = socketio.ASGIApp(sio, other_asgi_app=fastapi_app)
