"""Runtime ETA, delay, and usual-arrival predictor for the Smart Bus Tracking app."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import joblib
import numpy as np
import pandas as pd

from .config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    FEATURE_COLUMNS,
    IST_OFFSET_MINUTES,
    MAX_OFF_ROUTE_DISTANCE_KM,
    MAX_VALID_ACCURACY_M,
    MAX_VALID_SPEED_KMH,
    ROLLING_SPEED_WINDOW,
    STATIONARY_SPEED_KMH,
    STOP_PASSED_RADIUS_KM,
)
from .geo_utils import (
    compute_cumulative_distances_km,
    haversine_km,
    is_valid_gps_point,
    snap_to_polyline,
)
from .punctuality import BAND_LABELS, PUNCTUALITY_FILE, band_for_time
from .train_eval import lookup_historical_pace_min_per_km

IST_TZ = timezone(timedelta(minutes=IST_OFFSET_MINUTES))


def parse_timestamp_ist(timestamp_str: Optional[str]) -> datetime:
    """Parse an ISO timestamp string into IST (naive strings assumed IST)."""
    if not timestamp_str:
        return datetime.now(IST_TZ)

    cleaned = timestamp_str.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"

    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                dt = datetime.strptime(cleaned, fmt)
                break
            except ValueError:
                dt = None
        if dt is None:
            raise ValueError(f"Unsupported timestamp format: {timestamp_str}")

    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST_TZ)
    return dt.astimezone(IST_TZ)


def _anchor_hhmm_to_date(reference_dt: datetime, hhmm: str) -> datetime:
    """Attach an HH:MM clock time onto reference_dt's calendar date (handling midnight rollover)."""
    parts = hhmm.strip().split(":")
    hour = int(parts[0])
    minute = int(parts[1]) if len(parts) > 1 else 0
    candidate = reference_dt.replace(hour=hour, minute=minute, second=0, microsecond=0)
    # If scheduled time appears >12h behind current time, assume next day; >12h ahead, previous day.
    diff_hours = (candidate - reference_dt).total_seconds() / 3600.0
    if diff_hours < -12.0:
        candidate += timedelta(days=1)
    elif diff_hours > 12.0:
        candidate -= timedelta(days=1)
    return candidate


def _format_delay_status(delay_min: float) -> str:
    """Format railway-style delay badge text."""
    rounded = int(round(delay_min))
    if -1 <= rounded <= 2:
        return "On Time"
    if rounded < -1:
        return f"Early by {abs(rounded)} min"
    return f"Delayed by {rounded} min"


def _format_eta_text(eta_min: float, margin_min: Optional[float]) -> str:
    """Passenger text such as 'about 12 min (±3 min)'. Always an estimate (SRS 3.3)."""
    if eta_min < 0.5:
        return "arriving now"
    n = max(1, int(round(eta_min)))
    if margin_min is None:
        return f"about {n} min (estimate)"
    m = max(1, int(round(margin_min)))  # shown in whole minutes, never less than 1
    return f"about {n} min (±{m} min)"


class ETAPredictor:
    """Serves live ML + fallback ETA predictions, delays, and typical arrival schedules."""

    def __init__(
        self,
        data_dir: Path = DATA_DIR,
        artifacts_dir: Path = ARTIFACTS_DIR,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.artifacts_dir = Path(artifacts_dir)
        self.routes: Dict[str, Dict[str, Any]] = {}
        self.bundle: Optional[Dict[str, Any]] = None
        self.reload()

    def reload(self) -> None:
        """Load or reload route metadata and trained ML bundle from disk."""
        meta_path = self.data_dir / "routes_metadata.json"
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as fh:
                routes_list = json.load(fh)
            self.routes = {item["route_id"]: item for item in routes_list}
        else:
            self.routes = {}

        punct_path = self.data_dir / PUNCTUALITY_FILE
        self.punctuality: Dict[str, Any] = {}
        if punct_path.exists():
            with punct_path.open("r", encoding="utf-8") as fh:
                self.punctuality = json.load(fh)

        bundle_path = self.artifacts_dir / "eta_model_bundle.joblib"
        if bundle_path.exists():
            self.bundle = joblib.load(bundle_path)
        else:
            self.bundle = None

    def _error_margin_min(self, method: str, remaining_km: float) -> Optional[float]:
        """MAE (minutes) of `method` for the remaining-distance band; None if unknown."""
        bands = ((self.bundle or {}).get("error_bands") or {}).get(method) or []
        for band in bands:
            hi = band.get("max_km")
            if remaining_km >= float(band["min_km"]) and (hi is None or remaining_km < float(hi)):
                margin = band.get("margin_min")
                return float(margin) if margin is not None else None
        return None

    def list_routes(self) -> List[Dict[str, Any]]:
        """Return summary metadata for all known routes."""
        summaries: List[Dict[str, Any]] = []
        for route_id, meta in self.routes.items():
            summaries.append(
                {
                    "route_id": route_id,
                    "route_name": meta["route_name"],
                    "total_distance_km": meta["total_distance_km"],
                    "observed_avg_speed_kmh": meta["observed_avg_speed_kmh"],
                    "scheduled_departure_ist": meta["scheduled_departure_ist"],
                    "real_trip_duration_min": meta["real_trip_duration_min"],
                    "stop_count": len(meta["stops"]),
                }
            )
        return summaries

    def _punctuality_message(self, route_id: str, stop_id: str, time_of_day_min: float) -> Optional[str]:
        stops = ((self.punctuality.get("routes") or {}).get(route_id) or {}).get("stops") or {}
        entry = (stops.get(str(stop_id)) or {}).get("bands", {}).get(band_for_time(time_of_day_min))
        return entry["message"] if entry else None

    def get_punctuality(
        self,
        route_id: str,
        time_of_day_min: float,
    ) -> Optional[Dict[str, Any]]:
        """Punctuality history of every stop for the time band containing time_of_day_min."""
        route = (self.punctuality.get("routes") or {}).get(route_id)
        meta = self.routes.get(route_id)
        if route is None or meta is None:
            return None
        band = band_for_time(time_of_day_min)
        stops_out: List[Dict[str, Any]] = []
        for stop in meta["stops"]:
            entry = (route["stops"].get(str(stop["stop_id"])) or {}).get("bands", {}).get(band)
            stops_out.append(
                {
                    "stop_id": stop["stop_id"],
                    "stop_name": stop["stop_name"],
                    "band": band,
                    "enough_data": bool(entry and entry["enough_data"]),
                    "message": entry["message"] if entry else None,
                    "data_source": entry["data_source"] if entry else None,
                    "median_delay_min": entry["median_delay_min"] if entry else None,
                    "trips": entry["trips"] if entry else 0,
                }
            )
        return {
            "route_id": route_id,
            "route_name": meta["route_name"],
            "band": band,
            "band_label": BAND_LABELS[band],
            "min_trips": self.punctuality.get("min_trips"),
            "stops": stops_out,
        }

    def get_route_schedule(
        self,
        route_id: str,
        scheduled_departure_ist: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return timetable and typical ('usually comes at') stop timings for a route."""
        meta = self.routes.get(route_id)
        if meta is None:
            return None

        dep_hhmm = scheduled_departure_ist or meta["scheduled_departure_ist"]
        today_ist = datetime.now(IST_TZ)
        dep_dt = _anchor_hhmm_to_date(today_ist, dep_hhmm)

        stops_out: List[Dict[str, Any]] = []
        for stop in meta["stops"]:
            sched_offset = float(stop["scheduled_offset_min"])
            usual_offset = float(stop["usual_offset_min"])
            sched_dt = dep_dt + timedelta(minutes=sched_offset)
            usual_dt = dep_dt + timedelta(minutes=usual_offset)
            win_start = usual_dt - timedelta(minutes=2)
            win_end = usual_dt + timedelta(minutes=2)
            stops_out.append(
                {
                    "stop_id": stop["stop_id"],
                    "stop_index": stop["stop_index"],
                    "stop_name": stop["stop_name"],
                    "lat": stop["lat"],
                    "lon": stop["lon"],
                    "distance_from_start_km": stop["distance_from_start_km"],
                    "inferred_terminal": stop.get("inferred_terminal", False),
                    "scheduled_time_ist": sched_dt.strftime("%H:%M"),
                    "usual_arrival_time_ist": usual_dt.strftime("%H:%M"),
                    "usual_window_ist": f"{win_start.strftime('%H:%M')} - {win_end.strftime('%H:%M')}",
                    "punctuality_message": self._punctuality_message(
                        route_id, stop["stop_id"], sched_dt.hour * 60 + sched_dt.minute
                    ),
                }
            )

        return {
            "route_id": route_id,
            "route_name": meta["route_name"],
            "total_distance_km": meta["total_distance_km"],
            "observed_avg_speed_kmh": meta["observed_avg_speed_kmh"],
            "scheduled_departure_ist": dep_hhmm,
            "stops": stops_out,
        }

    def _effective_route_speed(self, route_id: str, route_meta: Optional[Dict[str, Any]]) -> float:
        """Get positive historical average speed for fallback calculations."""
        if self.bundle and route_id in self.bundle.get("route_avg_speeds", {}):
            spd = float(self.bundle["route_avg_speeds"][route_id])
            if spd > STATIONARY_SPEED_KMH:
                return spd
        if route_meta and float(route_meta.get("observed_avg_speed_kmh", 0.0)) > STATIONARY_SPEED_KMH:
            return float(route_meta["observed_avg_speed_kmh"])
        return 30.0

    def _smooth_speed(
        self,
        speed_kmh: float,
        recent_speeds_kmh: Optional[Sequence[float]],
    ) -> float:
        """Clamp and optionally smooth live speed over recent pings."""
        clamped = max(0.0, min(MAX_VALID_SPEED_KMH, float(speed_kmh)))
        if recent_speeds_kmh:
            window = [
                max(0.0, min(MAX_VALID_SPEED_KMH, float(s)))
                for s in recent_speeds_kmh[-ROLLING_SPEED_WINDOW:]
            ]
            if window:
                window.append(clamped)
                return float(sum(window) / len(window))
        return clamped

    def predict_route_eta(
        self,
        route_id: str,
        lat: float,
        lon: float,
        speed_kmh: float,
        timestamp: Optional[str] = None,
        accuracy_m: Optional[float] = None,
        min_route_km: Optional[float] = None,
        recent_speeds_kmh: Optional[Sequence[float]] = None,
        skipped_stop_ids: Optional[Sequence[str]] = None,
        detour_extra_distance_km: float = 0.0,
        detour_polyline: Optional[Sequence[Sequence[float]]] = None,
        scheduled_departure_ist: Optional[str] = None,
        fallback_remaining_distance_km: Optional[float] = None,
        detour_start_km: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute railway-style ETA, expected arrival, delay, and usual times for all stops."""
        dt_ist = parse_timestamp_ist(timestamp)
        smoothed_speed = self._smooth_speed(speed_kmh, recent_speeds_kmh)
        skipped_set: Set[str] = set(skipped_stop_ids or [])
        detour_extra = max(0.0, float(detour_extra_distance_km or 0.0))
        diversion_active = bool(skipped_set or detour_extra > 0.0 or detour_polyline)

        meta = self.routes.get(route_id)
        if meta is None:
            # Unseen route fallback (SRS §3.3 & §6)
            fallback_speed = (
                smoothed_speed if smoothed_speed >= STATIONARY_SPEED_KMH else 30.0
            )
            fallback_eta: Optional[float] = None
            expected_arrival: Optional[str] = None
            if fallback_remaining_distance_km is not None:
                rem = max(0.0, float(fallback_remaining_distance_km) + detour_extra)
                fallback_eta = round((rem / fallback_speed) * 60.0, 2)
                expected_arrival = (dt_ist + timedelta(minutes=fallback_eta)).strftime("%H:%M")

            return {
                "route_id": route_id,
                "route_found": False,
                "timestamp_ist": dt_ist.isoformat(timespec="seconds"),
                "current_speed_kmh": round(smoothed_speed, 2),
                "gps_valid": is_valid_gps_point(lat, lon, accuracy_m, MAX_VALID_ACCURACY_M),
                "method_used": "conventional",
                "fallback_reason": "unseen_route",
                "diversion_active": diversion_active,
                "fallback_remaining_distance_km": fallback_remaining_distance_km,
                "fallback_eta_minutes": fallback_eta,
                "fallback_expected_arrival_time": expected_arrival,
                "stops": [],
            }

        # Select active polyline (normal or diverted)
        if detour_polyline and len(detour_polyline) >= 2:
            active_polyline: List[Tuple[float, float]] = [
                (float(p[0]), float(p[1])) for p in detour_polyline
            ]
            active_cum_dist = compute_cumulative_distances_km(active_polyline)
        else:
            active_polyline = [(float(p[0]), float(p[1])) for p in meta["polyline"]]
            active_cum_dist = [float(d) for d in meta["cum_distances_km"]]

        snapped_km, off_route_km, _ = snap_to_polyline(
            lat,
            lon,
            active_polyline,
            active_cum_dist,
            min_route_km=min_route_km,
        )

        gps_coords_ok = is_valid_gps_point(lat, lon, accuracy_m, MAX_VALID_ACCURACY_M)
        on_route_ok = off_route_km <= MAX_OFF_ROUTE_DISTANCE_KM or (
            diversion_active and detour_extra > 0.0
        )
        gps_valid = gps_coords_ok and on_route_ok

        # FIX 1: poor accuracy alone must not reset the bus to the route start.
        # The position is still usable if the coordinates are valid and on-route;
        # otherwise fall back to the last known good position (min_route_km).
        coords_ok = is_valid_gps_point(lat, lon)
        position_ok = coords_ok and on_route_ok
        if position_ok:
            position_km: Optional[float] = snapped_km
        elif min_route_km is not None:
            position_km = float(min_route_km)
        else:
            position_km = None
        position_known = position_km is not None

        route_avg_speed = self._effective_route_speed(route_id, meta)
        model_available = (
            self.bundle is not None
            and self.bundle.get("model") is not None
            and self.bundle.get("selected_method", "random_forest") == "random_forest"
        )

        fallback_reason: Optional[str] = None
        if not gps_valid:
            fallback_reason = "unreliable_gps"
            method_used = "conventional"
        elif smoothed_speed < STATIONARY_SPEED_KMH:
            fallback_reason = "stationary_bus"
            method_used = "conventional"
        elif not model_available:
            fallback_reason = "model_unavailable"
            method_used = "conventional"
        else:
            method_used = "random_forest"

        # Conventional speed carefully avoids division by zero
        if fallback_reason in ("unreliable_gps", "stationary_bus"):
            conv_speed = route_avg_speed
        else:
            conv_speed = (
                smoothed_speed if smoothed_speed >= STATIONARY_SPEED_KMH else route_avg_speed
            )
        conv_speed = max(1.0, conv_speed)

        # Departure anchor for railway-style timetable & usual-arrival comparison
        dep_hhmm = scheduled_departure_ist or meta["scheduled_departure_ist"]
        dep_dt = _anchor_hhmm_to_date(dt_ist, dep_hhmm)

        time_of_day_min = dt_ist.hour * 60.0 + dt_ist.minute + dt_ist.second / 60.0
        day_of_week = dt_ist.weekday()

        stops_meta = meta["stops"]
        upcoming_indices: List[int] = []
        upcoming_feature_rows: List[Dict[str, float]] = []
        stop_calc: List[Dict[str, Any]] = []

        pace_lookup = self.bundle.get("pace_lookup", {}) if self.bundle else {}

        # FIX 3: detour distance applies only to stops at/after the detour start.
        # If not given, start at the first skipped stop; if still unknown, apply to all.
        detour_from_km: Optional[float] = detour_start_km
        if detour_from_km is None and skipped_set:
            skipped_dists = [
                float(s["distance_from_start_km"])
                for s in stops_meta
                if str(s["stop_id"]) in skipped_set
            ]
            if skipped_dists:
                detour_from_km = min(skipped_dists)

        for idx, stop in enumerate(stops_meta):
            stop_id = str(stop["stop_id"])
            stop_lat = float(stop["lat"])
            stop_lon = float(stop["lon"])
            if detour_polyline and len(detour_polyline) >= 2:
                stop_dist_km, _, _ = snap_to_polyline(
                    stop_lat, stop_lon, active_polyline, active_cum_dist
                )
            else:
                stop_dist_km = float(stop["distance_from_start_km"])

            sched_dt = dep_dt + timedelta(minutes=float(stop["scheduled_offset_min"]))
            usual_dt = dep_dt + timedelta(minutes=float(stop["usual_offset_min"]))
            usual_win = (
                f"{(usual_dt - timedelta(minutes=2)).strftime('%H:%M')}"
                f" - {(usual_dt + timedelta(minutes=2)).strftime('%H:%M')}"
            )

            direct_dist_km = haversine_km(lat, lon, stop_lat, stop_lon) if gps_coords_ok else 999.0

            if stop_id in skipped_set:
                stop_calc.append(
                    {
                        "stop_id": stop_id,
                        "stop_index": int(stop["stop_index"]),
                        "stop_name": stop["stop_name"],
                        "lat": stop_lat,
                        "lon": stop_lon,
                        "distance_from_start_km": round(stop_dist_km, 3),
                        "status": "not_served",
                        "remaining_distance_km": None,
                        "eta_minutes": None,
                        "expected_arrival_time": None,
                        "scheduled_time": sched_dt.strftime("%H:%M"),
                        "usual_arrival_time": usual_dt.strftime("%H:%M"),
                        "usual_window": usual_win,
                        "delay_minutes": None,
                        "delay_status": "Skipped (Diversion)",
                        "_sched_dt": sched_dt,
                    }
                )
                continue

            # Determine departed vs approaching vs upcoming
            if position_known and (position_km - stop_dist_km) > STOP_PASSED_RADIUS_KM:
                stop_calc.append(
                    {
                        "stop_id": stop_id,
                        "stop_index": int(stop["stop_index"]),
                        "stop_name": stop["stop_name"],
                        "lat": stop_lat,
                        "lon": stop_lon,
                        "distance_from_start_km": round(stop_dist_km, 3),
                        "status": "departed",
                        "remaining_distance_km": None,
                        "eta_minutes": None,
                        "expected_arrival_time": None,
                        "scheduled_time": sched_dt.strftime("%H:%M"),
                        "usual_arrival_time": usual_dt.strftime("%H:%M"),
                        "usual_window": usual_win,
                        "delay_minutes": None,
                        "delay_status": "Departed",
                        "_sched_dt": sched_dt,
                    }
                )
                continue

            base_rem_km = (
                max(0.0, stop_dist_km - position_km) if position_known else stop_dist_km
            )
            apply_detour = detour_from_km is None or stop_dist_km >= detour_from_km
            rem_km = base_rem_km + (detour_extra if apply_detour else 0.0)

            if position_ok and (direct_dist_km <= STOP_PASSED_RADIUS_KM or base_rem_km <= 0.15):
                status = "approaching"
            else:
                status = "upcoming"

            hist_pace = lookup_historical_pace_min_per_km(
                pace_lookup=pace_lookup,
                route_id=route_id,
                stop_id=stop_id,
                time_of_day_min=time_of_day_min,
                route_avg_speed_kmh=route_avg_speed,
            )
            hist_duration_min = rem_km * hist_pace

            entry = {
                "stop_id": stop_id,
                "stop_index": int(stop["stop_index"]),
                "stop_name": stop["stop_name"],
                "lat": stop_lat,
                "lon": stop_lon,
                "distance_from_start_km": round(stop_dist_km, 3),
                "status": status,
                "remaining_distance_km": round(rem_km, 3),
                "scheduled_time": sched_dt.strftime("%H:%M"),
                "usual_arrival_time": usual_dt.strftime("%H:%M"),
                "usual_window": usual_win,
                "_sched_dt": sched_dt,
            }
            stop_calc.append(entry)
            upcoming_indices.append(len(stop_calc) - 1)
            upcoming_feature_rows.append(
                {
                    "remaining_distance_km": rem_km,
                    "current_speed_kmh": smoothed_speed,
                    "time_of_day_min": time_of_day_min,
                    "day_of_week": float(day_of_week),
                    "historical_travel_duration_min": hist_duration_min,
                }
            )

        # Compute ETAs for all upcoming/approaching stops
        if upcoming_indices:
            if method_used == "random_forest" and self.bundle is not None:
                X_pred = pd.DataFrame(upcoming_feature_rows)[FEATURE_COLUMNS]
                raw_etas = np.maximum(0.0, self.bundle["model"].predict(X_pred))
            else:
                raw_etas = np.array(
                    [
                        (row["remaining_distance_km"] / conv_speed) * 60.0
                        for row in upcoming_feature_rows
                    ],
                    dtype=float,
                )

            # Enforce non-decreasing ETA along stop order
            running_max = 0.0
            for pos_in_batch, stop_pos in enumerate(upcoming_indices):
                eta_min = max(running_max, float(raw_etas[pos_in_batch]))
                if stop_calc[stop_pos]["remaining_distance_km"] <= 0.02:
                    eta_min = 0.0
                running_max = eta_min

                eta_rounded = round(eta_min, 2)
                exp_dt = dt_ist + timedelta(minutes=eta_min)
                sched_dt = stop_calc[stop_pos]["_sched_dt"]
                delay_min = round((exp_dt - sched_dt).total_seconds() / 60.0, 1)

                stop_calc[stop_pos]["eta_minutes"] = eta_rounded
                stop_calc[stop_pos]["expected_arrival_time"] = exp_dt.strftime("%H:%M")
                stop_calc[stop_pos]["delay_minutes"] = delay_min
                stop_calc[stop_pos]["delay_status"] = _format_delay_status(delay_min)

                margin = self._error_margin_min(
                    method_used, float(stop_calc[stop_pos]["remaining_distance_km"])
                )
                stop_calc[stop_pos]["method_used"] = method_used
                stop_calc[stop_pos]["error_margin_min"] = (
                    round(margin, 2) if margin is not None else None
                )
                stop_calc[stop_pos]["eta_range_min"] = (
                    [round(max(0.0, eta_min - margin), 1), round(eta_min + margin, 1)]
                    if margin is not None
                    else None
                )
                stop_calc[stop_pos]["eta_text"] = _format_eta_text(eta_min, margin)

        # Clean internal helper key
        next_stop: Optional[Dict[str, Any]] = None
        for entry in stop_calc:
            entry.pop("_sched_dt", None)
            for key in ("method_used", "error_margin_min", "eta_range_min", "eta_text"):
                entry.setdefault(key, None)
            if next_stop is None and entry["status"] in ("approaching", "upcoming"):
                next_stop = entry

        return {
            "route_id": route_id,
            "route_name": meta["route_name"],
            "route_found": True,
            "timestamp_ist": dt_ist.isoformat(timespec="seconds"),
            "scheduled_departure_ist": dep_hhmm,
            "current_route_km": round(position_km if position_known else snapped_km, 3),
            "total_route_km": round(float(meta["total_distance_km"]), 3),
            "current_speed_kmh": round(smoothed_speed, 2),
            "route_avg_speed_kmh": round(route_avg_speed, 2),
            "gps_valid": gps_valid,
            "off_route_km": round(off_route_km, 3),
            "method_used": method_used,
            "fallback_reason": fallback_reason,
            "diversion_active": diversion_active,
            "next_stop_name": next_stop["stop_name"] if next_stop else None,
            "next_stop_eta_min": next_stop["eta_minutes"] if next_stop else None,
            "next_stop_eta_text": next_stop["eta_text"] if next_stop else None,
            "next_stop_error_margin_min": next_stop["error_margin_min"] if next_stop else None,
            "error_margin_basis": (self.bundle or {}).get("error_bands_note"),
            "next_stop_expected_arrival": (
                next_stop["expected_arrival_time"] if next_stop else None
            ),
            "overall_delay_minutes": next_stop["delay_minutes"] if next_stop else 0.0,
            "overall_delay_status": (
                next_stop["delay_status"] if next_stop else "Trip Completed"
            ),
            "stops": stop_calc,
        }
