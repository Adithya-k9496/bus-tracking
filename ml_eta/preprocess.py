"""
Preprocess BasicAirData GPS Logger CSV exports for Member 4 (ML & ETA).

Reads the 3 real route CSV logs, converts UTC -> IST (+05:30), filters invalid
GPS readings, snaps points onto route polylines, labels real stop arrival times,
and generates clearly-labelled simulated multi-trip augmentation grounded in
the real route geometry and speed profiles (per SRS §7).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import (
    DAILY_LOGS_DIR,
    DATA_DIR,
    IST_OFFSET_MINUTES,
    MAX_OFF_ROUTE_DISTANCE_KM,
    MAX_VALID_ACCURACY_M,
    MAX_VALID_SPEED_KMH,
    REAL_ROUTE_LOGS,
    ROLLING_SPEED_WINDOW,
    WORKSPACE_DIR,
)
from .punctuality import PUNCTUALITY_FILE, build_punctuality_table
from .geo_utils import (
    compute_cumulative_distances_km,
    downsample_polyline,
    haversine_km,
    is_valid_gps_point,
    snap_to_polyline,
)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "stop"


def parse_gps_logger_csv(filepath: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Parse a BasicAirData GPS Logger CSV file into (waypoints_df, trackpoints_df)
    with timestamps converted from UTC to IST (+05:30).
    """
    df = pd.read_csv(filepath)
    df.columns = [c.strip() for c in df.columns]

    # Parse UTC timestamps and convert to naive IST timestamps
    dt_utc = pd.to_datetime(df["date time"], errors="coerce")
    df["timestamp_ist"] = dt_utc + pd.Timedelta(minutes=IST_OFFSET_MINUTES)
    df["lat"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["lon"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["accuracy_m"] = pd.to_numeric(df["accuracy(m)"], errors="coerce")
    df["speed_kmh"] = pd.to_numeric(df["speed(m/s)"], errors="coerce").fillna(0.0) * 3.6
    df["bearing_deg"] = pd.to_numeric(df["bearing(deg)"], errors="coerce")

    waypoints = df[df["type"] == "W"].copy().reset_index(drop=True)
    trackpoints = df[df["type"] == "T"].copy().reset_index(drop=True)

    # Filter invalid GPS pings on trackpoints
    valid_mask = trackpoints.apply(
        lambda r: is_valid_gps_point(
            r["lat"], r["lon"], r["accuracy_m"], MAX_VALID_ACCURACY_M
        )
        and 0.0 <= r["speed_kmh"] <= MAX_VALID_SPEED_KMH,
        axis=1,
    )
    trackpoints = trackpoints[valid_mask].sort_values("timestamp_ist").reset_index(drop=True)
    trackpoints = trackpoints.drop_duplicates(subset=["timestamp_ist"]).reset_index(drop=True)

    # Smooth instantaneous speed to suppress 1-second GPS jitter
    trackpoints["smoothed_speed_kmh"] = (
        trackpoints["speed_kmh"]
        .rolling(window=ROLLING_SPEED_WINDOW, min_periods=1)
        .mean()
    )

    waypoints = waypoints.sort_values("timestamp_ist").reset_index(drop=True)
    return waypoints, trackpoints


def build_route_and_real_trip(route_cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Build structured route metadata (polyline + ordered stops) and labeled
    (ping, upcoming_stop) samples from a real GPS Logger trip.
    """
    filepath = WORKSPACE_DIR / route_cfg["filename"]
    waypoints, trackpoints = parse_gps_logger_csv(filepath)

    raw_coords = list(zip(trackpoints["lat"].tolist(), trackpoints["lon"].tolist()))
    polyline = downsample_polyline(raw_coords, min_spacing_km=0.03)
    cum_distances = compute_cumulative_distances_km(polyline)
    total_distance_km = cum_distances[-1] if cum_distances else 0.0

    # Snap trackpoints monotonically onto the route polyline
    snapped_km: List[float] = []
    last_km = 0.0
    for lat, lon in raw_coords:
        along_km, off_km, _ = snap_to_polyline(
            lat, lon, polyline, cum_distances, min_route_km=last_km
        )
        # Guard against small GPS jitter jumping backward
        along_km = max(last_km, along_km)
        snapped_km.append(along_km)
        last_km = along_km

    trackpoints["route_km"] = snapped_km

    trip_start: datetime = trackpoints["timestamp_ist"].iloc[0].to_pydatetime()
    trip_end: datetime = trackpoints["timestamp_ist"].iloc[-1].to_pydatetime()

    # Build ordered stops list from W waypoints
    stops: List[Dict[str, Any]] = []
    last_stop_km = 0.0
    for idx, row in waypoints.iterrows():
        stop_name = str(row["desc"]).strip() or f"Stop {idx + 1}"
        stop_lat = float(row["lat"])
        stop_lon = float(row["lon"])
        arr_time: datetime = row["timestamp_ist"].to_pydatetime()

        along_km, _, _ = snap_to_polyline(
            stop_lat, stop_lon, polyline, cum_distances, min_route_km=last_stop_km
        )
        along_km = max(last_stop_km, along_km)
        last_stop_km = along_km

        offset_min = max(0.0, (arr_time - trip_start).total_seconds() / 60.0)
        stops.append(
            {
                "stop_id": f"{route_cfg['route_id']}_{idx + 1:02d}_{_slugify(stop_name)}",
                "stop_index": idx,
                "stop_name": stop_name,
                "lat": round(stop_lat, 7),
                "lon": round(stop_lon, 7),
                "distance_from_start_km": round(along_km, 4),
                "real_arrival_time_ist": arr_time.strftime("%Y-%m-%d %H:%M:%S"),
                "scheduled_offset_min": round(offset_min, 2),
                "inferred_terminal": False,
            }
        )

    # If the GPS logger continued past the last marked W stop to a destination,
    # record the final stationary trackpoint as the inferred terminal stop.
    if route_cfg.get("inferred_terminal_name") and total_distance_km - last_stop_km > 0.3:
        end_row = trackpoints.iloc[-1]
        end_time = end_row["timestamp_ist"].to_pydatetime()
        offset_min = max(0.0, (end_time - trip_start).total_seconds() / 60.0)
        idx = len(stops)
        term_name = str(route_cfg["inferred_terminal_name"])
        stops.append(
            {
                "stop_id": f"{route_cfg['route_id']}_{idx + 1:02d}_{_slugify(term_name)}",
                "stop_index": idx,
                "stop_name": term_name,
                "lat": round(float(end_row["lat"]), 7),
                "lon": round(float(end_row["lon"]), 7),
                "distance_from_start_km": round(total_distance_km, 4),
                "real_arrival_time_ist": end_time.strftime("%Y-%m-%d %H:%M:%S"),
                "scheduled_offset_min": round(offset_min, 2),
                "inferred_terminal": True,
            }
        )

    # Compute real average moving/overall speed for conventional fallback
    total_duration_hr = max((trip_end - trip_start).total_seconds() / 3600.0, 1e-4)
    observed_avg_speed_kmh = round(total_distance_km / total_duration_hr, 2)

    # Sample trackpoints every 5 seconds to create (ping, upcoming_stop) rows
    sampled_tp = trackpoints.iloc[::5].copy().reset_index(drop=True)
    trip_id = f"{route_cfg['route_id']}_real_01"

    rows: List[Dict[str, Any]] = []
    for _, tp in sampled_tp.iterrows():
        ping_time: datetime = tp["timestamp_ist"].to_pydatetime()
        ping_km = float(tp["route_km"])
        speed_kmh = float(tp["smoothed_speed_kmh"])
        tod_min = ping_time.hour * 60.0 + ping_time.minute + ping_time.second / 60.0
        dow = ping_time.weekday()

        for stop in stops:
            stop_arr = datetime.strptime(stop["real_arrival_time_ist"], "%Y-%m-%d %H:%M:%S")
            rem_dist = stop["distance_from_start_km"] - ping_km
            actual_eta_min = (stop_arr - ping_time).total_seconds() / 60.0
            if rem_dist <= 0.02 or actual_eta_min <= 0.05:
                continue

            rows.append(
                {
                    "trip_id": trip_id,
                    "route_id": route_cfg["route_id"],
                    "route_name": route_cfg["route_name"],
                    "data_source": "real",
                    "timestamp_ist": ping_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "lat": float(tp["lat"]),
                    "lon": float(tp["lon"]),
                    "ping_route_km": round(ping_km, 4),
                    "stop_id": stop["stop_id"],
                    "stop_index": stop["stop_index"],
                    "stop_name": stop["stop_name"],
                    "stop_distance_km": stop["distance_from_start_km"],
                    "remaining_distance_km": round(rem_dist, 4),
                    "current_speed_kmh": round(speed_kmh, 3),
                    "time_of_day_min": round(tod_min, 2),
                    "day_of_week": dow,
                    "route_avg_speed_kmh": observed_avg_speed_kmh,
                    "actual_eta_min": round(actual_eta_min, 3),
                }
            )

    route_meta = {
        "route_id": route_cfg["route_id"],
        "route_name": route_cfg["route_name"],
        "source_log": route_cfg["filename"],
        "real_trip_count": 1,
        "total_distance_km": round(total_distance_km, 4),
        "observed_avg_speed_kmh": observed_avg_speed_kmh,
        "scheduled_departure_ist": route_cfg["scheduled_departure_ist"],
        "real_trip_duration_min": round((trip_end - trip_start).total_seconds() / 60.0, 2),
        "polyline": [[round(p[0], 6), round(p[1], 6)] for p in polyline],
        "cum_distances_km": [round(d, 4) for d in cum_distances],
        "stops": stops,
    }
    return route_meta, pd.DataFrame(rows)


def extract_real_trip_samples_for_log(
    filepath: Path,
    route_meta: Dict[str, Any],
    trip_id: str,
) -> pd.DataFrame:
    """
    Parse an additional daily BasicAirData GPS Logger CSV for an existing route,
    matching stops via waypoints (W) if present or automatically via GPS track (T).
    """
    waypoints, trackpoints = parse_gps_logger_csv(filepath)
    if trackpoints.empty:
        return pd.DataFrame()

    polyline = [(float(p[0]), float(p[1])) for p in route_meta["polyline"]]
    cum_distances = [float(d) for d in route_meta["cum_distances_km"]]

    snapped_km: List[float] = []
    off_route_kms: List[float] = []
    last_km = 0.0
    for lat, lon in zip(trackpoints["lat"].tolist(), trackpoints["lon"].tolist()):
        along_km, off_km, _ = snap_to_polyline(
            float(lat), float(lon), polyline, cum_distances, min_route_km=last_km
        )
        along_km = max(last_km, along_km)
        snapped_km.append(along_km)
        off_route_kms.append(off_km)
        if off_km <= MAX_OFF_ROUTE_DISTANCE_KM:
            last_km = along_km

    trackpoints["route_km"] = snapped_km
    trackpoints["off_route_km"] = off_route_kms
    on_route_tp = trackpoints[trackpoints["off_route_km"] <= MAX_OFF_ROUTE_DISTANCE_KM].copy()
    if len(on_route_tp) < 2:
        return pd.DataFrame()

    trip_start: datetime = on_route_tp["timestamp_ist"].iloc[0].to_pydatetime()
    trip_end: datetime = on_route_tp["timestamp_ist"].iloc[-1].to_pydatetime()
    trip_dur_hr = max((trip_end - trip_start).total_seconds() / 3600.0, 1e-4)
    span_km = max(0.0, float(on_route_tp["route_km"].iloc[-1]) - float(on_route_tp["route_km"].iloc[0]))
    trip_avg_speed = round(span_km / trip_dur_hr, 2) if span_km > 0.2 else route_meta["observed_avg_speed_kmh"]

    # Map each canonical stop to its observed arrival time on this daily log
    stop_arrival_map: Dict[str, datetime] = {}
    for stop in route_meta["stops"]:
        s_id = str(stop["stop_id"])
        s_lat = float(stop["lat"])
        s_lon = float(stop["lon"])
        s_km = float(stop["distance_from_start_km"])

        matched_time: Optional[datetime] = None
        if not waypoints.empty:
            best_dist = 0.15
            for _, w in waypoints.iterrows():
                d = haversine_km(s_lat, s_lon, float(w["lat"]), float(w["lon"]))
                if d <= best_dist:
                    best_dist = d
                    matched_time = w["timestamp_ist"].to_pydatetime()

        if matched_time is None:
            passed = on_route_tp[on_route_tp["route_km"] >= max(0.0, s_km - 0.03)]
            if not passed.empty:
                matched_time = passed["timestamp_ist"].iloc[0].to_pydatetime()
            else:
                # Try closest spatial match within 0.25 km if trip started/ended near stop
                dists = on_route_tp.apply(
                    lambda r: haversine_km(s_lat, s_lon, float(r["lat"]), float(r["lon"])),
                    axis=1,
                )
                min_idx = dists.idxmin()
                if float(dists.loc[min_idx]) <= 0.25:
                    matched_time = on_route_tp.loc[min_idx, "timestamp_ist"].to_pydatetime()

        if matched_time is not None:
            stop_arrival_map[s_id] = matched_time

    if not stop_arrival_map:
        return pd.DataFrame()

    sampled_tp = on_route_tp.iloc[::5].copy().reset_index(drop=True)
    rows: List[Dict[str, Any]] = []
    for _, tp in sampled_tp.iterrows():
        ping_time: datetime = tp["timestamp_ist"].to_pydatetime()
        ping_km = float(tp["route_km"])
        speed_kmh = float(tp["smoothed_speed_kmh"])
        tod_min = ping_time.hour * 60.0 + ping_time.minute + ping_time.second / 60.0
        dow = ping_time.weekday()

        for stop in route_meta["stops"]:
            s_id = str(stop["stop_id"])
            stop_arr = stop_arrival_map.get(s_id)
            if stop_arr is None:
                continue
            rem_dist = float(stop["distance_from_start_km"]) - ping_km
            actual_eta_min = (stop_arr - ping_time).total_seconds() / 60.0
            if rem_dist <= 0.02 or actual_eta_min <= 0.05:
                continue

            rows.append(
                {
                    "trip_id": trip_id,
                    "route_id": route_meta["route_id"],
                    "route_name": route_meta["route_name"],
                    "data_source": "real",
                    "timestamp_ist": ping_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "lat": float(tp["lat"]),
                    "lon": float(tp["lon"]),
                    "ping_route_km": round(ping_km, 4),
                    "stop_id": s_id,
                    "stop_index": stop["stop_index"],
                    "stop_name": stop["stop_name"],
                    "stop_distance_km": stop["distance_from_start_km"],
                    "remaining_distance_km": round(rem_dist, 4),
                    "current_speed_kmh": round(speed_kmh, 3),
                    "time_of_day_min": round(tod_min, 2),
                    "day_of_week": dow,
                    "route_avg_speed_kmh": trip_avg_speed,
                    "actual_eta_min": round(actual_eta_min, 3),
                }
            )

    return pd.DataFrame(rows)


def merge_new_waypoints_into_route(
    route_meta: Dict[str, Any],
    extra_files: List[Path],
) -> int:
    """
    Inspect additional daily GPS logger files for new W waypoints (stops) not yet
    in route_meta['stops'], incorporate them in route distance order, and upgrade
    any inferred terminal stop when a real marked terminal waypoint is logged.
    Returns count of newly added stops.
    """
    if not extra_files:
        return 0

    polyline = [(float(p[0]), float(p[1])) for p in route_meta["polyline"]]
    cum_distances = [float(d) for d in route_meta["cum_distances_km"]]
    stops: List[Dict[str, Any]] = list(route_meta["stops"])
    added_count = 0

    for extra_path in extra_files:
        waypoints, trackpoints = parse_gps_logger_csv(extra_path)
        if waypoints.empty or trackpoints.empty:
            continue

        day_start: datetime = trackpoints["timestamp_ist"].iloc[0].to_pydatetime()
        for _, w in waypoints.iterrows():
            w_name = str(w["desc"]).strip() or "New Stop"
            w_lat = float(w["lat"])
            w_lon = float(w["lon"])
            w_time: datetime = w["timestamp_ist"].to_pydatetime()
            w_km, off_km, _ = snap_to_polyline(w_lat, w_lon, polyline, cum_distances)
            if off_km > MAX_OFF_ROUTE_DISTANCE_KM:
                continue

            w_offset_min = max(0.0, (w_time - day_start).total_seconds() / 60.0)

            # 1. Check if this matches an already-known non-terminal stop (within 150m)
            matched_existing = False
            terminal_match_idx: Optional[int] = None
            for idx, existing in enumerate(stops):
                direct_d = haversine_km(
                    float(existing["lat"]), float(existing["lon"]), w_lat, w_lon
                )
                along_d = abs(float(existing["distance_from_start_km"]) - w_km)
                if existing.get("inferred_terminal"):
                    if direct_d <= 0.35 or along_d <= 0.35:
                        terminal_match_idx = idx
                        break
                elif direct_d <= 0.15 or along_d <= 0.15:
                    matched_existing = True
                    break

            if matched_existing:
                continue

            if terminal_match_idx is not None:
                # Replace generic inferred terminal with real named waypoint from log
                term = stops[terminal_match_idx]
                term["stop_name"] = w_name
                term["lat"] = round(w_lat, 7)
                term["lon"] = round(w_lon, 7)
                term["distance_from_start_km"] = round(w_km, 4)
                term["inferred_terminal"] = False
                term["source_log"] = extra_path.name
                continue

            stops.append(
                {
                    "stop_id": "",
                    "stop_index": len(stops),
                    "stop_name": w_name,
                    "lat": round(w_lat, 7),
                    "lon": round(w_lon, 7),
                    "distance_from_start_km": round(w_km, 4),
                    "real_arrival_time_ist": w_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "scheduled_offset_min": round(w_offset_min, 2),
                    "inferred_terminal": False,
                    "newly_discovered": True,
                    "source_log": extra_path.name,
                }
            )
            added_count += 1

    # Re-sort stops in route travel order and rebuild stop_index / stop_id
    stops.sort(key=lambda s: float(s["distance_from_start_km"]))
    seen_ids: Dict[str, int] = {}
    for idx, stop in enumerate(stops):
        stop["stop_index"] = idx
        base_id = f"{route_meta['route_id']}_{idx + 1:02d}_{_slugify(stop['stop_name'])}"
        if base_id in seen_ids:
            seen_ids[base_id] += 1
            base_id = f"{base_id}_{seen_ids[base_id]}"
        else:
            seen_ids[base_id] = 1
        stop["stop_id"] = base_id

    route_meta["stops"] = stops
    return added_count


def generate_simulated_trips(
    route_meta: Dict[str, Any],
    real_df: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate clearly-labelled simulated trips derived from each real route's
    GPS trace and stop timings to model time-of-day and weekday/weekend traffic
    variations (per SRS §7).
    """
    rng = np.random.default_rng(seed)
    stops = route_meta["stops"]
    route_id = route_meta["route_id"]

    # Representative daily schedule templates (IST) with realistic traffic factors
    # speed_factor < 1.0 means slower/congested (higher travel time & delay)
    scenarios = [
        ("07:30", 0, 0.94, "early_morning_weekday"),
        ("08:07", 0, 0.80, "morning_rush_mon"),
        ("08:07", 1, 0.77, "morning_rush_tue"),
        ("08:07", 2, 0.82, "morning_rush_wed"),
        ("08:07", 3, 0.79, "morning_rush_thu"),
        ("08:07", 4, 0.75, "morning_rush_fri"),
        ("08:07", 5, 0.96, "morning_saturday"),
        ("09:52", 1, 0.88, "mid_morning_tue"),
        ("09:52", 3, 0.91, "mid_morning_thu"),
        ("09:52", 6, 1.08, "mid_morning_sunday"),
        ("12:30", 2, 1.03, "noon_offpeak_wed"),
        ("14:07", 0, 0.98, "afternoon_mon"),
        ("14:07", 2, 1.00, "afternoon_wed"),
        ("14:07", 4, 0.95, "afternoon_fri"),
        ("17:15", 0, 0.74, "evening_rush_mon"),
        ("17:15", 2, 0.72, "evening_rush_wed"),
        ("17:15", 4, 0.70, "evening_rush_fri"),
        ("19:30", 5, 1.06, "evening_offpeak_sat"),
    ]

    # Pre-extract real ping baseline (take 1 trip snapshot at ping_route_km)
    base_pings = (
        real_df[["ping_route_km", "current_speed_kmh", "lat", "lon"]]
        .drop_duplicates(subset=["ping_route_km"])
        .sort_values("ping_route_km")
        .reset_index(drop=True)
    )
    # Subsample slightly to keep simulated dataset fast & balanced (~10s intervals)
    base_pings = base_pings.iloc[::2].reset_index(drop=True)

    base_date = datetime(2026, 11, 23)  # Monday
    sim_rows: List[Dict[str, Any]] = []

    for trip_idx, (dep_hhmm, dow, base_factor, tag) in enumerate(scenarios, start=1):
        hh, mm = map(int, dep_hhmm.split(":"))
        dep_dt = base_date + timedelta(days=dow, hours=hh, minutes=mm)
        trip_id = f"{route_id}_sim_{trip_idx:02d}_{tag}"

        # Trip-level random traffic & dwell perturbations
        trip_noise = float(rng.normal(1.0, 0.04))
        effective_factor = max(0.58, min(1.20, base_factor * trip_noise))
        dwell_extra_per_stop = float(rng.uniform(0.05, 0.35)) if base_factor < 0.88 else 0.0

        # Compute simulated stop arrival offsets
        sim_stop_times: Dict[str, datetime] = {}
        for s_idx, stop in enumerate(stops):
            base_offset = float(stop["scheduled_offset_min"])
            sim_offset = (base_offset / effective_factor) + (s_idx * dwell_extra_per_stop)
            sim_stop_times[stop["stop_id"]] = dep_dt + timedelta(minutes=sim_offset)

        for _, tp in base_pings.iterrows():
            ping_km = float(tp["ping_route_km"])
            # Interpolate ping time from surrounding simulated stops
            # Find nearest prior/next stop offsets
            prev_km, prev_dt = 0.0, dep_dt
            next_km, next_dt = route_meta["total_distance_km"], dep_dt + timedelta(
                minutes=route_meta["real_trip_duration_min"] / effective_factor
            )
            for stop in stops:
                s_km = float(stop["distance_from_start_km"])
                s_dt = sim_stop_times[stop["stop_id"]]
                if s_km <= ping_km:
                    prev_km, prev_dt = s_km, s_dt
                elif s_km > ping_km:
                    next_km, next_dt = s_km, s_dt
                    break

            frac = 0.0 if next_km <= prev_km else (ping_km - prev_km) / (next_km - prev_km)
            ping_time = prev_dt + timedelta(
                seconds=frac * max(0.0, (next_dt - prev_dt).total_seconds())
            )

            raw_speed = float(tp["current_speed_kmh"])
            if raw_speed > 2.0:
                sim_speed = max(3.0, min(80.0, raw_speed * effective_factor * float(rng.normal(1.0, 0.08))))
            else:
                sim_speed = raw_speed

            tod_min = ping_time.hour * 60.0 + ping_time.minute + ping_time.second / 60.0

            for stop in stops:
                rem_dist = float(stop["distance_from_start_km"]) - ping_km
                stop_arr = sim_stop_times[stop["stop_id"]]
                actual_eta_min = (stop_arr - ping_time).total_seconds() / 60.0
                if rem_dist <= 0.02 or actual_eta_min <= 0.05:
                    continue

                sim_rows.append(
                    {
                        "trip_id": trip_id,
                        "route_id": route_id,
                        "route_name": route_meta["route_name"],
                        "data_source": "simulated",
                        "timestamp_ist": ping_time.strftime("%Y-%m-%d %H:%M:%S"),
                        "lat": float(tp["lat"]),
                        "lon": float(tp["lon"]),
                        "ping_route_km": round(ping_km, 4),
                        "stop_id": stop["stop_id"],
                        "stop_index": stop["stop_index"],
                        "stop_name": stop["stop_name"],
                        "stop_distance_km": stop["distance_from_start_km"],
                        "remaining_distance_km": round(rem_dist, 4),
                        "current_speed_kmh": round(sim_speed, 3),
                        "time_of_day_min": round(tod_min, 2),
                        "day_of_week": dow,
                        "route_avg_speed_kmh": route_meta["observed_avg_speed_kmh"],
                        "actual_eta_min": round(actual_eta_min, 3),
                    }
                )

    return pd.DataFrame(sim_rows)


def enrich_usual_arrival_stats(routes_meta: List[Dict[str, Any]], all_df: pd.DataFrame) -> None:
    """
    Compute typical/usual arrival offsets & IQR windows (like railway "Usually arrives at")
    for each stop across all historical trips (real + simulated).
    """
    # Compute trip start time = min timestamp per trip_id
    trip_starts = (
        all_df.groupby(["route_id", "trip_id"])["timestamp_ist"]
        .min()
        .reset_index()
        .rename(columns={"timestamp_ist": "trip_start"})
    )
    trip_starts["trip_start_dt"] = pd.to_datetime(trip_starts["trip_start"])

    # Estimate stop arrival per trip from the minimum remaining_distance sample
    idx_min = all_df.groupby(["route_id", "trip_id", "stop_id"])["remaining_distance_km"].idxmin()
    stop_samples = all_df.loc[idx_min].copy()
    stop_samples["ping_dt"] = pd.to_datetime(stop_samples["timestamp_ist"])
    stop_samples["est_arrival_dt"] = stop_samples["ping_dt"] + pd.to_timedelta(
        stop_samples["actual_eta_min"], unit="m"
    )
    stop_samples = stop_samples.merge(trip_starts, on=["route_id", "trip_id"], how="left")
    stop_samples["offset_min"] = (
        stop_samples["est_arrival_dt"] - stop_samples["trip_start_dt"]
    ).dt.total_seconds() / 60.0

    for route in routes_meta:
        r_id = route["route_id"]
        dep_hh, dep_mm = map(int, route["scheduled_departure_ist"].split(":"))
        dep_base = datetime(2026, 12, 3, dep_hh, dep_mm)
        prefer_real_only = int(route.get("real_trip_count", 1)) >= 3

        for stop in route["stops"]:
            s_id = stop["stop_id"]
            if prefer_real_only:
                sub = stop_samples[
                    (stop_samples["route_id"] == r_id)
                    & (stop_samples["stop_id"] == s_id)
                    & (stop_samples["data_source"] == "real")
                ]["offset_min"]
            else:
                sub = stop_samples[
                    (stop_samples["route_id"] == r_id) & (stop_samples["stop_id"] == s_id)
                ]["offset_min"]

            sched_off = float(stop["scheduled_offset_min"])
            sched_dt = dep_base + timedelta(minutes=sched_off)
            stop["scheduled_time_ist"] = sched_dt.strftime("%I:%M %p")

            if len(sub) > 0:
                med_off = float(sub.median())
                p25_off = float(sub.quantile(0.25))
                p75_off = float(sub.quantile(0.75))
            else:
                med_off = sched_off
                p25_off = sched_off
                p75_off = sched_off

            usual_dt = dep_base + timedelta(minutes=med_off)
            low_dt = dep_base + timedelta(minutes=p25_off)
            high_dt = dep_base + timedelta(minutes=p75_off)

            stop["usual_offset_min"] = round(med_off, 2)
            stop["usual_arrival_time_ist"] = usual_dt.strftime("%I:%M %p")
            stop["usual_window_ist"] = f"{low_dt.strftime('%I:%M %p')} - {high_dt.strftime('%I:%M %p')}"


def run_preprocessing() -> Dict[str, Any]:
    """Execute full preprocessing pipeline and write outputs to ml_eta/data/."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DAILY_LOGS_DIR.mkdir(parents=True, exist_ok=True)

    routes_meta: List[Dict[str, Any]] = []
    real_frames: List[pd.DataFrame] = []
    sim_frames: List[pd.DataFrame] = []

    for idx, cfg in enumerate(REAL_ROUTE_LOGS):
        primary_path = WORKSPACE_DIR / cfg["filename"]
        meta, base_real_df = build_route_and_real_trip(cfg)

        # Automatically discover daily GPS logger .txt files and merge any new stops
        route_daily_dir = DAILY_LOGS_DIR / cfg["route_id"]
        route_daily_dir.mkdir(parents=True, exist_ok=True)
        extra_files = [
            p for p in sorted(route_daily_dir.glob("*.txt")) if p.name != cfg["filename"]
        ]
        newly_added = merge_new_waypoints_into_route(meta, extra_files)

        # Re-extract real samples from primary log if new stops were merged
        if newly_added > 0 or extra_files:
            refreshed_primary = extract_real_trip_samples_for_log(
                primary_path, meta, trip_id=f"{cfg['route_id']}_real_01"
            )
            if not refreshed_primary.empty:
                base_real_df = refreshed_primary

        route_real_frames: List[pd.DataFrame] = [base_real_df]
        extra_idx = 2
        for extra_path in extra_files:
            trip_id = f"{cfg['route_id']}_real_{extra_idx:03d}_{_slugify(extra_path.stem)}"
            extra_df = extract_real_trip_samples_for_log(extra_path, meta, trip_id=trip_id)
            if not extra_df.empty:
                route_real_frames.append(extra_df)
                extra_idx += 1

        route_real_all = pd.concat(route_real_frames, ignore_index=True)
        meta["real_trip_count"] = int(route_real_all["trip_id"].nunique())

        sim_df = generate_simulated_trips(meta, base_real_df, seed=42 + idx)
        routes_meta.append(meta)
        real_frames.append(route_real_all)
        sim_frames.append(sim_df)

    real_all = pd.concat(real_frames, ignore_index=True)
    sim_all = pd.concat(sim_frames, ignore_index=True)
    combined = pd.concat([real_all, sim_all], ignore_index=True)

    enrich_usual_arrival_stats(routes_meta, combined)
    punctuality = build_punctuality_table(combined, routes_meta)

    real_path = DATA_DIR / "real_samples.csv"
    sim_path = DATA_DIR / "simulated_samples.csv"
    combined_path = DATA_DIR / "combined_samples.csv"
    routes_path = DATA_DIR / "routes_metadata.json"

    real_all.to_csv(real_path, index=False)
    sim_all.to_csv(sim_path, index=False)
    combined.to_csv(combined_path, index=False)
    routes_path.write_text(json.dumps(routes_meta, indent=2), encoding="utf-8")
    (DATA_DIR / PUNCTUALITY_FILE).write_text(json.dumps(punctuality, indent=2), encoding="utf-8")
    band_total = sum(len(s["bands"]) for r in punctuality["routes"].values() for s in r["stops"].values())
    band_ok = sum(
        1 for r in punctuality["routes"].values() for s in r["stops"].values()
        for b in s["bands"].values() if b["enough_data"]
    )

    summary = {
        "routes_count": len(routes_meta),
        "real_rows": int(len(real_all)),
        "simulated_rows": int(len(sim_all)),
        "combined_rows": int(len(combined)),
        "punctuality_bands_total": band_total,
        "punctuality_bands_with_enough_data": band_ok,
        "routes": [
            {
                "route_id": r["route_id"],
                "route_name": r["route_name"],
                "real_trips": r["real_trip_count"],
                "stops": len(r["stops"]),
                "distance_km": r["total_distance_km"],
                "duration_min": r["real_trip_duration_min"],
                "avg_speed_kmh": r["observed_avg_speed_kmh"],
            }
            for r in routes_meta
        ],
    }
    return summary


if __name__ == "__main__":
    info = run_preprocessing()
    print(json.dumps(info, indent=2))
