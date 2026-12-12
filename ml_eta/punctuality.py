"""Punctuality history (SRS 3.9): the typical delay of a bus at a stop for a time-of-day band.

Delay (minutes) at a stop = minutes the bus took from trip start to that stop
minus the timetable's run time to that stop (scheduled_offset_min).
Positive = later than the timetable, negative = earlier.

A band is reported only when enough trips are available (MIN_TRIPS_FOR_PUNCTUALITY).
Real trips are used when there are enough of them. Otherwise simulated trips are added and
the result is labelled as simulated, as the SRS requires.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from .train_eval import get_time_bucket

PUNCTUALITY_FILE = "punctuality.json"
MIN_TRIPS_FOR_PUNCTUALITY = 5
ON_TIME_LIMIT_MIN = 1.0   # a typical delay smaller than this is shown as "on time"

BAND_LABELS: Dict[str, str] = {
    "morning_peak": "07:00-10:30",
    "midday": "10:30-16:00",
    "evening_peak": "16:00-20:00",
    "off_peak": "20:00-07:00",
}


def format_punctuality_message(median_delay_min: float, data_source: str) -> str:
    """Passenger text, e.g. 'usually about 6 min late at this time'."""
    if abs(median_delay_min) < ON_TIME_LIMIT_MIN:
        text = "usually on time at this time"
    elif median_delay_min > 0:
        text = f"usually about {int(round(median_delay_min))} min late at this time"
    else:
        text = f"usually about {int(round(-median_delay_min))} min early at this time"
    if data_source != "real":
        text += " (based on simulated trips)"
    return text


def compute_stop_delays(all_df: pd.DataFrame, routes_meta: List[Dict[str, Any]]) -> pd.DataFrame:
    """One row per (trip, stop): delay against the timetable and the time-of-day band."""
    df = all_df.copy()
    df["ping_dt"] = pd.to_datetime(df["timestamp_ist"])
    starts = df.groupby(["route_id", "trip_id"])["ping_dt"].min().rename("trip_start").reset_index()

    # Same arrival estimate as the "usual arrival" statistics: the ping nearest the stop + its ETA
    idx = df.groupby(["route_id", "trip_id", "stop_id"])["remaining_distance_km"].idxmin()
    s = df.loc[idx].copy()
    s["arrival_dt"] = s["ping_dt"] + pd.to_timedelta(s["actual_eta_min"], unit="m")
    s = s.merge(starts, on=["route_id", "trip_id"], how="left")
    s["offset_min"] = (s["arrival_dt"] - s["trip_start"]).dt.total_seconds() / 60.0

    scheduled = {
        (r["route_id"], str(st["stop_id"])): float(st["scheduled_offset_min"])
        for r in routes_meta
        for st in r["stops"]
    }
    s["scheduled_offset_min"] = [
        scheduled.get((rid, str(sid))) for rid, sid in zip(s["route_id"], s["stop_id"])
    ]
    s = s.dropna(subset=["scheduled_offset_min"]).copy()
    s["delay_min"] = s["offset_min"] - s["scheduled_offset_min"]
    s["arrival_min"] = s["arrival_dt"].dt.hour * 60 + s["arrival_dt"].dt.minute
    s["band"] = s["arrival_min"].apply(get_time_bucket)
    s["stop_id"] = s["stop_id"].astype(str)
    return s[["route_id", "trip_id", "stop_id", "data_source", "delay_min", "band"]]


def build_punctuality_table(
    all_df: pd.DataFrame,
    routes_meta: List[Dict[str, Any]],
    min_trips: int = MIN_TRIPS_FOR_PUNCTUALITY,
) -> Dict[str, Any]:
    delays = compute_stop_delays(all_df, routes_meta)
    routes_out: Dict[str, Any] = {}
    for route in routes_meta:
        rid = route["route_id"]
        route_delays = delays[delays["route_id"] == rid]
        stops_out: Dict[str, Any] = {}
        for stop in route["stops"]:
            sid = str(stop["stop_id"])
            stop_delays = route_delays[route_delays["stop_id"] == sid]
            bands: Dict[str, Any] = {}
            for band, label in BAND_LABELS.items():
                b = stop_delays[stop_delays["band"] == band]
                real = b.loc[b["data_source"] == "real", "delay_min"]
                sim = b.loc[b["data_source"] == "simulated", "delay_min"]
                entry: Dict[str, Any] = {
                    "band": band,
                    "band_label": label,
                    "trips": int(len(real) + len(sim)),
                    "real_trips": int(len(real)),
                    "simulated_trips": int(len(sim)),
                    "enough_data": False,
                    "data_source": None,
                    "median_delay_min": None,
                    "p25_delay_min": None,
                    "p75_delay_min": None,
                    "message": None,
                }
                used: Optional[pd.Series] = None
                source = None
                if len(real) >= min_trips:
                    used, source = real, "real"
                elif len(real) + len(sim) >= min_trips:
                    used = pd.concat([real, sim])
                    source = "simulated" if len(real) == 0 else "real+simulated"
                if used is not None and source is not None:
                    median = float(used.median())
                    entry.update(
                        enough_data=True,
                        data_source=source,
                        median_delay_min=round(median, 2),
                        p25_delay_min=round(float(used.quantile(0.25)), 2),
                        p75_delay_min=round(float(used.quantile(0.75)), 2),
                        message=format_punctuality_message(median, source),
                    )
                bands[band] = entry
            stops_out[sid] = {"stop_name": stop["stop_name"], "bands": bands}
        routes_out[rid] = {"route_name": route["route_name"], "stops": stops_out}
    return {
        "min_trips": min_trips,
        "delay_definition": (
            "Minutes later (+) or earlier (-) than the timetable's run time from trip start to the stop."
        ),
        "note": (
            "A message is given only when a stop and time band has at least min_trips trips. "
            "Results that include simulated trips are labelled in data_source and in the message."
        ),
        "routes": routes_out,
    }


def band_for_time(time_of_day_min: float) -> str:
    return get_time_bucket(time_of_day_min)


def minutes_from_hhmm(value: Optional[str], default_now: datetime) -> float:
    """'HH:MM' -> minutes since midnight; None -> the time of default_now."""
    if not value:
        return default_now.hour * 60 + default_now.minute
    hh, mm = value.strip().split(":")[:2]
    h, m = int(hh), int(mm)
    if not (0 <= h < 24 and 0 <= m < 60):
        raise ValueError("time must be HH:MM (24 hour)")
    return h * 60 + m
