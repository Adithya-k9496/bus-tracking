"""Clean terminal viewer for route stops, usual arrival windows, and live ETA."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import DAILY_LOGS_DIR, DATA_DIR, REAL_ROUTE_LOGS, WORKSPACE_DIR
from .eta_predictor import ETAPredictor
from .preprocess import parse_gps_logger_csv


def _load_routes_meta() -> List[Dict[str, Any]]:
    meta_path = DATA_DIR / "routes_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError("routes_metadata.json not found. Run python -m ml_eta.preprocess first.")
    with meta_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def format_static_stops_table(route_meta: Dict[str, Any]) -> str:
    """Format a route's stop timetable (distance, scheduled, usually arrives) as a clean table."""
    lines = [
        "",
        f"  Route: {route_meta['route_name']} ({route_meta['route_id']})",
        f"  Distance: {route_meta['total_distance_km']:.2f} km | "
        f"Avg Speed: {route_meta['observed_avg_speed_kmh']:.1f} km/h | "
        f"Default Departure: {route_meta['scheduled_departure_ist']} IST",
        f"  {'#':>2}  {'Stop Name':<26} {'Dist(km)':>8}  {'Scheduled':>9}  {'Usually':>9}  {'Typical Window'}",
        "  " + "-" * 82,
    ]
    for s in route_meta["stops"]:
        lines.append(
            f"  {int(s['stop_index']) + 1:>2}  "
            f"{s['stop_name'][:26]:<26} "
            f"{float(s['distance_from_start_km']):>8.2f}  "
            f"{s.get('scheduled_time_ist', '—'):>9}  "
            f"{s.get('usual_arrival_time_ist', '—'):>9}  "
            f"{s.get('usual_window_ist', '—')}"
        )
    return "\n".join(lines)


def _find_route_log_file(route_id: str) -> Optional[Path]:
    for cfg in REAL_ROUTE_LOGS:
        if cfg["route_id"] != route_id:
            continue
        daily_dir = DAILY_LOGS_DIR / route_id
        if daily_dir.exists():
            daily_files = sorted(daily_dir.glob("*.txt"))
            if daily_files:
                return daily_files[-1]
        primary = WORKSPACE_DIR / cfg["filename"]
        if primary.exists():
            return primary
    return None


def predict_sample_for_route(
    route_id: str,
    progress_pct: int = 35,
    departure_ist: Optional[str] = None,
) -> Dict[str, Any]:
    """Run live ETA prediction at a chosen percentage along the route's GPS logger file."""
    log_path = _find_route_log_file(route_id)
    if log_path is None:
        raise FileNotFoundError(f"No GPS logger file found for {route_id}")

    _, trackpoints = parse_gps_logger_csv(log_path)
    if trackpoints.empty:
        raise ValueError(f"No valid GPS trackpoints found in {log_path.name}")

    idx = int(round((max(0, min(95, progress_pct)) / 100.0) * (len(trackpoints) - 1)))
    row = trackpoints.iloc[idx]

    predictor = ETAPredictor()
    pred = predictor.predict_route_eta(
        route_id=route_id,
        lat=float(row["lat"]),
        lon=float(row["lon"]),
        speed_kmh=float(row["smoothed_speed_kmh"]),
        timestamp=row["timestamp_ist"].strftime("%Y-%m-%d %H:%M:%S"),
        accuracy_m=float(row["accuracy_m"]),
        scheduled_departure_ist=departure_ist,
    )
    pred["_log_filename"] = log_path.name
    pred["_progress_pct"] = progress_pct
    return pred


def format_live_eta_stops_table(pred: Dict[str, Any]) -> str:
    """Format live per-stop ETA predictions as a clean terminal table."""
    lines = [
        "",
        "=" * 96,
        f"  LIVE BUS TRACKER — {pred.get('route_name', pred['route_id'])}",
        f"  GPS Log: {pred.get('_log_filename', 'N/A')} ({pred.get('_progress_pct', 0)}% along trip) | "
        f"Speed: {pred['current_speed_kmh']:.1f} km/h | Engine: {pred['method_used'].upper()}",
        f"  Progress: {pred['current_route_km']:.2f} / {pred['total_route_km']:.2f} km | "
        f"Next Stop: {pred['next_stop_name'] or 'Completed'} "
        f"({pred['next_stop_eta_min'] if pred['next_stop_eta_min'] is not None else 0:.0f} min) | "
        f"Status: {pred['overall_delay_status']}",
        "=" * 96,
        f"  {'#':>2}  {'Stop Name':<22} {'Status':<12} {'Dist':>6} {'Rem':>6} {'ETA':>6}  "
        f"{'Sched':>5} {'Exp':>5} {'Usually':<13} {'Delay'}",
        "  " + "-" * 94,
    ]
    for s in pred["stops"]:
        rem = f"{s['remaining_distance_km']:.1f}" if s["remaining_distance_km"] is not None else "—"
        if s["status"] == "departed":
            eta_str = "Pass"
        elif s["eta_minutes"] is not None:
            eta_str = f"{round(s['eta_minutes'])}m"
        else:
            eta_str = "—"

        lines.append(
            f"  {int(s['stop_index']) + 1:>2}  "
            f"{s['stop_name'][:22]:<22} "
            f"{s['status'].title():<12} "
            f"{s['distance_from_start_km']:>6.1f} "
            f"{rem:>6} "
            f"{eta_str:>6}  "
            f"{(s['scheduled_time'] or '—'):>5} "
            f"{(s['expected_arrival_time'] or '—'):>5} "
            f"{(s['usual_window'] or '—'):<13} "
            f"{s['delay_status']}"
        )
    lines.append("=" * 96)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Display clean route stop schedules & live ETAs.")
    parser.add_argument("--route", type=str, default=None, help="Route ID to inspect")
    parser.add_argument("--progress", type=int, default=None, help="Trip progress percentage (0-95)")
    parser.add_argument("--departure", type=str, default=None, help="Optional HH:MM departure IST")
    parser.add_argument("--all", action="store_true", help="Print stop timetables for all routes")
    args = parser.parse_args()

    routes_meta = _load_routes_meta()

    if args.all:
        print("=" * 86)
        print("  ALL ROUTES — STOP TIMETABLE & USUAL ARRIVAL WINDOWS")
        print("=" * 86)
        for rm in routes_meta:
            print(format_static_stops_table(rm))
        return

    route_id = args.route
    progress_pct = args.progress

    if route_id is None and sys.stdin.isatty():
        print("\nAvailable GPS Logger Routes:")
        for i, rm in enumerate(routes_meta, start=1):
            print(f"  {i}. {rm['route_name']} ({rm['route_id']}) — {len(rm['stops'])} stops, {rm['total_distance_km']:.1f} km")
        choice_raw = input(f"\nSelect route (1-{len(routes_meta)}) [1]: ").strip()
        choice = int(choice_raw) if choice_raw.isdigit() and 1 <= int(choice_raw) <= len(routes_meta) else 1
        route_id = routes_meta[choice - 1]["route_id"]

        if progress_pct is None:
            prog_raw = input("Enter trip progress % to preview (0-95) [35]: ").strip()
            progress_pct = int(prog_raw) if prog_raw.isdigit() else 35
    else:
        route_id = route_id or routes_meta[0]["route_id"]
        progress_pct = 35 if progress_pct is None else progress_pct

    pred = predict_sample_for_route(
        route_id=route_id,
        progress_pct=progress_pct,
        departure_ist=args.departure,
    )
    print(format_live_eta_stops_table(pred))


if __name__ == "__main__":
    main()
