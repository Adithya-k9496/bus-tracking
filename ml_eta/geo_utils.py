"""Geospatial helpers for route polyline distances and GPS snapping."""

import math
from typing import Dict, List, Optional, Sequence, Tuple

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def compute_cumulative_distances_km(
    points: Sequence[Tuple[float, float]]
) -> List[float]:
    """Compute cumulative distance along an ordered polyline in kilometers."""
    if not points:
        return []
    cum = [0.0]
    for i in range(1, len(points)):
        d = haversine_km(points[i - 1][0], points[i - 1][1], points[i][0], points[i][1])
        cum.append(cum[-1] + d)
    return cum


def _project_onto_segment_km(
    lat: float,
    lon: float,
    a_lat: float,
    a_lon: float,
    b_lat: float,
    b_lon: float,
) -> Tuple[float, float]:
    """
    Project (lat, lon) onto segment AB using a local equirectangular approximation.
    Returns (fraction_t_in_0_1, perpendicular_distance_km).
    """
    ref_lat_rad = math.radians((a_lat + b_lat) * 0.5)
    cos_lat = max(math.cos(ref_lat_rad), 1e-6)
    km_per_deg_lat = 111.32
    km_per_deg_lon = 111.32 * cos_lat

    ax, ay = 0.0, 0.0
    bx = (b_lon - a_lon) * km_per_deg_lon
    by = (b_lat - a_lat) * km_per_deg_lat
    px = (lon - a_lon) * km_per_deg_lon
    py = (lat - a_lat) * km_per_deg_lat

    ab2 = bx * bx + by * by
    if ab2 <= 1e-12:
        return 0.0, math.hypot(px - ax, py - ay)

    t = max(0.0, min(1.0, (px * bx + py * by) / ab2))
    proj_x = ax + t * bx
    proj_y = ay + t * by
    dist_km = math.hypot(px - proj_x, py - proj_y)
    return t, dist_km


def snap_to_polyline(
    lat: float,
    lon: float,
    polyline: Sequence[Tuple[float, float]],
    cum_distances_km: Sequence[float],
    min_route_km: Optional[float] = None,
) -> Tuple[float, float, int]:
    """
    Snap a GPS coordinate to the closest point on a route polyline.
    If min_route_km is provided, prefers forward progress unless the point is
    significantly closer earlier on the route.

    Returns (snapped_distance_along_route_km, off_route_distance_km, segment_index).
    """
    if len(polyline) == 0:
        return 0.0, float("inf"), 0
    if len(polyline) == 1:
        return 0.0, haversine_km(lat, lon, polyline[0][0], polyline[0][1]), 0

    best_dist = float("inf")
    best_along_km = 0.0
    best_idx = 0

    for i in range(len(polyline) - 1):
        t, perp_km = _project_onto_segment_km(
            lat,
            lon,
            polyline[i][0],
            polyline[i][1],
            polyline[i + 1][0],
            polyline[i + 1][1],
        )
        seg_len = cum_distances_km[i + 1] - cum_distances_km[i]
        along_km = cum_distances_km[i] + t * seg_len

        if min_route_km is not None and along_km + 0.05 < min_route_km:
            continue

        if perp_km < best_dist:
            best_dist = perp_km
            best_along_km = along_km
            best_idx = i

    if best_dist == float("inf"):
        return snap_to_polyline(lat, lon, polyline, cum_distances_km, min_route_km=None)

    return best_along_km, best_dist, best_idx


def downsample_polyline(
    points: Sequence[Tuple[float, float]],
    min_spacing_km: float = 0.03,
) -> List[Tuple[float, float]]:
    """Reduce a dense 1Hz GPS trace into a compact route polyline (~30m spacing)."""
    if not points:
        return []
    sampled = [points[0]]
    for pt in points[1:-1]:
        if haversine_km(sampled[-1][0], sampled[-1][1], pt[0], pt[1]) >= min_spacing_km:
            sampled.append(pt)
    if len(points) > 1:
        sampled.append(points[-1])
    return sampled


def is_valid_gps_point(
    lat: float,
    lon: float,
    accuracy_m: Optional[float] = None,
    max_accuracy_m: float = 25.0,
) -> bool:
    """Validate WGS84 coordinates and GPS accuracy."""
    if lat is None or lon is None:
        return False
    if math.isnan(lat) or math.isnan(lon):
        return False
    if abs(lat) < 1e-6 and abs(lon) < 1e-6:
        return False
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return False
    if accuracy_m is not None and not math.isnan(accuracy_m) and accuracy_m > max_accuracy_m:
        return False
    return True
