"""Automated tests for preprocessing, ML/fallback ETA logic, and FastAPI endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from ml_eta.api import app
from ml_eta.config import ARTIFACTS_DIR, DATA_DIR, WORKSPACE_DIR
from ml_eta.eta_predictor import ETAPredictor, parse_timestamp_ist
from ml_eta.preprocess import extract_real_trip_samples_for_log

client = TestClient(app)


def test_generated_datasets_and_labels() -> None:
    real_path = Path(DATA_DIR) / "real_samples.csv"
    sim_path = Path(DATA_DIR) / "simulated_samples.csv"
    comb_path = Path(DATA_DIR) / "combined_samples.csv"
    meta_path = Path(DATA_DIR) / "routes_metadata.json"

    assert real_path.exists()
    assert sim_path.exists()
    assert comb_path.exists()
    assert meta_path.exists()

    real_df = pd.read_csv(real_path)
    sim_df = pd.read_csv(sim_path)
    comb_df = pd.read_csv(comb_path)

    assert set(real_df["data_source"].unique()) == {"real"}
    assert set(sim_df["data_source"].unique()) == {"simulated"}
    assert len(comb_df) == len(real_df) + len(sim_df)
    assert real_df["route_id"].nunique() == 4


def test_utc_to_ist_conversion() -> None:
    dt_utc = parse_timestamp_ist("2026-12-02T02:37:28Z")
    assert dt_utc.hour == 8
    assert dt_utc.minute == 7
    dt_naive = parse_timestamp_ist("2026-12-02T08:07:28")
    assert dt_naive.hour == 8
    assert dt_naive.minute == 7


def _sample_midroute_point(route_id: str) -> dict:
    with (Path(DATA_DIR) / "routes_metadata.json").open("r", encoding="utf-8") as fh:
        routes = {r["route_id"]: r for r in json.load(fh)}
    route = routes[route_id]
    mid_stop = route["stops"][len(route["stops"]) // 2]
    return {
        "route": route,
        "mid_stop": mid_stop,
        "next_stop": route["stops"][min(len(route["stops"]) - 1, len(route["stops"]) // 2 + 1)],
    }


def test_normal_prediction_and_monotonic_etas() -> None:
    predictor = ETAPredictor()
    sample = _sample_midroute_point("route_yuvakshetra_1")
    mid_stop = sample["mid_stop"]

    res = predictor.predict_route_eta(
        route_id="route_yuvakshetra_1",
        lat=mid_stop["lat"],
        lon=mid_stop["lon"],
        speed_kmh=36.0,
        timestamp="2026-12-02T08:30:00",
        accuracy_m=6.0,
    )

    assert res["route_found"] is True
    assert res["gps_valid"] is True
    assert res["fallback_reason"] is None
    assert res["method_used"] == "random_forest"

    statuses = {s["status"] for s in res["stops"]}
    assert "departed" in statuses
    assert any(s in statuses for s in ("approaching", "upcoming"))

    upcoming = [s for s in res["stops"] if s["status"] in ("approaching", "upcoming")]
    etas = [s["eta_minutes"] for s in upcoming]
    assert etas == sorted(etas)
    assert upcoming[0]["usual_arrival_time"]
    assert upcoming[0]["usual_window"]
    assert upcoming[0]["delay_status"]


def test_stationary_bus_fallback() -> None:
    predictor = ETAPredictor()
    sample = _sample_midroute_point("route_chittur_hajimahal")
    stop0 = sample["route"]["stops"][0]

    res = predictor.predict_route_eta(
        route_id="route_chittur_hajimahal",
        lat=stop0["lat"],
        lon=stop0["lon"],
        speed_kmh=0.0,
        timestamp="2026-12-03T09:53:00",
        accuracy_m=5.0,
    )

    assert res["method_used"] == "conventional"
    assert res["fallback_reason"] == "stationary_bus"
    upcoming = [s for s in res["stops"] if s["status"] in ("approaching", "upcoming")]
    assert len(upcoming) > 0
    assert all(s["eta_minutes"] is not None and s["eta_minutes"] >= 0.0 for s in upcoming)


def test_unreliable_gps_fallback() -> None:
    predictor = ETAPredictor()
    sample = _sample_midroute_point("route_puthunagaram_chittur")
    stop0 = sample["route"]["stops"][0]

    res = predictor.predict_route_eta(
        route_id="route_puthunagaram_chittur",
        lat=stop0["lat"],
        lon=stop0["lon"],
        speed_kmh=32.0,
        timestamp="2026-12-03T14:10:00",
        accuracy_m=75.0,
    )

    assert res["gps_valid"] is False
    assert res["method_used"] == "conventional"
    assert res["fallback_reason"] == "unreliable_gps"


def test_unseen_route_fallback() -> None:
    predictor = ETAPredictor()
    res = predictor.predict_route_eta(
        route_id="route_unknown_99",
        lat=10.76,
        lon=76.74,
        speed_kmh=30.0,
        timestamp="2026-12-03T10:00:00",
        accuracy_m=5.0,
        fallback_remaining_distance_km=6.0,
    )

    assert res["route_found"] is False
    assert res["method_used"] == "conventional"
    assert res["fallback_reason"] == "unseen_route"
    assert res["fallback_eta_minutes"] == 12.0
    assert res["fallback_expected_arrival_time"] == "10:12"


def test_diversion_not_served_and_extra_distance() -> None:
    predictor = ETAPredictor()
    sample = _sample_midroute_point("route_puthunagaram_chittur")
    stop0 = sample["route"]["stops"][0]
    skipped = sample["mid_stop"]["stop_id"]
    downstream = sample["next_stop"]["stop_id"]

    normal = predictor.predict_route_eta(
        route_id="route_puthunagaram_chittur",
        lat=stop0["lat"],
        lon=stop0["lon"],
        speed_kmh=35.0,
        timestamp="2026-12-03T14:08:00",
        accuracy_m=5.0,
    )
    diverted = predictor.predict_route_eta(
        route_id="route_puthunagaram_chittur",
        lat=stop0["lat"],
        lon=stop0["lon"],
        speed_kmh=35.0,
        timestamp="2026-12-03T14:08:00",
        accuracy_m=5.0,
        skipped_stop_ids=[skipped],
        detour_extra_distance_km=1.5,
    )

    assert diverted["diversion_active"] is True
    div_map = {s["stop_id"]: s for s in diverted["stops"]}
    norm_map = {s["stop_id"]: s for s in normal["stops"]}
    assert div_map[skipped]["status"] == "not_served"
    assert div_map[skipped]["eta_minutes"] is None
    assert div_map[downstream]["remaining_distance_km"] > norm_map[downstream]["remaining_distance_km"]


def test_fastapi_endpoints() -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["model_loaded"] is True

    routes = client.get("/routes")
    assert routes.status_code == 200
    assert len(routes.json()["routes"]) == 4

    schedule = client.get("/routes/route_yuvakshetra_1/schedule?scheduled_departure_ist=08:00")
    assert schedule.status_code == 200
    assert schedule.json()["scheduled_departure_ist"] == "08:00"
    assert len(schedule.json()["stops"]) >= 8

    metrics = client.get("/model-metrics")
    assert metrics.status_code == 200
    assert Path(ARTIFACTS_DIR / "metrics_report.json").exists()

    sample = _sample_midroute_point("route_yuvakshetra_1")
    pred = client.post(
        "/predict-eta",
        json={
            "route_id": "route_yuvakshetra_1",
            "lat": sample["mid_stop"]["lat"],
            "lon": sample["mid_stop"]["lon"],
            "speed_ms": 10.0,
            "timestamp": "2026-12-02T08:30:00",
            "accuracy_m": 5.0,
        },
    )
    assert pred.status_code == 200
    body = pred.json()
    assert body["current_speed_kmh"] == 36.0
    assert body["route_found"] is True


def test_daily_log_extraction_without_waypoints(tmp_path: Path) -> None:
    src = Path(WORKSPACE_DIR) / "20261202-080728 - Yuvakshetra 1.txt"
    lines = src.read_text(encoding="utf-8").splitlines()
    # Keep header + only T trackpoints (simulates daily logging without re-marking W stops)
    t_only = [lines[0]] + [ln for ln in lines[1:] if ln.startswith("T,")]
    daily_csv = tmp_path / "daily_yuvakshetra_test.txt"
    daily_csv.write_text("\n".join(t_only), encoding="utf-8")

    with (Path(DATA_DIR) / "routes_metadata.json").open("r", encoding="utf-8") as fh:
        routes = {r["route_id"]: r for r in json.load(fh)}

    df = extract_real_trip_samples_for_log(
        daily_csv,
        routes["route_yuvakshetra_1"],
        trip_id="route_yuvakshetra_1_real_daily_test",
    )
    assert not df.empty
    assert set(df["data_source"].unique()) == {"real"}
    assert df["stop_id"].nunique() >= 8


def test_ui_and_gps_log_selector_endpoints() -> None:
    ui = client.get("/")
    assert ui.status_code == 200
    assert "Smart Bus Live Tracker" in ui.text

    logs = client.get("/gps-logs")
    assert logs.status_code == 200
    log_items = logs.json()["logs"]
    assert len(log_items) >= 3

    replay = client.get("/gps-logs/route_yuvakshetra_1/replay?samples=15")
    assert replay.status_code == 200
    assert len(replay.json()["points"]) == 15

    quick = client.get("/predict-by-route?route_id=route_yuvakshetra_1&progress_pct=40")
    assert quick.status_code == 200
    q = quick.json()
    assert q["route"] == "Anicode - Yuvakshetra"
    assert len(q["stops"]) >= 8
    assert "usually" in q["stops"][0]


def test_show_stops_terminal_formatter() -> None:
    from ml_eta.show_stops import format_live_eta_stops_table, predict_sample_for_route

    pred = predict_sample_for_route("route_yuvakshetra_1", progress_pct=40)
    table = format_live_eta_stops_table(pred)
    assert "LIVE BUS TRACKER" in table
    assert "Anicode" in table
    assert "Yuvakshetra" in table


def test_combined_yuvakshetra_stops_and_trips() -> None:
    with (Path(DATA_DIR) / "routes_metadata.json").open("r", encoding="utf-8") as fh:
        routes = {r["route_id"]: r for r in json.load(fh)}
    yuv = routes["route_yuvakshetra_1"]
    stop_names = [s["stop_name"] for s in yuv["stops"]]

    assert yuv["real_trip_count"] >= 2
    assert len(stop_names) >= 12
    for expected in [
        "Anicode",
        "Vadakkathara",
        "Athicode",
        "Bus stop 2",
        "Kallutyal",
        "Kullimattum",
        "Kodumbu",
        "Althara",
        "Kodumbu library stop",
        "Kallingal",
        "Kadamkode",
        "Yuvakshetra",
    ]:
        assert expected in stop_names

    logs = client.get("/gps-logs").json()["logs"]
    yuv_logs = [item for item in logs if item["route_id"] == "route_yuvakshetra_1"]
    assert len(yuv_logs) >= 2


def test_combined_puthunagaram_chittur_stops_and_trips() -> None:
    with (Path(DATA_DIR) / "routes_metadata.json").open("r", encoding="utf-8") as fh:
        routes = {r["route_id"]: r for r in json.load(fh)}
    puth = routes["route_puthunagaram_chittur"]
    stop_names = [s["stop_name"] for s in puth["stops"]]

    assert puth["real_trip_count"] >= 2
    assert len(stop_names) >= 15
    for expected in [
        "Kulathumedu stop",
        "Muslim high school",
        "Puthunagaram stop",
        "Palimoku thathamangalam",
        "Muncipal stand thathamangalam",
        "Thathamangalam",
        "Mettupalayam stop",
        "Fire station stop",
        "Chittur collage stop",
        "Ambattupalayam stop",
        "Chittu boys school stop",
        "Teachers institute stop",
        "Nerhu auditorium stop",
        "Anicode stop",
        "Chittur post office",
    ]:
        assert expected in stop_names

    logs = client.get("/gps-logs").json()["logs"]
    puth_logs = [item for item in logs if item["route_id"] == "route_puthunagaram_chittur"]
    assert len(puth_logs) >= 2


def test_leaflet_map_and_socketio_live_tracking(monkeypatch) -> None:
    import asyncio
    from ml_eta.api import (
        LIVE_BUS_STATE,
        on_driver_end_trip,
        on_driver_location,
        on_driver_start_trip,
        on_passenger_join,
        sio,
    )

    ui = client.get("/")
    assert ui.status_code == 200
    assert "leaflet" in ui.text.lower()
    assert "openstreetmap.org" in ui.text.lower()
    assert "socket.io" in ui.text.lower()

    map_res = client.get("/routes/route_yuvakshetra_1/map")
    assert map_res.status_code == 200
    map_body = map_res.json()
    assert len(map_body["polyline"]) > 20
    assert len(map_body["stops"]) >= 12

    sio_handshake = client.get("/socket.io/?EIO=4&transport=polling")
    assert sio_handshake.status_code == 200
    assert "sid" in sio_handshake.text

    sample = _sample_midroute_point("route_yuvakshetra_1")
    mid_stop = sample["mid_stop"]

    try:
        LIVE_BUS_STATE.clear()
        live_res = client.post(
            "/live/location",
            json={
                "route_id": "route_yuvakshetra_1",
                "bus_id": "bus_test_1",
                "lat": mid_stop["lat"],
                "lon": mid_stop["lon"],
                "speed_kmh": 34.0,
                "timestamp": "2026-12-05T08:30:00",
                "accuracy_m": 6.0,
            },
        )
        assert live_res.status_code == 200
        live_body = live_res.json()
        assert live_body["bus_id"] == "bus_test_1"
        assert live_body["live_active"] is True
        assert live_body["method_used"] == "random_forest"

        buses_res = client.get("/live/buses?route_id=route_yuvakshetra_1")
        assert buses_res.status_code == 200
        assert len(buses_res.json()["buses"]) == 1

        joined_rooms = []
        emitted_events = []

        async def _fake_enter_room(sid: str, room: str) -> None:
            joined_rooms.append((sid, room))

        async def _fake_emit(event: str, data=None, **kwargs) -> None:
            emitted_events.append((event, data, kwargs))

        monkeypatch.setattr(sio, "enter_room", _fake_enter_room)
        monkeypatch.setattr(sio, "emit", _fake_emit)

        async def _run_sio_flow() -> None:
            start_ack = await on_driver_start_trip(
                "driver-sid-1",
                {"route_id": "route_puthunagaram_chittur", "bus_id": "bus_sio_test"},
            )
            assert start_ack["ok"] is True

            loc_ack = await on_driver_location(
                "driver-sid-1",
                {
                    "route_id": "route_puthunagaram_chittur",
                    "bus_id": "bus_sio_test",
                    "lat": 10.68292,
                    "lon": 76.70622,
                    "speed_kmh": 28.0,
                    "accuracy_m": 4.0,
                    "timestamp": "2026-12-05T14:15:00",
                },
            )
            assert loc_ack["ok"] is True
            assert loc_ack["eta"]["bus_id"] == "bus_sio_test"

            join_ack = await on_passenger_join(
                "passenger-sid-1",
                {"route_id": "route_puthunagaram_chittur"},
            )
            assert join_ack["ok"] is True
            assert join_ack["has_live_bus"] is True

            end_ack = await on_driver_end_trip(
                "driver-sid-1",
                {"route_id": "route_puthunagaram_chittur", "bus_id": "bus_sio_test"},
            )
            assert end_ack["ok"] is True
            assert end_ack["status"] == "ended"

        asyncio.run(_run_sio_flow())

        assert ("passenger-sid-1", "route:route_puthunagaram_chittur") in joined_rooms
        event_names = [e[0] for e in emitted_events]
        assert "bus:trip_status" in event_names
        assert "bus:eta_update" in event_names
    finally:
        LIVE_BUS_STATE.clear()


def test_new_nemmara_college_route() -> None:
    with (Path(DATA_DIR) / "routes_metadata.json").open("r", encoding="utf-8") as fh:
        routes = {r["route_id"]: r for r in json.load(fh)}
    col = routes["route_nemmara_college"]
    stop_names = [s["stop_name"] for s in col["stops"]]

    assert len(stop_names) == 25
    assert stop_names[0] == "Nemmara"
    assert stop_names[-1] == "Yuvakshetra"
    for merged_stop in ("Vadakkathara", "Kullimattum", "Kodumbu Junction", "Althara", "Kadamkode", "Yuvakshetra"):
        assert merged_stop in stop_names

    map_res = client.get("/routes/route_nemmara_college/map")
    assert map_res.status_code == 200
    assert len(map_res.json()["stops"]) == 25

    quick = client.get("/predict-by-route?route_id=route_nemmara_college&progress_pct=40")
    assert quick.status_code == 200
    assert quick.json()["route"] == "Nemmara - Yuvakshetra (College)"


# --------------------------------------------------------------------------- #
# Error range, method label and accuracy panel (Member 4 tasks in the updated SRS 3.3 / 3.6)
# --------------------------------------------------------------------------- #
def test_error_bands_use_larger_of_simulated_and_real_mae() -> None:
    import numpy as np

    from ml_eta.train_eval import MIN_ROWS_PER_BAND, compute_error_bands

    n = MIN_ROWS_PER_BAND + 10
    sim = pd.DataFrame(
        {"remaining_distance_km": np.full(n, 0.5), "y": np.full(n, 10.0),
         "random_forest": np.full(n, 11.0), "conventional": np.full(n, 20.0)}
    )
    real = pd.DataFrame(
        {"remaining_distance_km": np.full(n, 0.5), "y": np.full(n, 10.0),
         "random_forest": np.full(n, 12.5), "conventional": np.full(n, 30.0)}
    )
    bands = compute_error_bands(sim, real)["methods"]
    first = bands["random_forest"][0]
    assert first["min_km"] == 0.0 and first["max_km"] == 1.0
    assert first["margin_min"] == 2.5                       # real MAE 2.5 > simulated MAE 1.0
    assert bands["conventional"][0]["margin_min"] == 20.0  # simulated MAE 10, real MAE 20 -> larger
    assert bands["random_forest"][1]["margin_min"] is None  # 1-2 km band has no rows -> no range


def test_eta_text_and_error_range_on_every_upcoming_stop() -> None:
    from ml_eta.eta_predictor import _format_eta_text

    assert _format_eta_text(12.2, 3.1) == "about 12 min (±3 min)"
    assert _format_eta_text(12.2, 0.2) == "about 12 min (±1 min)"   # never shown below 1 min
    assert _format_eta_text(12.2, None) == "about 12 min (estimate)"
    assert _format_eta_text(0.2, 3.0) == "arriving now"

    predictor = ETAPredictor()
    lat, lon = predictor.routes["route_yuvakshetra_1"]["polyline"][50]
    bands = [{"min_km": 0.0, "max_km": None, "margin_min": 3.0}]
    predictor.bundle = {
        "selected_method": "conventional",
        "route_avg_speeds": {},
        "error_bands": {"random_forest": bands, "conventional": bands},
        "error_bands_note": "test note",
    }
    args = ("route_yuvakshetra_1", lat, lon, 30.0, "2026-12-11T08:30:00+05:30")
    res = predictor.predict_route_eta(*args, accuracy_m=5.0)

    upcoming = [s for s in res["stops"] if s["status"] in ("approaching", "upcoming")]
    assert upcoming
    for s in upcoming:
        assert s["method_used"] == res["method_used"]
        assert s["error_margin_min"] == 3.0
        assert s["eta_text"] == "arriving now" or s["eta_text"].endswith("(±3 min)")
        lo, hi = s["eta_range_min"]
        assert lo <= s["eta_minutes"] <= hi
    for s in (x for x in res["stops"] if x["status"] == "departed"):
        assert s["eta_text"] is None and s["error_margin_min"] is None
    assert res["error_margin_basis"] == "test note"

    # No error bands available: still shown, labelled as an estimate, without a range
    predictor.bundle = {"selected_method": "conventional", "route_avg_speeds": {}}
    res2 = predictor.predict_route_eta(*args, accuracy_m=5.0)
    nxt = next(s for s in res2["stops"] if s["status"] in ("approaching", "upcoming") and s["eta_minutes"] >= 1)
    assert nxt["error_margin_min"] is None and nxt["eta_text"].endswith("(estimate)")


def test_accuracy_panel_endpoint_and_metrics_history(tmp_path: Path) -> None:
    response = client.get("/accuracy-panel")
    assert response.status_code == 200
    body = response.json()
    assert body["selected_method"] in ("random_forest", "conventional")
    assert len(body["routes"]) >= 1
    for r in body["routes"]:
        assert {"mae_min", "rmse_min"} <= set(r["random_forest"])
        assert {"mae_min", "rmse_min"} <= set(r["conventional"])
        assert r["lower_error_method"] in ("random_forest", "conventional")
    assert isinstance(body["trend"], list)

    from ml_eta.train_eval import update_metrics_history

    report = json.loads((Path(ARTIFACTS_DIR) / "metrics_report.json").read_text(encoding="utf-8"))
    update_metrics_history(report, tmp_path)
    update_metrics_history(report, tmp_path)
    history = json.loads((tmp_path / "metrics_history.json").read_text(encoding="utf-8"))
    assert len(history) == 2
    assert history[-1]["by_route"] and "random_forest" in history[-1]["overall"]


# --------------------------------------------------------------------------- #
# Late / duplicate / future points and trip import (updated SRS 3.7.3)
# --------------------------------------------------------------------------- #
def _route_polyline(route_id: str = "route_yuvakshetra_1"):
    with (Path(DATA_DIR) / "routes_metadata.json").open("r", encoding="utf-8") as fh:
        return next(r for r in json.load(fh) if r["route_id"] == route_id)["polyline"]


def test_live_location_guards_duplicate_late_and_future_points(monkeypatch) -> None:
    import ml_eta.api as api_module

    emitted = []

    async def fake_emit(event, data=None, room=None, to=None, **kwargs):
        emitted.append(event)

    monkeypatch.setattr(api_module.sio, "emit", fake_emit)
    api_module.LIVE_BUS_STATE.pop("guard_bus", None)
    poly = _route_polyline()

    def post(i, ts, **extra):
        lat, lon = poly[i]
        return client.post(
            "/live/location",
            json={"route_id": "route_yuvakshetra_1", "bus_id": "guard_bus", "lat": lat, "lon": lon,
                  "speed_kmh": 30.0, "accuracy_m": 6.0, "timestamp": ts, **extra},
        )

    first = post(200, "2026-12-11T08:30:00+05:30", trip_id="t1", sequence=5)
    assert first.status_code == 200 and first.json()["update_status"] == "accepted"
    km_live = first.json()["current_route_km"]

    dup = post(200, "2026-12-11T08:30:00+05:30", trip_id="t1", sequence=5)
    assert dup.json()["update_status"] == "duplicate"

    late = post(60, "2026-12-11T08:20:00+05:30", trip_id="t1", sequence=2)
    assert late.json()["update_status"] == "late_stored"
    assert late.json()["current_route_km"] == km_live           # live bus did not move back
    assert api_module.LIVE_BUS_STATE["guard_bus"]["last_ts"].isoformat().startswith("2026-12-11T08:30:00")

    future = post(220, "2999-01-01T08:30:00+05:30")
    assert future.status_code == 400
    assert api_module.LIVE_BUS_STATE["guard_bus"]["last_ts"].year == 2026

    newer = post(210, "2026-12-11T08:31:00+05:30", trip_id="t1", sequence=6)
    assert newer.json()["update_status"] == "accepted"

    back = post(100, "2026-12-11T08:00:00+05:30", allow_backward=True)   # replay mode is not blocked
    assert back.json()["update_status"] == "accepted"

    # passengers only receive the accepted points (first, newer, back), never duplicates or late points
    assert emitted.count("bus:eta_update") == 3


def test_trip_import_cleans_merges_and_saves_for_retraining(tmp_path: Path, monkeypatch) -> None:
    from datetime import datetime, timedelta, timezone

    import ml_eta.api as api_module
    from ml_eta.preprocess import parse_gps_logger_csv

    monkeypatch.setattr(api_module, "DAILY_LOGS_DIR", tmp_path)
    poly = _route_polyline()
    ist = timezone(timedelta(hours=5, minutes=30))
    t0 = datetime(2026, 12, 11, 8, 0, 0, tzinfo=ist)
    pts = [
        {"lat": poly[i * 3][0], "lon": poly[i * 3][1], "speed_kmh": 30.0, "accuracy_m": 6.0,
         "sequence": i, "timestamp": (t0 + timedelta(seconds=5 * i)).isoformat()}
        for i in range(40)
    ]
    base = {"route_id": "route_yuvakshetra_1", "trip_id": "late-trip-1", "bus_id": "bus_a"}

    # batch 1 = the NEWEST 20 points (store-and-forward sends newest first) + bad rows
    bad = [
        dict(pts[25]),                                                          # duplicate
        {**pts[26], "sequence": 100, "timestamp": (t0 + timedelta(seconds=999)).isoformat(),
         "accuracy_m": 80.0},                                                   # poor accuracy
        {**pts[27], "sequence": 101, "timestamp": "2999-01-01T00:00:00+05:30"},  # future
        {**pts[28], "sequence": 102, "timestamp": (t0 + timedelta(seconds=998)).isoformat(),
         "lat": 123.0},                                                         # impossible latitude
    ]
    r1 = client.post("/trips/import", json={**base, "points": pts[20:] + bad})
    assert r1.status_code == 200, r1.text
    b1 = r1.json()
    assert b1["accepted"] == 20 and b1["merged_with_existing"] == 0
    assert b1["dropped"] == {"invalid_gps": 2, "future_timestamp": 1, "duplicate": 1}
    assert b1["saved_log_file"]

    # batch 2 = the OLDER 20 points arriving late -> merged into the same log
    r2 = client.post("/trips/import", json={**base, "points": pts[:20]})
    b2 = r2.json()
    assert b2["accepted"] == 20 and b2["merged_with_existing"] == 20 and b2["points_in_log"] == 40
    assert b2["saved_log_file"] == b1["saved_log_file"]
    assert len(list((tmp_path / "route_yuvakshetra_1").glob("*.txt"))) == 1

    _, tp = parse_gps_logger_csv(tmp_path / "route_yuvakshetra_1" / b2["saved_log_file"])
    assert len(tp) == 40 and tp["timestamp_ist"].is_monotonic_increasing

    # passenger estimates are never accepted; unknown routes are rejected
    assert client.post("/trips/import", json={**base, "source": "passenger_estimate", "points": pts}).status_code == 400
    assert client.post("/trips/import", json={**base, "route_id": "nope", "points": pts}).status_code == 404

    # too few valid points -> not saved
    r3 = client.post("/trips/import", json={**base, "trip_id": "tiny", "points": pts[:5]})
    assert r3.json()["saved_log_file"] is None


# --------------------------------------------------------------------------- #
# Punctuality history (SRS 3.9; enhancement)
# --------------------------------------------------------------------------- #
def _punctuality_fixture(n_real: int, n_sim: int, delay: float):
    """One route, one stop; trips arrive in the morning peak with the given delay (minutes)."""
    rows = []
    for k in range(n_real + n_sim):
        source = "real" if k < n_real else "simulated"
        rows.append(
            {"route_id": "r1", "trip_id": f"t{k}", "data_source": source, "stop_id": "s1",
             "timestamp_ist": "2026-12-03 08:00:00", "remaining_distance_km": 0.0,
             "actual_eta_min": 10.0 + delay}       # trip start 08:00, arrives 10 min + delay later
        )
        rows.append(  # first ping of the trip (defines the trip start); later stop row is the nearest ping
            {"route_id": "r1", "trip_id": f"t{k}", "data_source": source, "stop_id": "s0",
             "timestamp_ist": "2026-12-03 08:00:00", "remaining_distance_km": 5.0, "actual_eta_min": 5.0}
        )
    routes = [{"route_id": "r1", "route_name": "R1",
               "stops": [{"stop_id": "s0", "stop_name": "A", "scheduled_offset_min": 5.0},
                         {"stop_id": "s1", "stop_name": "B", "scheduled_offset_min": 10.0}]}]
    return pd.DataFrame(rows), routes


def test_punctuality_needs_enough_trips_and_labels_simulated_data() -> None:
    from ml_eta.punctuality import build_punctuality_table, format_punctuality_message

    # 6 simulated trips, all 6 min late -> message, labelled as simulated
    df, routes = _punctuality_fixture(n_real=0, n_sim=6, delay=6.0)
    band = build_punctuality_table(df, routes)["routes"]["r1"]["stops"]["s1"]["bands"]["morning_peak"]
    assert band["enough_data"] and band["data_source"] == "simulated"
    assert band["median_delay_min"] == 6.0
    assert band["message"] == "usually about 6 min late at this time (based on simulated trips)"

    # only 3 trips -> no message
    df, routes = _punctuality_fixture(n_real=0, n_sim=3, delay=6.0)
    band = build_punctuality_table(df, routes)["routes"]["r1"]["stops"]["s1"]["bands"]["morning_peak"]
    assert not band["enough_data"] and band["message"] is None and band["trips"] == 3

    # 5 real trips -> real data only, no "simulated" label, even if simulated trips exist too
    df, routes = _punctuality_fixture(n_real=5, n_sim=4, delay=2.0)
    band = build_punctuality_table(df, routes)["routes"]["r1"]["stops"]["s1"]["bands"]["morning_peak"]
    assert band["data_source"] == "real" and band["message"] == "usually about 2 min late at this time"

    # wording for early / on time
    assert format_punctuality_message(-3.2, "real") == "usually about 3 min early at this time"
    assert format_punctuality_message(0.4, "real") == "usually on time at this time"


def test_punctuality_endpoint_and_schedule_message(monkeypatch) -> None:
    import ml_eta.api as api_module
    from ml_eta.punctuality import build_punctuality_table

    df, routes = _punctuality_fixture(n_real=0, n_sim=6, delay=6.0)
    table = build_punctuality_table(df, routes)
    real_stop = api_module.predictor.routes["route_yuvakshetra_1"]["stops"][1]["stop_id"]
    bands = table["routes"]["r1"]["stops"]["s1"]["bands"]
    table["routes"]["route_yuvakshetra_1"] = {"route_name": "x", "stops": {str(real_stop): {"stop_name": "x", "bands": bands}}}
    monkeypatch.setattr(api_module.predictor, "punctuality", table)

    ok = client.get("/routes/route_yuvakshetra_1/punctuality", params={"time": "08:30"})
    assert ok.status_code == 200
    body = ok.json()
    assert body["band"] == "morning_peak" and len(body["stops"]) >= 8
    with_msg = [s for s in body["stops"] if s["message"]]
    assert len(with_msg) == 1 and "simulated" in with_msg[0]["message"]
    assert all(s["message"] is None for s in body["stops"] if s["stop_id"] != real_stop)

    # a different time band has no data for that stop -> no message
    night = client.get("/routes/route_yuvakshetra_1/punctuality", params={"time": "23:00"}).json()
    assert night["band"] == "off_peak" and all(s["message"] is None for s in night["stops"])

    assert client.get("/routes/route_yuvakshetra_1/punctuality", params={"time": "25:99"}).status_code == 400
    assert client.get("/routes/nope/punctuality").status_code == 404

    # the schedule endpoint carries the message for the stop's scheduled time band
    sched = client.get("/routes/route_yuvakshetra_1/schedule").json()
    assert "punctuality_message" in sched["stops"][0]
