# Smart Bus Tracking — ML ETA Agent (Member 4 / Module 4)

Python + Scikit-learn Random Forest ETA engine built from real BasicAirData GPS Logger tracks (`Yuvakshetra 1`, `Chittur - haji mahal`, `Puthunagaram to chittur`, and `College` — Nemmara to Yuvakshetra), with a FastAPI + Socket.IO microservice for railway-style live arrivals, uncertainty bands (`about X min (±Y min)`), delays, diversion handling, admin accuracy trends, and typical ("usually comes at") stop timings.

## Setup & Training

Run from `c:\Users\LENOVO\Desktop\bus tracking`:

```powershell
# 1. Activate virtual environment
.\ml_eta\.venv\Scripts\Activate.ps1

# 2. Preprocess real GPS logs + labeled synthetic trips
python -m ml_eta.preprocess

# 3. Train Random Forest & evaluate against Conventional ETA
python -m ml_eta.train_eval

# 4. Run automated unit & FastAPI tests
pytest ml_eta\test_pipeline.py -v

# 5. Start the live ETA API server
uvicorn ml_eta.api:app --host 0.0.0.0 --port 8000 --reload
```

## API Endpoints

- `GET /` — Interactive **Leaflet + OpenStreetMap** Live Map + **Socket.IO** Driver/Passenger mode + GPS Log Replay dashboard.
- `GET /health` — Readiness check (`model_loaded`, `routes_loaded`, `selected_method`).
- `GET /routes` — List trained routes, lengths, and average speeds.
- `GET /routes/{route_id}/schedule?scheduled_departure_ist=08:00` — Scheduled & usual arrival window per stop.
- `GET /routes/{route_id}/map` — Full recorded route `polyline` and ordered `stops` for Leaflet + OpenStreetMap rendering.
- `POST /predict-eta` — Live per-stop ETA, uncertainty range (`eta_text`, `error_margin_min`, `eta_range_min`), expected arrival clock time, delay badge (`On Time` / `Delayed by X min` / `Early by X min`), usual time, stop status (`departed` with `null` ETA / `approaching` / `upcoming` / `not_served`), targeted diversion (`detour_start_km`), and safe fallback to Conventional ETA.
- `POST /live/location` — Compute live ETA and broadcast `bus:eta_update` via Socket.IO (also used as HTTP bridge from Node.js).
- `GET /live/buses` — List currently active live buses and their latest ETAs.
- `POST /reload-model` — Hot-reload trained model & stops after running `python -m ml_eta.retrain_daily`.
- `GET /model-metrics` — Overall, nearby (`<= 2 km`), distant (`> 2 km`), per-route, `real_trip_holdout`, `error_bands`, and Real-Data Leave-One-Route-Out MAE/RMSE report.
- `GET /accuracy-panel` — Admin accuracy panel feed (per-route MAE/RMSE comparison, `lower_error_method`, `selected_method`, and `trend` from `metrics_history.json`).

## Socket.IO Events (Modules 2 & 3 Real-Time Contract)

Socket.IO runs on the same server (`http://127.0.0.1:8000`, `/socket.io`):

- **Driver App (`driver:start_trip`, `driver:location`, `driver:end_trip`)**
  - Emit `driver:start_trip`: `{ route_id, bus_id, scheduled_departure_ist, record_for_training }`
  - Emit `driver:location` every 3–5s: `{ route_id, bus_id, lat, lon, speed_kmh (or speed_ms), accuracy_m, timestamp }`
  - Emit `driver:end_trip`: `{ route_id, bus_id, save_to_daily_logs }`
- **Passenger App (`passenger:join`, listens for `bus:eta_update`)**
  - Emit `passenger:join`: `{ route_id }`
  - Listen for `bus:eta_update`: receives live `{ bus_id, lat, lon, current_speed_kmh, next_stop_name, next_stop_eta_min, overall_delay_status, method_used, stops: [...] }` to update the Leaflet marker and stop ETAs in real time.

## Node.js Backend Integration (Member 1)

```javascript
async function fetchLiveStopETAs(busUpdate) {
  const response = await fetch("http://127.0.0.1:8000/predict-eta", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      route_id: busUpdate.routeId,
      lat: busUpdate.latitude,
      lon: busUpdate.longitude,
      speed_kmh: busUpdate.speedKmh, // or speed_ms from raw GPS
      timestamp: busUpdate.timestampIso,
      accuracy_m: busUpdate.accuracyMeters,
      skipped_stop_ids: busUpdate.diversionSkippedStopIds || [],
      detour_extra_distance_km: busUpdate.detourExtraKm || 0,
      detour_start_km: busUpdate.detourStartKm || null,
      scheduled_departure_ist: busUpdate.tripDepartureIst,
    }),
  });
  if (!response.ok) {
    throw new Error(`ML ETA service error: ${response.status}`);
  }
  return await response.json();
}
```
