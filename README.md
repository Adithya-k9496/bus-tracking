# Smart Bus Tracking & Route Management System — ML ETA & Live Tracking (Module 4)

Machine Learning Estimated Arrival Time (ETA) microservice, daily GPS log retraining pipeline, **Socket.IO** real-time location server, and **Leaflet + OpenStreetMap** live bus tracking dashboard for the Final-Year B.Sc. Computer Science Group Project (**Member 4 / Module 4**).

---

## Key Features

- **Machine Learning vs. Conventional ETA ([`ml_eta/train_eval.py`](ml_eta/train_eval.py)):**
  - Trains a Scikit-learn `RandomForestRegressor` using the 5 SRS features: `remaining_distance_km`, `current_speed_kmh`, `time_of_day_min`, `day_of_week`, and `historical_travel_duration_min`.
  - Benchmarks against two conventional baselines using MAE and RMSE: the formula with the bus's **current speed**, and the SRS formula `(Remaining Distance ÷ Average Speed) × 60` with the **route-average speed**. Splits: **Overall**, **Nearby (`<= 2.0 km`)**, **Distant (`> 2.0 km`)**, **Real-Only Leave-One-Route-Out**, and a **Held-Out Real Trips** split.
- **Railway-Style Live Per-Stop ETAs & Safety Fallbacks ([`ml_eta/eta_predictor.py`](ml_eta/eta_predictor.py)):**
  - Snaps live GPS `(lat, lon)` onto the recorded route polyline and computes remaining distance per stop.
  - Returns stop statuses (`departed`, `approaching`, `upcoming`, `not_served`), ETA in minutes, expected clock time, schedule delay (`On Time` / `Early by X min` / `Delayed by X min`), and typical (`usually arrives`) time windows. Departed stops return `null` ETA values (SRS 3.3).
  - Automatically falls back to Conventional ETA when stationary (`< 2.0 km/h`), GPS accuracy is poor (`> 25 m` or `> 0.35 km` off-route), or a route is unseen. Poor accuracy alone keeps the last valid on-route position.
  - Supports temporary route diversions (`skipped_stop_ids`, `detour_extra_distance_km`, `detour_start_km`, `detour_polyline`).
- **Method Label & ETA Error Range (SRS 3.3):**
  - Every ETA carries `method_used` (`random_forest` or `conventional`), `error_margin_min`, `eta_range_min` and a ready-made `eta_text`, for example `"about 12 min (±3 min)"`.
  - The margin is the MAE of the method that produced the ETA for stops at a similar remaining distance (bands `0–1`, `1–2`, `2–5`, `5–10`, `10–20`, `20+` km), using the larger of the simulated and real held-out error. With too little data the text reads `"about N min (estimate)"`.
- **Admin Accuracy Panel Data (SRS 3.6):** `GET /accuracy-panel` returns MAE/RMSE of both methods per route, the selected method, the real-trip hold-out result and a trend over time (one point per retraining, stored in `ml_eta/artifacts/metrics_history.json`).
- **Late, Duplicate & Future Points + Trip Import (SRS 3.7.3):** live endpoints ignore duplicates, keep late points for history and training without moving the live bus backwards, and reject timestamps more than 2 minutes in the future. `POST /trips/import` saves a stored driver trip for the next retraining.
- **Punctuality History (SRS 3.9, enhancement) ([`ml_eta/punctuality.py`](ml_eta/punctuality.py)):** typical delay per stop and time band, shown only with at least 5 trips; results that use simulated trips are labelled.
- **Live Socket.IO + Leaflet / OpenStreetMap Dashboard ([`ml_eta/api.py`](ml_eta/api.py), [`ml_eta/ui.html`](ml_eta/ui.html)):**
  - Streams live driver GPS coordinates over Socket.IO and updates passenger maps and stop ETAs in real time with **no external map API keys** required.
  - Includes 3 interactive browser modes at `http://127.0.0.1:8000/`: **GPS Log Replay**, **Passenger Live Map (Socket.IO)**, and **Driver Live GPS Share (Socket.IO)**.
- **Incremental Daily GPS Retraining ([`ml_eta/preprocess.py`](ml_eta/preprocess.py), [`ml_eta/retrain_daily.py`](ml_eta/retrain_daily.py)):**
  - Converts BasicAirData GPS Logger `.txt` exports from UTC to IST (`+05:30`), merges any new waypoints (`> 150 m` from existing stops), combines real trips with clearly labelled simulated trips, and retrains the model bundle in one command.

---

## Trained Routes & Latest Benchmark

| Route | Route ID | Real Trips | Stops | Distance | Avg Speed | Default Departure |
|---|---|---:|---:|---:|---:|---:|
| Anicode - Yuvakshetra | `route_yuvakshetra_1` | 2 | 12 | 31.64 km | 34.7 km/h | 08:07 IST |
| Nemmara - Yuvakshetra (College) | `route_nemmara_college` | 2 | 26 | 55.94 km | 30.8 km/h | 07:14 IST |
| Yuvakshetra - Nemmara (Evening) | `route_yuvakshetra_nemmara_evng` | 1 | 25 | 55.05 km | 28.6 km/h | 15:36 IST |

**Dataset Size:** `21,574` real samples + `122,444` simulated samples (`144,018` total; `47` training trips / `12` held-out trips). About 85% of the rows are simulated, and every simulated trip is a time-of-day / weekday rescaled copy of a real trip.

| Evaluation Split (MAE / RMSE, min) | Random Forest | Conventional (current speed) | Conventional (route-avg speed, SRS formula) |
|---|---|---|---|
| Held-Out Trips (Overall, **simulated**) | **2.99 / 5.48** | 21.40 / 58.07 | 3.67 / 6.24 |
| Nearby Stops (`<= 2.0 km`) | **0.39 / 0.64** | 1.49 / 3.52 | 0.70 / 1.39 |
| Distant Stops (`> 2.0 km`) | **3.39 / 5.88** | 24.45 / 62.34 | 4.13 / 6.68 |
| Real-Only Leave-One-Route-Out | **1.75 / 2.50** | 22.81 / 72.95 | not computed |
| Held-Out **Real** Trips (2 trips, 7,199 samples) | 1.91 / 3.19 | 22.19 / 67.94 | **1.54 / 2.12** |

**How to read these results**
- The held-out trips in the first three rows are simulated. Only the last row uses real trips.
- Against the route-average formula (the SRS wording), the Random Forest wins on simulated trips (`2.99` vs `3.67` MAE) and slightly trails on the two real held-out trips (`1.91` vs `1.54` MAE). More real trips per route (3 to 5 each) will sharpen this comparison; re-run `python -m ml_eta.retrain_daily` after adding them.
- `historical_travel_duration_min` carries ~96% (`95.68%`) of the Random Forest's feature importance.

**ETA error margin shown to passengers (MAE by remaining distance):**

| Remaining distance | Random Forest | Conventional |
|---|---|---|
| 0 – 1 km | ±0.32 min | ±0.83 min |
| 1 – 2 km | ±0.55 min | ±2.75 min |
| 2 – 5 km | ±0.90 min | ±5.05 min |
| 5 – 10 km | ±1.73 min | ±10.13 min |
| 10 – 20 km | ±3.55 min | ±27.81 min |
| 20 km and more | ±5.99 min | ±51.69 min |

---

## Project Structure

```text
bus-tracking/
├── ml_eta/
│   ├── api.py              # FastAPI + Socket.IO ASGI server
│   ├── ui.html             # Leaflet + OpenStreetMap + Socket.IO web dashboard
│   ├── config.py           # Route configs, GPS/speed thresholds, SRS feature columns
│   ├── geo_utils.py        # Haversine distance, polyline snapping, GPS checks
│   ├── preprocess.py       # UTC->IST parser, daily stop merge, real/simulated builder, punctuality table
│   ├── train_eval.py       # Random Forest training, MAE/RMSE evaluation, error-range bands, bundle export
│   ├── eta_predictor.py    # Runtime ML/fallback predictor, delays, diversions, error range
│   ├── punctuality.py      # Typical delay per stop and time band (SRS 3.9)
│   ├── retrain_daily.py    # One-step daily log ingestion + retrain summary
│   ├── show_stops.py       # Terminal stop timetable & live ETA preview CLI
│   ├── test_pipeline.py    # Automated unit, FastAPI, Leaflet, Socket.IO, error-range, late-point and punctuality tests
│   ├── requirements.txt    # Python dependencies
│   ├── data/               # Processed CSVs, routes_metadata.json, punctuality.json
│   └── artifacts/          # eta_model_bundle.joblib, metrics_report.json, metrics_history.json
├── daily_gps_logs/         # Drop folder for new daily GPS Logger .txt files per route
├── .vscode/                # VS Code interpreter settings & F5 Run/Debug launch profiles
├── .gitignore
├── README.md
├── Member_4_ML_ETA_Progress_Report.docx
├── Team_Integration_Guide.docx
├── SRS_Smart_Bus_Tracking_System.pdf
└── Team_Member_Roles.pdf
```

---

## Setup & Running (Windows / VS Code)

### 0. Clone the Repository
```powershell
git clone https://github.com/Adithya-k9496/bus-tracking.git
cd bus-tracking
```

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv ml_eta\.venv
.\ml_eta\.venv\Scripts\Activate.ps1
pip install -r ml_eta\requirements.txt
```

### 2. Start the Live Map, Socket.IO & ETA API Server
```powershell
.\ml_eta\.venv\Scripts\python.exe -m uvicorn ml_eta.api:app --host 127.0.0.1 --port 8000 --reload
```
- Live UI Dashboard (Leaflet + OpenStreetMap + Socket.IO): **http://127.0.0.1:8000/**
- Interactive Swagger API Docs: **http://127.0.0.1:8000/docs**
- To let teammates or a phone on the same network connect, use `--host 0.0.0.0` instead of `127.0.0.1`.

Start with `ml_eta.api:app` (not `fastapi_app`), otherwise Socket.IO is switched off. Or in **VS Code**, open **Run and Debug (`Ctrl+Shift+D`)** and select **`ML: Start FastAPI ETA Server`**.

### 3. Preview Stop ETAs in Terminal
```powershell
.\ml_eta\.venv\Scripts\python.exe -m ml_eta.show_stops
```

### 4. Daily Update & Retraining (New GPS Logger `.txt` Trips)
1. Place any new BasicAirData `.txt` export inside `daily_gps_logs/<route_id>/`.
2. Run:
   ```powershell
   .\ml_eta\.venv\Scripts\python.exe -m ml_eta.retrain_daily
   ```
   This checks waypoints against existing stops, inserts any new stops (`> 150 m`), retrains the model, rebuilds the ETA error ranges and the punctuality table, appends a point to the accuracy history, and saves updated artifacts. If the API server is running, call `POST /reload-model` to hot-reload without restarting.

### 5. Run Automated Tests
On a fresh clone, run `.\ml_eta\.venv\Scripts\python.exe -m ml_eta.retrain_daily` once to generate the local CSVs, model and history files, then run:
```powershell
.\ml_eta\.venv\Scripts\python.exe -m pytest ml_eta\test_pipeline.py -v
```
Expected result: **22 passed**.

---

## Team Integration Contract (Modules 1–4)

### REST Endpoints
- `GET /health` — Model readiness (`model_loaded`, `routes_loaded`, `selected_method`)
- `GET /routes` — Trained routes summary
- `GET /routes/{route_id}/schedule` — Scheduled & usual arrival window per stop, plus `punctuality_message`
- `GET /routes/{route_id}/map` — Full route `polyline` and `stops` coordinates for Leaflet
- `GET /routes/{route_id}/punctuality?time=HH:MM` — Punctuality message per stop for that time band (default: now)
- `POST /predict-eta` — Stateless per-stop ETA prediction (`route_id`, `lat`, `lon`, `speed_kmh` or `speed_ms`, `timestamp`, `accuracy_m`, optional `min_route_km`, `recent_speeds_kmh`, `skipped_stop_ids`, `detour_extra_distance_km`, `detour_start_km`, `detour_polyline`, `scheduled_departure_ist`). Each stop in the reply has `method_used`, `error_margin_min`, `eta_range_min` and `eta_text`.
- `POST /live/location` — Stateful live update endpoint (useful for Node.js/Express bridge); adds `trip_id` and `sequence`; also emits `bus:eta_update` via Socket.IO for accepted points only; replies with `update_status`
- `GET /live/buses` — List currently active live buses
- `POST /trips/import` — Import a stored driver trip for training (see below)
- `GET /model-metrics` — MAE/RMSE evaluation report JSON
- `GET /accuracy-panel` — Per-route MAE/RMSE of both methods, selected method and trend for the admin panel
- `POST /reload-model` — Reload updated model artifacts after `retrain_daily`

### Socket.IO Events (`/socket.io`)
- **Driver (`Module 2`):**
  - Emit `driver:start_trip` → `{ route_id, bus_id, scheduled_departure_ist, record_for_training }`
  - Emit `driver:location` (every 3–5s; saved offline points are sent later, newest first) → `{ route_id, bus_id, lat, lon, speed_kmh, accuracy_m, timestamp, trip_id, sequence }`. The reply is `{ ok, update_status, eta }`.
  - Emit `driver:end_trip` → `{ route_id, bus_id, save_to_daily_logs }`
- **Passenger (`Module 3`):**
  - Emit `passenger:join` → `{ route_id }`
  - Listen `bus:eta_update` → receives live coordinates, `next_stop_name`, `next_stop_eta_min`, `next_stop_eta_text`, `overall_delay_status`, `method_used`, and full `stops` array (each with `eta_text`) to update the Leaflet marker and timetable.
  - Listen `bus:trip_status` → trip start/end status notifications.

### Late, Duplicate & Future Points (SRS 3.7.3)

| `update_status` | Meaning | Server action |
|---|---|---|
| `accepted` | Newest point for the bus | Updates the live position and broadcasts `bus:eta_update` |
| `duplicate` | Same `trip_id` + `sequence` (or same timestamp) already received | Ignored |
| `late_stored` | Older than the current live point | Not broadcast, the live bus does not move back; kept for training when `record_for_training` is true |
| HTTP 400 / `driver:error` | Timestamp more than 2 minutes in the future, or invalid data | Rejected |

Replay and test tools send `allow_backward: true` to skip the duplicate and late rules.

### Importing Stored Trips: `POST /trips/import`
```json
{
  "route_id": "route_yuvakshetra_1",
  "trip_id": "trip-2026-12-11-bus7",
  "bus_id": "bus7",
  "source": "driver",
  "points": [
    { "lat": 10.7152, "lon": 76.6851, "timestamp": "2026-12-11T08:07:05+05:30",
      "speed_kmh": 34.0, "accuracy_m": 6.0, "sequence": 0 }
  ]
}
```
Invalid GPS, future-dated points and duplicates are dropped and counted in the reply. Importing the same `trip_id` again merges new points into the same log in `daily_gps_logs/<route_id>/`, and the trip is used the next time `retrain_daily` runs (at least 10 valid points are needed). `source` must be `driver`; passenger estimates are refused with HTTP 400.

### Punctuality History (SRS 3.9)
`GET /routes/{route_id}/punctuality` gives a message such as `"usually about 6 min late at this time"` for each stop and time band (`morning_peak`, `midday`, `evening_peak`, `off_peak`). `message` is `null` when fewer than 5 trips exist. Messages built from simulated trips end with `"(based on simulated trips)"`. Currently 101 of 252 stop/time-band combinations have enough trips, none of them from real trips alone.

---

## Testing Live Tracking Locally (Two Browser Tabs)
1. Start the server (`http://127.0.0.1:8000/`).
2. In **Tab 1**, select **Passenger Live Map (Socket.IO)** and choose a route.
3. In **Tab 2**, select **Driver Live GPS Share (Socket.IO)**, choose the same route, and click **Broadcast Test Trip Stream** (or click on the map / **Start Live Phone/Browser GPS**).
4. Watch Tab 1 move the bus marker on OpenStreetMap and refresh per-stop ML ETAs live, now with the `±` error range.

---

## Known Limitations
- **Small real dataset:** 5 real trips across 3 routes (2 Yuvakshetra-bound morning routes + 1 Yuvakshetra-to-Nemmara evening return route); about 85% of training rows are simulated, so more real trips will strengthen evaluation.
- **GPS gap notes:** `20261210-071455 - College.txt` has 14 recording gaps (35.5 min, 33% of the trip) and 12 of its 25 pins were stamped when the signal returned; `20261215-153619 - Evng.txt` has a 32.2 min GPS dropout between the pinned `Yuvakshetra` start (`15:36 IST`) and `Kadamkode` (`16:11 IST`), plus 8 mid-route gaps (1–11 min). Re-recording continuous tracks is recommended.
- **Punctuality messages** currently come from simulated or mixed trips and are labelled as such.
- **Security:** the live endpoints (`/live/location`, `/trips/import`, `/reload-model`) have no authentication. Member 1's backend should be the only caller, and a shared API key should be added before deployment.
- **Live state** is kept in memory in a single server process.
