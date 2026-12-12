# Smart Bus Tracking & Route Management System — ML ETA & Live Tracking (Module 4)

Machine Learning Estimated Arrival Time (ETA) microservice, daily GPS log retraining pipeline, **Socket.IO** real-time location server, and **Leaflet + OpenStreetMap** live bus tracking dashboard for the Final-Year B.Sc. Computer Science Group Project (**Member 4 / Module 4**).

---

## Key Features

- **Machine Learning vs. Conventional ETA ([`ml_eta/train_eval.py`](ml_eta/train_eval.py)):**
  - Trains a Scikit-learn `RandomForestRegressor` using the 5 SRS features: `remaining_distance_km`, `current_speed_kmh`, `time_of_day_min`, `day_of_week`, and `historical_travel_duration_min`.
  - Benchmarks against both instantaneous Conventional ETA and SRS route-average speed (`conventional_avg_speed`) using MAE and RMSE across **Overall**, **Nearby (`<= 2.0 km`)**, **Distant (`> 2.0 km`)**, **Real-Only Leave-One-Route-Out**, and **Held-Out Real Trips Only**, plus computes distance-band `error_bands` and appends training history (`ml_eta/artifacts/metrics_history.json`).
- **Railway-Style Live Per-Stop ETAs, Uncertainty Ranges & Safety Fallbacks ([`ml_eta/eta_predictor.py`](ml_eta/eta_predictor.py)):**
  - Snaps live GPS `(lat, lon)` onto the recorded route polyline and computes remaining distance per stop.
  - Returns stop statuses (`departed` with `null` ETA/arrival per SRS §3.3, `approaching`, `upcoming`, `not_served`), ETA in minutes, human-friendly uncertainty text (`eta_text`, e.g., `"about 12 min (±3 min)"` / `"arriving now"`), `error_margin_min`, `eta_range_min`, per-stop `method_used`, expected clock time, schedule delay (`On Time` / `Early by X min` / `Delayed by X min`), and typical (`usually arrives`) time windows.
  - Automatically falls back to Conventional ETA when stationary (`< 2.0 km/h`), GPS accuracy is poor (`> 25 m` keeping last valid on-route position), or a route is unseen, and supports targeted diversions (`skipped_stop_ids`, `detour_extra_distance_km`, `detour_start_km`, `detour_polyline`).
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
| Chittur - Haji Mahal | `route_chittur_hajimahal` | 1 | 9 | 6.20 km | 20.5 km/h | 09:52 IST |
| Puthunagaram - Chittur | `route_puthunagaram_chittur` | 2 | 15 | 7.89 km | 22.4 km/h | 14:07 IST |
| Nemmara - Yuvakshetra (College) | `route_nemmara_college` | 1 | 25 | 55.94 km | 30.8 km/h | 07:14 IST |

**Dataset Size:** `15,168` real samples + `89,154` simulated samples (`104,322` total).

| Evaluation Split | Random Forest (MAE / RMSE) | Conventional (MAE / RMSE) |
|---|---|---|
| Held-Out Trips (Overall) | **1.49 / 2.33 min** | 13.30 / 36.87 min |
| Nearby Stops (`<= 2.0 km`) | **0.36 / 0.56 min** | 1.52 / 3.60 min |
| Distant Stops (`> 2.0 km`) | **1.79 / 2.60 min** | 16.42 / 41.42 min |
| Real-Only Leave-One-Route-Out | **2.88 / 6.16 min** | 12.86 / 51.32 min |
| Held-Out Real Trips Only | **2.26 / 3.46 min** | 7.69 / 32.06 min *(1.30 / 1.70 avg-spd)* |

---

## Project Structure

```text
bus tracking/
├── ml_eta/
│   ├── api.py              # FastAPI + Socket.IO ASGI server
│   ├── ui.html             # Leaflet + OpenStreetMap + Socket.IO web dashboard
│   ├── config.py           # Route configs, GPS/speed thresholds, SRS feature columns
│   ├── geo_utils.py        # Haversine distance, polyline snapping, GPS checks
│   ├── preprocess.py       # UTC->IST parser, daily stop merge, real/simulated builder
│   ├── train_eval.py       # Random Forest training, MAE/RMSE evaluation, bundle export
│   ├── eta_predictor.py    # Runtime ML/fallback predictor, delays, diversions
│   ├── retrain_daily.py    # One-step daily log ingestion + retrain summary
│   ├── show_stops.py       # Terminal stop timetable & live ETA preview CLI
│   ├── test_pipeline.py    # Automated unit, FastAPI, Leaflet, and Socket.IO test suite
│   ├── requirements.txt    # Python dependencies
│   ├── data/               # Processed CSVs and routes_metadata.json
│   └── artifacts/          # Saved eta_model_bundle.joblib, metrics_report.json, metrics_history.json
├── daily_gps_logs/         # Drop folder for new daily GPS Logger .txt files per route
├── .vscode/                # VS Code interpreter settings & F5 Run/Debug launch profiles
├── .gitignore
├── Member_4_ML_ETA_Progress_Report.docx
├── SRS_Smart_Bus_Tracking_System (1).pdf
└── Team_Member_Roles.pdf
```

---

## Setup & Running (Windows / VS Code)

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

Or in **VS Code**, open **Run and Debug (`Ctrl+Shift+D`)** and select **`ML: Start FastAPI ETA Server`**.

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
   This checks waypoints against existing stops, inserts any new stops (`> 150 m`), retrains the model, and saves updated artifacts. If the API server is running, call `POST /reload-model` to hot-reload without restarting.

### 5. Run Automated Tests
On a fresh clone, run `.\ml_eta\.venv\Scripts\python.exe -m ml_eta.preprocess` once to generate the local CSVs (`combined_samples.csv`, `real_samples.csv`, `simulated_samples.csv`), then run:
```powershell
.\ml_eta\.venv\Scripts\python.exe -m pytest ml_eta\test_pipeline.py -v
```
Expected result: **18 passed**.

---

## Team Integration Contract (Modules 1–4)

### REST Endpoints
- `GET /health` — Model readiness (`model_loaded`, `routes_loaded`, `selected_method`)
- `GET /routes` — Trained routes summary
- `GET /routes/{route_id}/schedule` — Scheduled & usual arrival window per stop
- `GET /routes/{route_id}/map` — Full route `polyline` and `stops` coordinates for Leaflet
- `POST /predict-eta` — Stateless per-stop ETA prediction (`route_id`, `lat`, `lon`, `speed_kmh` or `speed_ms`, `timestamp`, `accuracy_m`, optional `min_route_km`, `recent_speeds_kmh`, `skipped_stop_ids`, `detour_extra_distance_km`, `detour_start_km`, `detour_polyline`, `scheduled_departure_ist`, returning `eta_text`, `error_margin_min`, `eta_range_min`, `method_used` per stop)
- `POST /live/location` — Stateful live update endpoint (useful for Node.js/Express bridge); also emits `bus:eta_update` via Socket.IO
- `GET /live/buses` — List currently active live buses
- `GET /model-metrics` — MAE/RMSE evaluation report JSON (including `error_bands` & `real_trip_holdout`)
- `GET /accuracy-panel` — Admin accuracy panel data (SRS §3.6): per-route MAE/RMSE, `lower_error_method`, `selected_method`, `real_trip_holdout`, and retraining `trend` from `metrics_history.json`
- `POST /reload-model` — Reload updated model artifacts after `retrain_daily`

### Socket.IO Events (`/socket.io`)
- **Driver (`Module 2`):**
  - Emit `driver:start_trip` → `{ route_id, bus_id, scheduled_departure_ist, record_for_training }`
  - Emit `driver:location` (every 3–5s) → `{ route_id, bus_id, lat, lon, speed_kmh, accuracy_m, timestamp }`
  - Emit `driver:end_trip` → `{ route_id, bus_id, save_to_daily_logs }`
- **Passenger (`Module 3`):**
  - Emit `passenger:join` → `{ route_id }`
  - Listen `bus:eta_update` → receives live coordinates, `next_stop_name`, `next_stop_eta_min`, `overall_delay_status`, `method_used`, and full `stops` array to update the Leaflet marker and timetable.
  - Listen `bus:trip_status` → trip start/end status notifications.

---

## Testing Live Tracking Locally (Two Browser Tabs)
1. Start the server (`http://127.0.0.1:8000/`).
2. In **Tab 1**, select **Passenger Live Map (Socket.IO)** and choose a route.
3. In **Tab 2**, select **Driver Live GPS Share (Socket.IO)**, choose the same route, and click **Broadcast Test Trip Stream** (or click on the map / **Start Live Phone/Browser GPS**).
4. Watch Tab 1 move the bus marker on OpenStreetMap and refresh per-stop ML ETAs live.
