"""Training and evaluation pipeline for the Smart Bus ETA ML agent."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from .config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    FEATURE_COLUMNS,
    NEARBY_STOP_THRESHOLD_KM,
    STATIONARY_SPEED_KMH,
)


def get_time_bucket(time_of_day_min: float) -> str:
    """Map minutes since midnight (IST) into coarse time-of-day buckets."""
    minute = float(time_of_day_min) % 1440.0
    if 420.0 <= minute < 630.0:
        return "morning_peak"
    if 630.0 <= minute < 960.0:
        return "midday"
    if 960.0 <= minute < 1200.0:
        return "evening_peak"
    return "off_peak"


def compute_historical_pace_lookup(train_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute historical travel pace (min/km) strictly from training data."""
    valid = train_df[
        (train_df["remaining_distance_km"] > 0.05) & (train_df["actual_eta_min"] > 0.0)
    ].copy()
    if valid.empty:
        return {
            "by_route_stop_bucket": {},
            "by_route_bucket": {},
            "by_route_stop": {},
            "by_route": {},
            "global_pace_min_per_km": 2.0,
        }

    valid["time_bucket"] = valid["time_of_day_min"].apply(get_time_bucket)

    def _agg_pace(group_cols: List[str]) -> Dict[Any, float]:
        grouped = valid.groupby(group_cols, observed=True)[
            ["actual_eta_min", "remaining_distance_km"]
        ].sum()
        result: Dict[Any, float] = {}
        for key, row in grouped.iterrows():
            dist = float(row["remaining_distance_km"])
            eta = float(row["actual_eta_min"])
            if dist > 0.0:
                pace = max(0.75, min(6.0, eta / dist))
                result[key] = round(pace, 6)
        return result

    total_dist = float(valid["remaining_distance_km"].sum())
    total_eta = float(valid["actual_eta_min"].sum())
    global_pace = max(0.75, min(6.0, total_eta / total_dist)) if total_dist > 0 else 2.0

    return {
        "by_route_stop_bucket": _agg_pace(["route_id", "stop_id", "time_bucket"]),
        "by_route_bucket": _agg_pace(["route_id", "time_bucket"]),
        "by_route_stop": _agg_pace(["route_id", "stop_id"]),
        "by_route": _agg_pace(["route_id"]),
        "global_pace_min_per_km": round(global_pace, 6),
    }


def lookup_historical_pace_min_per_km(
    pace_lookup: Dict[str, Any],
    route_id: str,
    stop_id: Optional[str],
    time_of_day_min: float,
    route_avg_speed_kmh: Optional[float] = None,
) -> float:
    """Resolve historical pace (min/km) with hierarchical fallbacks."""
    bucket = get_time_bucket(time_of_day_min)

    if stop_id is not None:
        key1 = (route_id, stop_id, bucket)
        if key1 in pace_lookup.get("by_route_stop_bucket", {}):
            return float(pace_lookup["by_route_stop_bucket"][key1])

    key2 = (route_id, bucket)
    if key2 in pace_lookup.get("by_route_bucket", {}):
        return float(pace_lookup["by_route_bucket"][key2])

    if stop_id is not None:
        key3 = (route_id, stop_id)
        if key3 in pace_lookup.get("by_route_stop", {}):
            return float(pace_lookup["by_route_stop"][key3])

    if route_id in pace_lookup.get("by_route", {}):
        return float(pace_lookup["by_route"][route_id])

    if route_avg_speed_kmh is not None and route_avg_speed_kmh > STATIONARY_SPEED_KMH:
        return 60.0 / float(route_avg_speed_kmh)

    return float(pace_lookup.get("global_pace_min_per_km", 2.0))


def build_feature_matrix(
    df: pd.DataFrame,
    pace_lookup: Dict[str, Any],
) -> pd.DataFrame:
    """Compute the 5 SRS features without leaking target labels."""
    hist_durations: List[float] = []
    for row in df.itertuples(index=False):
        pace = lookup_historical_pace_min_per_km(
            pace_lookup=pace_lookup,
            route_id=str(row.route_id),
            stop_id=str(row.stop_id),
            time_of_day_min=float(row.time_of_day_min),
            route_avg_speed_kmh=float(row.route_avg_speed_kmh),
        )
        hist_durations.append(float(row.remaining_distance_km) * pace)

    features = df[
        [
            "remaining_distance_km",
            "current_speed_kmh",
            "time_of_day_min",
            "day_of_week",
        ]
    ].copy()
    features["historical_travel_duration_min"] = hist_durations
    return features[FEATURE_COLUMNS]


def predict_conventional_eta_array(df: pd.DataFrame) -> np.ndarray:
    """Conventional ETA: (Remaining Distance / Average Speed) * 60 with stationary guard."""
    speeds = np.where(
        df["current_speed_kmh"].to_numpy(dtype=float) >= STATIONARY_SPEED_KMH,
        df["current_speed_kmh"].to_numpy(dtype=float),
        df["route_avg_speed_kmh"].to_numpy(dtype=float),
    )
    speeds = np.where(speeds > 0.5, speeds, 30.0)
    distances = np.maximum(0.0, df["remaining_distance_km"].to_numpy(dtype=float))
    return (distances / speeds) * 60.0


def predict_conventional_avg_speed_array(
    df: pd.DataFrame, avg_speed_kmh: Optional[float] = None
) -> np.ndarray:
    """SRS baseline: ETA = (remaining distance / ROUTE AVERAGE speed) * 60.

    Unlike predict_conventional_eta_array (instantaneous speed), this does not blow
    up when the bus is crawling. If avg_speed_kmh is given it is used for every row
    (e.g. the training-route average when evaluating a held-out trip).
    """
    if avg_speed_kmh is not None:
        speeds = np.full(len(df), float(avg_speed_kmh))
    else:
        speeds = df["route_avg_speed_kmh"].to_numpy(dtype=float)
    speeds = np.where(speeds > 0.5, speeds, 30.0)
    distances = np.maximum(0.0, df["remaining_distance_km"].to_numpy(dtype=float))
    return (distances / speeds) * 60.0


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Return sample count, MAE, and RMSE in minutes."""
    if len(y_true) == 0:
        return {"count": 0, "mae_min": 0.0, "rmse_min": 0.0}
    return {
        "count": int(len(y_true)),
        "mae_min": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse_min": round(float(root_mean_squared_error(y_true, y_pred)), 4),
    }


def evaluate_predictions(
    df: pd.DataFrame,
    rf_preds: np.ndarray,
    conv_preds: np.ndarray,
    conv_avg_preds: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compare Random Forest vs Conventional ETA overall, nearby, distant, and by route.

    If conv_avg_preds is given, the SRS route-average-speed baseline is reported too
    under the key "conventional_avg_speed" in every block.
    """
    y_true = df["actual_eta_min"].to_numpy(dtype=float)
    dists = df["remaining_distance_km"].to_numpy(dtype=float)
    nearby_mask = dists <= NEARBY_STOP_THRESHOLD_KM
    distant_mask = dists > NEARBY_STOP_THRESHOLD_KM

    report: Dict[str, Any] = {
        "overall": {
            "random_forest": compute_regression_metrics(y_true, rf_preds),
            "conventional": compute_regression_metrics(y_true, conv_preds),
        },
        "nearby_stops_le_2km": {
            "random_forest": compute_regression_metrics(y_true[nearby_mask], rf_preds[nearby_mask]),
            "conventional": compute_regression_metrics(y_true[nearby_mask], conv_preds[nearby_mask]),
        },
        "distant_stops_gt_2km": {
            "random_forest": compute_regression_metrics(y_true[distant_mask], rf_preds[distant_mask]),
            "conventional": compute_regression_metrics(y_true[distant_mask], conv_preds[distant_mask]),
        },
        "by_route": {},
    }

    for route_id, idx in df.groupby("route_id").groups.items():
        pos = df.index.get_indexer(idx)
        report["by_route"][str(route_id)] = {
            "random_forest": compute_regression_metrics(y_true[pos], rf_preds[pos]),
            "conventional": compute_regression_metrics(y_true[pos], conv_preds[pos]),
        }

    if conv_avg_preds is not None:
        report["overall"]["conventional_avg_speed"] = compute_regression_metrics(y_true, conv_avg_preds)
        report["nearby_stops_le_2km"]["conventional_avg_speed"] = compute_regression_metrics(
            y_true[nearby_mask], conv_avg_preds[nearby_mask]
        )
        report["distant_stops_gt_2km"]["conventional_avg_speed"] = compute_regression_metrics(
            y_true[distant_mask], conv_avg_preds[distant_mask]
        )
        for route_id, idx in df.groupby("route_id").groups.items():
            pos = df.index.get_indexer(idx)
            report["by_route"][str(route_id)]["conventional_avg_speed"] = compute_regression_metrics(
                y_true[pos], conv_avg_preds[pos]
            )

    return report


def split_trips_train_test(
    df: pd.DataFrame,
    test_fraction: float = 0.25,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split trips deterministically per route so no trip leaks across train/test."""
    train_trips: List[str] = []
    test_trips: List[str] = []

    for route_id, route_df in df.groupby("route_id", sort=True):
        # Keep real trips in test or train cleanly; put simulated trips across both.
        sim_trips = sorted(
            route_df[route_df["data_source"] == "simulated"]["trip_id"].unique().tolist()
        )
        real_trips = sorted(
            route_df[route_df["data_source"] == "real"]["trip_id"].unique().tolist()
        )
        # Include real trips in training so live route nuances are learned, and hold out a balanced set of simulated trips;
        # real-data generalization is additionally verified in Leave-One-Route-Out below.
        train_trips.extend(real_trips)
        n_test = max(1, int(math.floor(len(sim_trips) * test_fraction)))
        # Evenly space held-out trip indices so all time-of-day windows are tested.
        step = max(1, len(sim_trips) // n_test)
        held_out = set(sim_trips[::step][:n_test])
        for tid in sim_trips:
            if tid in held_out:
                test_trips.append(tid)
            else:
                train_trips.append(tid)

    train_df = df[df["trip_id"].isin(train_trips)].reset_index(drop=True)
    test_df = df[df["trip_id"].isin(test_trips)].reset_index(drop=True)
    return train_df, test_df


def run_leave_one_route_out_real(real_df: pd.DataFrame) -> Dict[str, Any]:
    """Evaluate unseen-route generalization using only the 3 real GPS logs."""
    folds: List[Dict[str, Any]] = []
    all_y_true: List[np.ndarray] = []
    all_rf_preds: List[np.ndarray] = []
    all_conv_preds: List[np.ndarray] = []

    for held_out_route in sorted(real_df["route_id"].unique().tolist()):
        train_split = real_df[real_df["route_id"] != held_out_route].reset_index(drop=True)
        test_split = real_df[real_df["route_id"] == held_out_route].reset_index(drop=True)

        pace_lookup = compute_historical_pace_lookup(train_split)
        X_train = build_feature_matrix(train_split, pace_lookup)
        y_train = train_split["actual_eta_min"].to_numpy(dtype=float)

        X_test = build_feature_matrix(test_split, pace_lookup)
        y_test = test_split["actual_eta_min"].to_numpy(dtype=float)

        model = RandomForestRegressor(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=4,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        rf_preds = np.maximum(0.0, model.predict(X_test))
        conv_preds = predict_conventional_eta_array(test_split)

        all_y_true.append(y_test)
        all_rf_preds.append(rf_preds)
        all_conv_preds.append(conv_preds)

        folds.append(
            {
                "held_out_route": held_out_route,
                "random_forest": compute_regression_metrics(y_test, rf_preds),
                "conventional": compute_regression_metrics(y_test, conv_preds),
            }
        )

    y_concat = np.concatenate(all_y_true)
    rf_concat = np.concatenate(all_rf_preds)
    conv_concat = np.concatenate(all_conv_preds)

    return {
        "overall": {
            "random_forest": compute_regression_metrics(y_concat, rf_concat),
            "conventional": compute_regression_metrics(y_concat, conv_concat),
        },
        "folds": folds,
    }


def run_leave_one_real_trip_out(combined_df: pd.DataFrame) -> Dict[str, Any]:
    """Hold out one REAL trip at a time and train on everything else.

    Only non-primary real trips are held out (trip ids not ending in "_real_01"),
    because every simulated trip is derived from the primary real trip of its route;
    holding that one out would leak it back through the simulated data.
    """
    real_ids = sorted(
        t for t in combined_df.loc[combined_df["data_source"] == "real", "trip_id"].unique()
        if not str(t).endswith("_real_01")
    )
    folds: List[Dict[str, Any]] = []
    ys: List[np.ndarray] = []
    rfs: List[np.ndarray] = []
    convs: List[np.ndarray] = []
    avgs: List[np.ndarray] = []
    rows: List[pd.DataFrame] = []

    for trip_id in real_ids:
        test_df = combined_df[combined_df["trip_id"] == trip_id].reset_index(drop=True)
        train_df = combined_df[combined_df["trip_id"] != trip_id].reset_index(drop=True)
        route_id = str(test_df["route_id"].iloc[0])
        train_route_avg = float(
            train_df.loc[train_df["route_id"] == route_id, "route_avg_speed_kmh"].mean()
        )

        pace_lookup = compute_historical_pace_lookup(train_df)
        model = RandomForestRegressor(
            n_estimators=150, max_depth=16, min_samples_leaf=3, random_state=42, n_jobs=-1
        )
        model.fit(build_feature_matrix(train_df, pace_lookup), train_df["actual_eta_min"].to_numpy(dtype=float))

        y = test_df["actual_eta_min"].to_numpy(dtype=float)
        rf_p = np.maximum(0.0, model.predict(build_feature_matrix(test_df, pace_lookup)))
        conv_p = predict_conventional_eta_array(test_df)
        avg_p = predict_conventional_avg_speed_array(test_df, avg_speed_kmh=train_route_avg)

        ys.append(y); rfs.append(rf_p); convs.append(conv_p); avgs.append(avg_p)
        rows.append(
            pd.DataFrame(
                {
                    "remaining_distance_km": test_df["remaining_distance_km"].to_numpy(dtype=float),
                    "y": y,
                    "random_forest": rf_p,
                    "conventional": conv_p,
                }
            )
        )
        folds.append(
            {
                "held_out_trip": str(trip_id),
                "route_id": route_id,
                "random_forest": compute_regression_metrics(y, rf_p),
                "conventional": compute_regression_metrics(y, conv_p),
                "conventional_avg_speed": compute_regression_metrics(y, avg_p),
            }
        )

    if not folds:
        return {"overall": None, "folds": []}
    y_all = np.concatenate(ys)
    return {
        "overall": {
            "random_forest": compute_regression_metrics(y_all, np.concatenate(rfs)),
            "conventional": compute_regression_metrics(y_all, np.concatenate(convs)),
            "conventional_avg_speed": compute_regression_metrics(y_all, np.concatenate(avgs)),
        },
        "folds": folds,
        "_rows": pd.concat(rows, ignore_index=True),  # internal: removed before saving the report
    }


# --------------------------------------------------------------------------- #
# Error range per remaining-distance band (SRS 3.3) and metrics history (SRS 3.6)
# --------------------------------------------------------------------------- #
ERROR_BAND_EDGES_KM: List[Optional[float]] = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, None]
MIN_ROWS_PER_BAND = 30
ERROR_BANDS_NOTE = (
    "Error margin = MAE (minutes) of the method for the same remaining-distance band on held-out "
    "trips. Where both held-out simulated and held-out real trips have enough rows, the larger MAE "
    "is used, so the range is not too narrow."
)
METRICS_HISTORY_FILE = "metrics_history.json"
MAX_HISTORY_ENTRIES = 200
IST = timezone(timedelta(hours=5, minutes=30))


def _band_stats(rows: Optional[pd.DataFrame], method: str, lo: float, hi: Optional[float]) -> Dict[str, Any]:
    if rows is None or len(rows) == 0:
        return {"n": 0, "mae_min": None}
    mask = rows["remaining_distance_km"] >= lo
    if hi is not None:
        mask &= rows["remaining_distance_km"] < hi
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "mae_min": None}
    err = (rows.loc[mask, "y"] - rows.loc[mask, method]).abs()
    return {"n": n, "mae_min": round(float(err.mean()), 3)}


def compute_error_bands(sim_rows: pd.DataFrame, real_rows: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """MAE per remaining-distance band for each runtime method (random_forest, conventional).

    Both frames need the columns: remaining_distance_km, y (actual ETA), random_forest, conventional.
    margin_min is None for a band without enough rows (the ETA is then shown without a range).
    """
    methods: Dict[str, List[Dict[str, Any]]] = {}
    for method in ("random_forest", "conventional"):
        bands: List[Dict[str, Any]] = []
        for lo, hi in zip(ERROR_BAND_EDGES_KM[:-1], ERROR_BAND_EDGES_KM[1:]):
            sim = _band_stats(sim_rows, method, float(lo), hi)
            real = _band_stats(real_rows, method, float(lo), hi)
            usable = [
                s["mae_min"] for s in (sim, real)
                if s["n"] >= MIN_ROWS_PER_BAND and s["mae_min"] is not None
            ]
            bands.append(
                {
                    "min_km": float(lo),
                    "max_km": hi,
                    "margin_min": round(max(usable), 2) if usable else None,
                    "simulated": sim,
                    "real": real,
                }
            )
        methods[method] = bands
    return {"note": ERROR_BANDS_NOTE, "min_rows_per_band": MIN_ROWS_PER_BAND, "methods": methods}


def update_metrics_history(report: Dict[str, Any], artifacts_dir: Path) -> Dict[str, Any]:
    """Append this training run's accuracy to artifacts/metrics_history.json (for the trend)."""
    path = artifacts_dir / METRICS_HISTORY_FILE
    history: List[Dict[str, Any]] = []
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                history = loaded
        except (json.JSONDecodeError, OSError):
            history = []

    methods = ("random_forest", "conventional", "conventional_avg_speed")

    def pick(block: Dict[str, Any]) -> Dict[str, Any]:
        return {m: {"mae_min": block[m]["mae_min"], "rmse_min": block[m]["rmse_min"]} for m in methods if m in block}

    held = report["held_out_trip_evaluation"]
    real_hold = (report.get("real_trip_holdout") or {}).get("overall")
    entry = {
        "trained_at": datetime.now(IST).isoformat(timespec="seconds"),
        "selected_method": report["selected_method"],
        "dataset": {k: report["dataset_summary"][k] for k in ("total_samples", "real_samples", "simulated_samples")},
        "overall": pick(held["overall"]),
        "by_route": {rid: pick(block) for rid, block in held["by_route"].items()},
        "real_trip_holdout": pick(real_hold) if real_hold else None,
    }
    history.append(entry)
    path.write_text(json.dumps(history[-MAX_HISTORY_ENTRIES:], indent=2), encoding="utf-8")
    return entry


def train_and_evaluate(
    data_dir: Path = DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Dict[str, Any]:
    """Train Random Forest ETA model, evaluate against Conventional ETA, and save artifacts."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    combined_path = data_dir / "combined_samples.csv"
    real_path = data_dir / "real_samples.csv"

    combined_df = pd.read_csv(combined_path)
    real_df = pd.read_csv(real_path)

    # 1. Held-out multi-trip evaluation on combined dataset (grouped by trip_id)
    train_df, test_df = split_trips_train_test(combined_df, test_fraction=0.25)
    eval_pace_lookup = compute_historical_pace_lookup(train_df)
    X_train = build_feature_matrix(train_df, eval_pace_lookup)
    y_train = train_df["actual_eta_min"].to_numpy(dtype=float)

    X_test = build_feature_matrix(test_df, eval_pace_lookup)
    eval_rf = RandomForestRegressor(
        n_estimators=80,
        max_depth=14,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    eval_rf.fit(X_train, y_train)
    rf_test_preds = np.maximum(0.0, eval_rf.predict(X_test))
    conv_test_preds = predict_conventional_eta_array(test_df)
    conv_avg_test_preds = predict_conventional_avg_speed_array(test_df)

    held_out_eval = evaluate_predictions(
        test_df, rf_test_preds, conv_test_preds, conv_avg_preds=conv_avg_test_preds
    )
    rf_mae = held_out_eval["overall"]["random_forest"]["mae_min"]
    conv_mae = held_out_eval["overall"]["conventional"]["mae_min"]
    conv_avg_mae = held_out_eval["overall"]["conventional_avg_speed"]["mae_min"]
    selected_method = "random_forest" if rf_mae <= conv_mae else "conventional"
    # Informational: what the SRS rule would pick against the fair (avg-speed) baseline.
    # To make the system follow it, use: min(conv_mae, conv_avg_mae) in the line above.
    selected_vs_avg_baseline = "random_forest" if rf_mae <= conv_avg_mae else "conventional"

    # 2. Real-data Leave-One-Route-Out evaluation (SRS unseen-route benchmark)
    real_loro_eval = run_leave_one_route_out_real(real_df)

    # 2b. Hold out REAL trips (honest test; the main held-out set above is simulated only)
    real_trip_eval = run_leave_one_real_trip_out(combined_df)
    real_rows = real_trip_eval.pop("_rows", None)
    sim_rows = pd.DataFrame(
        {
            "remaining_distance_km": test_df["remaining_distance_km"].to_numpy(dtype=float),
            "y": test_df["actual_eta_min"].to_numpy(dtype=float),
            "random_forest": rf_test_preds,
            "conventional": conv_test_preds,
        }
    )
    error_bands = compute_error_bands(sim_rows, real_rows)

    # 3. Fit final production bundle on full combined dataset
    full_pace_lookup = compute_historical_pace_lookup(combined_df)
    X_full = build_feature_matrix(combined_df, full_pace_lookup)
    y_full = combined_df["actual_eta_min"].to_numpy(dtype=float)

    final_rf = RandomForestRegressor(
        n_estimators=80,
        max_depth=14,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    final_rf.fit(X_full, y_full)

    feature_importances = {
        col: round(float(imp), 4)
        for col, imp in zip(FEATURE_COLUMNS, final_rf.feature_importances_)
    }

    route_avg_speeds = (
        combined_df.groupby("route_id")["route_avg_speed_kmh"]
        .mean()
        .round(2)
        .to_dict()
    )

    metrics_report: Dict[str, Any] = {
        "selected_method": selected_method,
        "selected_method_vs_avg_speed_baseline": selected_vs_avg_baseline,
        "held_out_set_note": "Held-out trips are SIMULATED only; see real_trip_holdout for real data.",
        "dataset_summary": {
            "total_samples": int(len(combined_df)),
            "real_samples": int((combined_df["data_source"] == "real").sum()),
            "simulated_samples": int((combined_df["data_source"] == "simulated").sum()),
            "train_samples": int(len(train_df)),
            "test_samples": int(len(test_df)),
            "train_trips": int(train_df["trip_id"].nunique()),
            "test_trips": int(test_df["trip_id"].nunique()),
        },
        "held_out_trip_evaluation": held_out_eval,
        "real_only_leave_one_route_out": real_loro_eval,
        "real_trip_holdout": real_trip_eval,
        "error_bands": error_bands,
        "feature_importances": feature_importances,
    }

    bundle = {
        "model": final_rf,
        "feature_columns": FEATURE_COLUMNS,
        "selected_method": selected_method,
        "pace_lookup": full_pace_lookup,
        "route_avg_speeds": {str(k): float(v) for k, v in route_avg_speeds.items()},
        "metrics_summary": metrics_report,
        "error_bands": error_bands["methods"],
        "error_bands_note": error_bands["note"],
    }

    joblib.dump(bundle, artifacts_dir / "eta_model_bundle.joblib", compress=6)
    with (artifacts_dir / "metrics_report.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics_report, fh, indent=2)
    update_metrics_history(metrics_report, artifacts_dir)

    return metrics_report


if __name__ == "__main__":
    report = train_and_evaluate()
    print(json.dumps(report, indent=2))
