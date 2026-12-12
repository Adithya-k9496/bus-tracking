"""One-step daily update script: ingest new GPS logs, re-evaluate, and save the ML bundle."""

from __future__ import annotations

from .preprocess import run_preprocessing
from .show_stops import format_static_stops_table
from .train_eval import train_and_evaluate
from .config import DATA_DIR
import json


def main() -> None:
    print("=" * 68)
    print("  SMART BUS TRACKING — DAILY ML ETA UPDATE & EVALUATION")
    print("=" * 68)

    prep = run_preprocessing()
    print(f"\n[1/2] GPS Preprocessing Complete")
    print(f"      Real Rows: {prep['real_rows']:,} | Simulated Rows: {prep['simulated_rows']:,}")
    print(
        f"      Punctuality history: {prep['punctuality_bands_with_enough_data']} of "
        f"{prep['punctuality_bands_total']} stop/time-band combinations have enough trips"
    )
    print("\n      Route Summary:")
    print(f"      {'Route':<26} {'Trips':>6} {'Stops':>6} {'Dist(km)':>9} {'Avg Spd':>9}")
    print("      " + "-" * 60)
    for r in prep["routes"]:
        print(
            f"      {r['route_name']:<26} "
            f"{r['real_trips']:>6} "
            f"{r['stops']:>6} "
            f"{r['distance_km']:>9.2f} "
            f"{r['avg_speed_kmh']:>7.1f} km/h"
        )

    metrics = train_and_evaluate()
    ho = metrics["held_out_trip_evaluation"]
    loro = metrics["real_only_leave_one_route_out"]["overall"]

    print(f"\n[2/2] Model Training & Evaluation Complete")
    print(f"      Selected Engine : {metrics['selected_method'].upper()}")
    print("\n      Benchmark Comparison (MAE / RMSE in minutes):")
    print(f"      {'Split':<30} {'Random Forest':>16} {'Conventional':>16}")
    print("      " + "-" * 64)
    for label, block in [
        ("Held-Out Trips (Overall)", ho["overall"]),
        ("Nearby Stops (<= 2.0 km)", ho["nearby_stops_le_2km"]),
        ("Distant Stops (> 2.0 km)", ho["distant_stops_gt_2km"]),
        ("Real-Only Leave-One-Route-Out", loro),
    ]:
        rf_str = f"{block['random_forest']['mae_min']:.2f} / {block['random_forest']['rmse_min']:.2f}"
        cv_str = f"{block['conventional']['mae_min']:.2f} / {block['conventional']['rmse_min']:.2f}"
        print(f"      {label:<30} {rf_str:>16} {cv_str:>16}")

    ca = ho["overall"].get("conventional_avg_speed")
    if ca:
        print(f"\n      Conventional (route-avg speed, SRS wording), held-out simulated: "
              f"{ca['mae_min']:.2f} / {ca['rmse_min']:.2f}")
    rt = metrics.get("real_trip_holdout", {}).get("overall")
    if rt:
        print("      Held-out REAL trips (MAE / RMSE):")
        for name in ("random_forest", "conventional", "conventional_avg_speed"):
            print(f"        {name:<24} {rt[name]['mae_min']:.2f} / {rt[name]['rmse_min']:.2f}")
    print(f"      Method the SRS rule picks vs route-avg baseline: {metrics['selected_method_vs_avg_speed_baseline']}")

    with (DATA_DIR / "routes_metadata.json").open("r", encoding="utf-8") as fh:
        routes_meta = json.load(fh)
    print("\n[3/3] Stop-by-Stop Timetables & Usual Arrival Windows")
    for rm in routes_meta:
        print(format_static_stops_table(rm))

    print("\n  Model saved to: ml_eta/artifacts/eta_model_bundle.joblib")
    print("  Open http://127.0.0.1:8000/ after starting the server for the Live UI.")
    print("  Or run `python -m ml_eta.show_stops` to preview live per-stop ETAs in terminal.")
    print("=" * 68)


if __name__ == "__main__":
    main()
