from __future__ import annotations

import argparse
from pathlib import Path

from src.air_quality_assignment import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Novintix air-quality assignment pipeline.")
    parser.add_argument(
        "--csv-path",
        default="data/raw/Delhi_AQIBulletins.csv",
        help="Path to the city-level AQI CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory where plots, tables, and summaries will be written.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=7,
        help="Number of lag days to use for next-day forecasting.",
    )
    parser.add_argument(
        "--test-start",
        default="2023-01-01",
        help="Chronological test split start date in YYYY-MM-DD format.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    results = run_pipeline(
        csv_path=Path(args.csv_path),
        output_root=Path(args.output_dir),
        window_size=args.window_size,
        test_start=args.test_start,
    )
    metrics = results["forecasting"]["best_metrics"]
    print(f"City: {results['city']}")
    print(f"Best model: {results['forecasting']['best_model']}")
    print(
        "Metrics: "
        f"MAE={metrics['MAE']:.2f}, "
        f"RMSE={metrics['RMSE']:.2f}, "
        f"MAPE={metrics['MAPE']:.2f}%, "
        f"R2={metrics['R2']:.3f}"
    )
    print(f"Seasonal insight: {results['seasonal']['insight']}")


if __name__ == "__main__":
    main()
