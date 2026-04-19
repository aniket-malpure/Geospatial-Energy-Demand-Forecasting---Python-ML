"""
main.py
-------
CLI entry point for the Geospatial Energy Demand Forecasting pipeline.

Usage:
    python main.py                  # full pipeline (default)
    python main.py --mode full      # ingest + preprocess + train + viz
    python main.py --mode train     # train only (uses cached raw data)
    python main.py --mode viz       # regenerate visuals from cached predictions
    python main.py --mode full --log DEBUG   # verbose logging
"""

import argparse
import logging
import sys
from pathlib import Path


def configure_logging(level: str = "INFO") -> None:
    """Sets up structured console + file logging."""
    log_level = getattr(logging, level.upper(), logging.INFO)

    fmt = "%(asctime)s  %(levelname)-8s  %(name)-30s  %(message)s"
    datefmt = "%H:%M:%S"

    logging.basicConfig(
        level=log_level,
        format=fmt,
        datefmt=datefmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("pipeline.log", mode="a", encoding="utf-8"),
        ],
    )
    # Suppress noisy third-party loggers
    for noisy in ["urllib3", "fiona", "pyproj", "shapely", "geopandas"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Geospatial Energy Demand Forecasting Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                         # Full run (default)
  python main.py --mode train            # Skip ingestion, retrain model
  python main.py --mode viz              # Regenerate outputs only
  python main.py --mode full --log DEBUG # Verbose full run

Outputs are written to ./outputs/:
  predictions.csv         Power BI-ready flat file
  zip_forecast.geojson    QGIS-compatible geometry + predictions
  choropleth_demand.html  Interactive Folium map
  demand_map_static.png   Static matplotlib choropleth
  feature_importance.png  RF feature importance bar chart
  model_report.txt        Full model evaluation report
  shap_summary.png        SHAP beeswarm (requires shap package)
        """,
    )
    parser.add_argument(
        "--mode",
        choices=["full", "train", "viz"],
        default="full",
        help="Pipeline mode: full | train | viz (default: full)",
    )
    parser.add_argument(
        "--log",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging verbosity (default: INFO)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging(args.log)

    logger = logging.getLogger("main")
    logger.info("Geospatial Energy Demand Forecasting Pipeline")
    logger.info("Mode: %s | Log level: %s", args.mode.upper(), args.log)

    # Import here to benefit from configured logging
    from config import Config
    from src.pipeline import ForecastPipeline

    cfg      = Config()
    pipeline = ForecastPipeline(cfg)

    try:
        summary = pipeline.run(mode=args.mode)
    except FileNotFoundError as e:
        logger.error("File not found: %s", e)
        logger.error("Tip: Run 'python main.py --mode full' to generate all required files.")
        return 1
    except Exception as e:
        logger.error("Pipeline failed: %s", e, exc_info=True)
        return 1

    # Print final summary to stdout
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    print(f"  Random Forest  R²   : {summary.get('rf_r2', 'N/A'):.4f}")
    print(f"  Random Forest  RMSE : {summary.get('rf_rmse', 'N/A'):.1f} kWh")
    print(f"  CV R² (5-fold) Mean : {summary.get('cv_r2', 'N/A'):.4f}")
    print(f"  Ridge Baseline R²   : {summary.get('lr_r2', 'N/A'):.4f}")
    print()
    print("  Key outputs:")
    for name, path in summary.get("outputs", {}).items():
        if path:
            print(f"    {name:<25} {path}")
    print(f"    {'model_report':<25} {summary.get('report_path', 'N/A')}")
    print("=" * 60 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
