"""
pipeline.py
-----------
End-to-end orchestration of the full forecasting pipeline.
Coordinates all modules: ingest → preprocess → geospatial → features → train → evaluate → visualize.

Usage:
    from src.pipeline import ForecastPipeline
    pipeline = ForecastPipeline(cfg)
    pipeline.run(mode="full")
"""

import logging
import time
from datetime import datetime

import geopandas as gpd
import numpy as np
import pandas as pd

from config import Config
from src.data_ingestion import DataIngestionClient
from src.feature_engineering import FeatureEngineer
from src.geospatial_processing import GeospatialProcessor
from src.model_evaluation import ModelEvaluator
from src.model_training import ModelTrainer
from src.preprocessing import DataPreprocessor
from src.visualization import Visualizer

logger = logging.getLogger(__name__)


class ForecastPipeline:
    """
    Single entry point for the full pipeline.
    Supports three modes:
      'full'  — ingest + preprocess + train + evaluate + visualize
      'train' — preprocess + train + evaluate (uses cached raw data)
      'viz'   — visualize only (uses cached model + predictions)
    """

    def __init__(self, config: Config):
        self.cfg         = config
        self.start_time  = None
        self.stage_times = {}

        # Module instances
        self.ingestion   = DataIngestionClient(config)
        self.preprocessor = DataPreprocessor(config)
        self.geo_proc    = GeospatialProcessor(config)
        self.feat_eng    = FeatureEngineer(config)
        self.trainer     = ModelTrainer(config)
        self.evaluator   = ModelEvaluator(config)
        self.visualizer  = Visualizer(config)

    # ─── Public API ───────────────────────────────────────────────────────────

    def run(self, mode: str = "full") -> dict:
        """
        Execute the pipeline in the specified mode.
        Returns a summary dict with output paths and key metrics.
        """
        self.start_time = time.time()
        logger.info("=" * 60)
        logger.info("PIPELINE START  mode=%s  ts=%s",
                    mode.upper(), datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        logger.info("=" * 60)

        try:
            if mode == "full":
                return self._run_full()
            elif mode == "train":
                return self._run_train()
            elif mode == "viz":
                return self._run_viz()
            else:
                raise ValueError(f"Unknown mode '{mode}'. Choose: full | train | viz")
        except Exception as exc:
            logger.error("Pipeline failed at stage: %s", exc, exc_info=True)
            raise
        finally:
            elapsed = time.time() - self.start_time
            logger.info("Pipeline completed in %.1fs", elapsed)

    # ─── Mode implementations ─────────────────────────────────────────────────

    def _run_full(self) -> dict:
        """Full pipeline: ingest → preprocess → geo → features → train → evaluate → viz."""

        # Stage 1: Data ingestion
        raw_paths = self._timed_stage("ingestion", self.ingestion.run_all)

        # Stage 2: Preprocessing
        df_clean = self._timed_stage(
            "preprocessing",
            lambda: self.preprocessor.run(
                raw_paths["energy"],
                raw_paths["weather"],
                raw_paths["census"],
            ),
        )

        # Stage 3: Save merged intermediate (reused in train mode)
        df_clean.to_parquet(self.cfg.MERGED_DATA_PATH, index=False)
        logger.info("Merged features cached: %s", self.cfg.MERGED_DATA_PATH)

        return self._run_from_clean_data(df_clean, raw_paths["shapefile"])

    def _run_train(self) -> dict:
        """Train mode: loads cached merged data, skips ingestion."""
        if not self.cfg.MERGED_DATA_PATH.exists():
            logger.warning("Cached merged data not found — running full ingestion")
            return self._run_full()

        df_clean = pd.read_parquet(self.cfg.MERGED_DATA_PATH)
        logger.info("Loaded cached features: %d rows", len(df_clean))

        shapefile_path = self.cfg.RAW_DIR / "zcta_shapefile.parquet"
        if not shapefile_path.exists():
            logger.info("Shapefile not cached — fetching now")
            shapefile_path = self.ingestion._fetch_tiger_shapefile()

        return self._run_from_clean_data(df_clean, shapefile_path)

    def _run_viz(self) -> dict:
        """Viz mode: loads predictions from disk, regenerates all visuals."""
        predictions_path = self.cfg.PREDICTIONS_CSV
        if not predictions_path.exists():
            raise FileNotFoundError(
                f"Predictions not found at {predictions_path}. Run 'full' or 'train' first."
            )
        df_preds = pd.read_csv(predictions_path)
        logger.info("Loaded %d predictions for visualization", len(df_preds))

        # Reload shapefile for geometry
        shapefile_path = self.cfg.RAW_DIR / "zcta_shapefile.parquet"
        gdf = gpd.read_parquet(shapefile_path) if shapefile_path.exists() else None

        if gdf is not None:
            gdf_final = gpd.GeoDataFrame(
                df_preds.merge(gdf[["zip", "geometry"]], on="zip", how="left"),
                geometry="geometry", crs="EPSG:4326",
            )
        else:
            gdf_final = gpd.GeoDataFrame(df_preds)

        output_paths = self._timed_stage("visualization", lambda: self.visualizer.run(gdf_final))
        return {"mode": "viz", "outputs": output_paths}

    # ─── Shared pipeline stages ───────────────────────────────────────────────

    def _run_from_clean_data(
        self, df_clean: pd.DataFrame, shapefile_path
    ) -> dict:
        """Runs geo → features → train → evaluate → viz from clean tabular data."""

        # Stage: Geospatial enrichment
        gdf_enriched = self._timed_stage(
            "geospatial",
            lambda: self.geo_proc.enrich(df_clean, shapefile_path),
        )

        # Stage: Feature engineering
        X, y, feature_names = self._timed_stage(
            "feature_engineering",
            lambda: self.feat_eng.transform(gdf_enriched),
        )

        # Stage: Model training
        train_results = self._timed_stage(
            "model_training",
            lambda: self.trainer.train(X, y, feature_names),
        )

        # Stage: Evaluation
        eval_results = self._timed_stage(
            "model_evaluation",
            lambda: self.evaluator.evaluate(self.trainer, feature_names),
        )

        # Attach predictions to GeoDataFrame
        gdf_with_preds = self._attach_predictions(
            gdf_enriched, train_results, eval_results
        )

        # Export GeoJSON
        self._timed_stage(
            "geojson_export",
            lambda: self.geo_proc.export_geojson(
                gdf_with_preds, self.cfg.GEOJSON_PATH
            ),
        )

        # Stage: Visualization
        output_paths = self._timed_stage(
            "visualization",
            lambda: self.visualizer.run(gdf_with_preds),
        )

        # Build and log summary
        summary = self._build_summary(eval_results, output_paths)
        self._log_summary(summary)
        return summary

    # ─── Helpers ──────────────────────────────────────────────────────────────

    def _attach_predictions(
        self,
        gdf: gpd.GeoDataFrame,
        train_results: dict,
        eval_results: dict,
    ) -> gpd.GeoDataFrame:
        """
        Attaches RF predictions to the full GeoDataFrame (train + test).
        Computes residuals and demand tier classification.
        """
        gdf = gdf.copy()

        X_all = gdf[train_results["feature_names"]].copy()
        valid  = X_all.notna().all(axis=1)

        gdf["predicted_kwh"] = np.nan
        gdf.loc[valid, "predicted_kwh"] = self.trainer.rf_pipeline_.predict(X_all[valid])

        # Residuals (where actual is available)
        target = self.cfg.TARGET_COLUMN
        if target in gdf.columns:
            gdf["residual"]     = gdf[target] - gdf["predicted_kwh"]
            gdf["residual_pct"] = (gdf["residual"] / gdf[target].clip(lower=1) * 100).round(2)

        # Demand tier
        if "predicted_kwh" in gdf.columns:
            gdf["demand_tier"] = pd.cut(
                gdf["predicted_kwh"],
                bins=[0, 5500, 7000, 8500, 99999],
                labels=["Low", "Medium", "High", "Very High"],
            ).astype(str)

        # Urban cluster
        if "dist_to_urban_core_km" in gdf.columns:
            gdf["urban_cluster"] = pd.cut(
                gdf["dist_to_urban_core_km"],
                bins=[0, 5, 15, 30, 99999],
                labels=["Urban Core", "Inner Suburb", "Outer Suburb", "Exurban"],
            ).astype(str)

        logger.info(
            "Predictions attached: %d / %d ZIPs have valid predictions",
            gdf["predicted_kwh"].notna().sum(), len(gdf),
        )
        return gdf

    def _timed_stage(self, stage_name: str, fn) -> any:
        """Wraps a pipeline stage with timing and logging."""
        logger.info("▶  Stage: %s", stage_name.upper().replace("_", " "))
        t0     = time.time()
        result = fn()
        elapsed = time.time() - t0
        self.stage_times[stage_name] = round(elapsed, 2)
        logger.info("✓  Stage %s complete (%.1fs)", stage_name, elapsed)
        return result

    def _build_summary(self, eval_results: dict, output_paths: dict) -> dict:
        """Assembles the final pipeline summary."""
        return {
            "status":    "success",
            "rf_r2":     eval_results["rf_metrics"]["r2"],
            "rf_rmse":   eval_results["rf_metrics"]["rmse"],
            "rf_mae":    eval_results["rf_metrics"]["mae"],
            "lr_r2":     eval_results["lr_metrics"]["r2"],
            "cv_r2":     eval_results["rf_cv"]["cv_mean"],
            "cv_std":    eval_results["rf_cv"]["cv_std"],
            "stage_times": self.stage_times,
            "outputs":   output_paths,
            "report_path": str(self.cfg.MODEL_REPORT_PATH),
        }

    def _log_summary(self, summary: dict) -> None:
        """Prints a clean final summary table to the log."""
        logger.info("")
        logger.info("=" * 60)
        logger.info("  PIPELINE COMPLETE")
        logger.info("=" * 60)
        logger.info("  Random Forest → R²=%.4f  RMSE=%.1f  MAE=%.1f kWh",
                    summary["rf_r2"], summary["rf_rmse"], summary["rf_mae"])
        logger.info("  Ridge Baseline → R²=%.4f", summary["lr_r2"])
        logger.info("  CV R² → %.4f ± %.4f", summary["cv_r2"], summary["cv_std"])
        logger.info("")
        logger.info("  Stage timing breakdown:")
        for stage, seconds in summary["stage_times"].items():
            logger.info("    %-25s %.1fs", stage, seconds)
        logger.info("")
        logger.info("  Outputs:")
        for name, path in summary["outputs"].items():
            logger.info("    %-25s %s", name, path)
        logger.info("=" * 60)
