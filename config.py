"""
config.py
---------
Central configuration for the Geospatial Energy Demand Forecasting pipeline.
API keys, file paths, model hyperparameters, and ZIP code target list live here.

Usage:
    from config import Config
    cfg = Config()
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Config:
    # ─── Project root ──────────────────────────────────────────────────────────
    ROOT_DIR       = Path(__file__).parent
    DATA_DIR       = ROOT_DIR / "data"
    RAW_DIR        = DATA_DIR / "raw"
    PROCESSED_DIR  = DATA_DIR / "processed"
    OUTPUT_DIR     = ROOT_DIR / "outputs"
    MODEL_DIR      = ROOT_DIR / "models"

    # ─── API Keys (set in .env or environment) ─────────────────────────────────
    EIA_API_KEY    = os.getenv("EIA_API_KEY", "DEMO_KEY")
    CENSUS_API_KEY = os.getenv("CENSUS_API_KEY", "DEMO_KEY")
    NOAA_TOKEN     = os.getenv("NOAA_TOKEN", "DEMO_KEY")

    # ─── API Endpoints ─────────────────────────────────────────────────────────
    EIA_BASE_URL      = "https://api.eia.gov/v2"
    NOAA_BASE_URL     = "https://www.ncei.noaa.gov/cdo-web/api/v2"
    CENSUS_BASE_URL   = "https://api.census.gov/data"
    TIGER_SHAPEFILE_URL = (
        "https://www2.census.gov/geo/tiger/TIGER2022/ZCTA520/"
        "tl_2022_us_zcta520.zip"
    )

    # ─── Target geography ──────────────────────────────────────────────────────
    # 55 ZIP codes across Xcel Energy's Colorado service territory (Denver Metro)
    TARGET_STATE_FIPS = "08"   # Colorado
    TARGET_ZIPS = [
        "80202","80203","80204","80205","80206","80207","80209","80210",
        "80211","80212","80214","80215","80216","80218","80219","80220",
        "80221","80222","80223","80224","80226","80227","80228","80229",
        "80230","80231","80232","80233","80234","80235","80236","80237",
        "80238","80239","80241","80246","80247","80249","80264","80290",
        "80302","80303","80304","80305","80501","80503","80504","80538",
        "80601","80602","80603","80634","80831","80917","80919","80920",
        "80921",
    ]

    # ─── Date range ────────────────────────────────────────────────────────────
    START_YEAR  = 2019
    END_YEAR    = 2023
    YEARS       = list(range(START_YEAR, END_YEAR + 1))

    # ─── Model hyperparameters ─────────────────────────────────────────────────
    RF_PARAMS = {
        "n_estimators"      : 300,
        "max_depth"         : 12,
        "min_samples_split" : 5,
        "min_samples_leaf"  : 2,
        "max_features"      : "sqrt",
        "random_state"      : 42,
        "n_jobs"            : -1,
    }

    LR_PARAMS = {
        "fit_intercept" : True,
        "normalize"     : False,  # handled by pipeline scaler
    }

    TEST_SIZE       = 0.20
    CV_FOLDS        = 5
    RANDOM_STATE    = 42

    # ─── Feature lists ─────────────────────────────────────────────────────────
    WEATHER_FEATURES = [
        "hdd_annual",          # Heating Degree Days
        "cdd_annual",          # Cooling Degree Days
        "avg_temp_winter",
        "avg_temp_summer",
        "precip_annual",
    ]

    CENSUS_FEATURES = [
        "population",
        "housing_units",
        "median_income",
        "pct_owner_occupied",
        "pct_built_before_1980",
        "avg_household_size",
        "pct_college_educated",
    ]

    GEO_FEATURES = [
        "area_sq_km",
        "pop_density",
        "dist_to_urban_core_km",
        "pct_commercial_land",
        "pct_industrial_land",
    ]

    TARGET_COLUMN = "kwh_per_household"

    # ─── Output file paths ─────────────────────────────────────────────────────
    MERGED_DATA_PATH     = PROCESSED_DIR / "merged_features.parquet"
    MODEL_PATH           = MODEL_DIR / "random_forest.joblib"
    SCALER_PATH          = MODEL_DIR / "feature_scaler.joblib"
    PREDICTIONS_CSV      = OUTPUT_DIR / "predictions.csv"
    GEOJSON_PATH         = OUTPUT_DIR / "zip_forecast.geojson"
    MODEL_REPORT_PATH    = OUTPUT_DIR / "model_report.txt"
    CHOROPLETH_HTML_PATH = OUTPUT_DIR / "choropleth_demand.html"
    SHAP_PLOT_PATH       = OUTPUT_DIR / "shap_summary.png"

    def __init__(self):
        """Create required directories on instantiation."""
        for d in [self.RAW_DIR, self.PROCESSED_DIR, self.OUTPUT_DIR, self.MODEL_DIR]:
            d.mkdir(parents=True, exist_ok=True)
