"""
preprocessing.py
----------------
Cleans, merges, and validates all raw data sources into a single analysis-ready
DataFrame. Applies statistical outlier detection and handles missing values.

Usage:
    from src.preprocessing import DataPreprocessor
    preprocessor = DataPreprocessor(cfg)
    df_clean = preprocessor.run(energy_path, weather_path, census_path)
"""

import logging

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Merges energy, weather, and census data into a clean ZIP-year panel.
    Applies outlier removal, imputation, and data quality checks.
    """

    def __init__(self, config):
        self.cfg = config
        self._validation_log = []

    # ─── Public API ───────────────────────────────────────────────────────────

    def run(
        self,
        energy_path,
        weather_path,
        census_path,
    ) -> pd.DataFrame:
        """
        Full preprocessing pipeline. Returns clean merged DataFrame.
        Steps: load → validate → clean → merge → impute → final checks.
        """
        logger.info("Starting preprocessing pipeline")

        # 1. Load
        energy  = pd.read_parquet(energy_path)
        weather = pd.read_parquet(weather_path)
        census  = pd.read_parquet(census_path)

        logger.info(
            "Loaded: energy=%d, weather=%d, census=%d rows",
            len(energy), len(weather), len(census),
        )

        # 2. Validate schemas
        self._validate_schema(energy,  ["zip", "year", "kwh_per_household"])
        self._validate_schema(weather, ["zip", "year", "hdd_annual", "cdd_annual"])
        self._validate_schema(census,  ["zip", "population", "housing_units"])

        # 3. Clean individual datasets
        energy  = self._clean_energy(energy)
        weather = self._clean_weather(weather)
        census  = self._clean_census(census)

        # 4. Merge
        df = self._merge_all(energy, weather, census)
        logger.info("Merged dataset: %d rows, %d cols", *df.shape)

        # 5. Outlier detection + removal (Z-score based)
        df = self._remove_outliers(df)

        # 6. Impute remaining missing values
        df = self._impute_missing(df)

        # 7. Final validation
        self._final_validation(df)

        logger.info("Preprocessing complete: %d clean rows", len(df))
        return df

    # ─── Individual cleaners ──────────────────────────────────────────────────

    def _clean_energy(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cleans EIA electricity data:
        - Removes zero/negative consumption values
        - Filters to target ZIPs and years
        - Averages across years to get stable per-ZIP means
        """
        original_len = len(df)

        df = df[df["zip"].isin(self.cfg.TARGET_ZIPS)].copy()
        df = df[df["year"].isin(self.cfg.YEARS)].copy()

        # Drop implausible consumption: <500 or >30,000 kWh/household/year
        mask = (df["kwh_per_household"] >= 500) & (df["kwh_per_household"] <= 30_000)
        df   = df[mask].copy()

        removed = original_len - len(df)
        if removed > 0:
            logger.info("Energy: removed %d implausible rows", removed)
            self._validation_log.append(
                f"Energy: {removed} rows removed (implausible kWh values)"
            )

        # Aggregate: mean across years per ZIP (census features are point-in-time)
        df_agg = (
            df.groupby("zip", as_index=False)
              .agg(
                  kwh_per_household=("kwh_per_household", "mean"),
                  kwh_std=("kwh_per_household", "std"),
                  years_available=("year", "count"),
              )
        )
        return df_agg

    def _clean_weather(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cleans NOAA climate data:
        - Clips extreme HDD/CDD values to physically plausible ranges
        - Averages across years for ZIP-level climate normals
        """
        df = df.copy()

        # Colorado climate ranges: HDD 3000-9000, CDD 0-2500
        df["hdd_annual"] = df["hdd_annual"].clip(3000, 9000)
        df["cdd_annual"] = df["cdd_annual"].clip(0, 2500)
        df["avg_temp_winter"] = df["avg_temp_winter"].clip(0, 45)
        df["avg_temp_summer"] = df["avg_temp_summer"].clip(55, 95)
        df["precip_annual"]   = df["precip_annual"].clip(0, 60)

        df_agg = (
            df.groupby("zip", as_index=False)
              .agg({
                  "hdd_annual":       "mean",
                  "cdd_annual":       "mean",
                  "avg_temp_winter":  "mean",
                  "avg_temp_summer":  "mean",
                  "precip_annual":    "mean",
              })
        )
        return df_agg

    def _clean_census(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cleans Census ACS data:
        - Replaces negative sentinel values (-666666666) with NaN
        - Clips proportions to [0, 1]
        - Ensures non-negative population/income values
        """
        df = df.copy()

        # Census API uses -666666666 for "not available"
        sentinel = -666_666_666
        df = df.replace(sentinel, np.nan)
        df = df.replace(-999999999, np.nan)

        # Clip proportions
        pct_cols = [c for c in df.columns if c.startswith("pct_")]
        for col in pct_cols:
            df[col] = df[col].clip(0.0, 1.0)

        # Non-negative constraints
        df["population"]    = df["population"].clip(lower=0)
        df["housing_units"] = df["housing_units"].clip(lower=1)
        df["median_income"] = df["median_income"].clip(lower=0)

        return df

    # ─── Merge ────────────────────────────────────────────────────────────────

    def _merge_all(
        self,
        energy: pd.DataFrame,
        weather: pd.DataFrame,
        census: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Left-joins energy (anchor) with weather and census on ZIP code.
        Logs ZIPs lost at each join step for data quality tracing.
        """
        df = energy.copy()
        before = len(df)

        df = df.merge(weather, on="zip", how="left")
        lost_w = before - df["hdd_annual"].notna().sum()
        if lost_w > 0:
            logger.warning("Weather join: %d ZIPs missing weather data", lost_w)

        df = df.merge(census, on="zip", how="left")
        lost_c = before - df["population"].notna().sum()
        if lost_c > 0:
            logger.warning("Census join: %d ZIPs missing census data", lost_c)

        return df

    # ─── Outlier removal ──────────────────────────────────────────────────────

    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Removes statistical outliers using Z-score method (|Z| > 3.5).
        Applied only to the target variable to preserve geographic diversity.
        """
        original_len = len(df)
        z_scores = np.abs(stats.zscore(df["kwh_per_household"].fillna(df["kwh_per_household"].median())))
        df = df[z_scores < 3.5].copy()
        removed = original_len - len(df)
        if removed > 0:
            logger.info("Outlier removal: dropped %d ZIP rows (|Z| > 3.5)", removed)
            self._validation_log.append(
                f"Outlier removal: {removed} rows removed from target variable"
            )
        return df

    # ─── Imputation ───────────────────────────────────────────────────────────

    def _impute_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Imputes missing values:
        - Numeric features: median imputation
        - Target column: drops rows (cannot impute target)
        Logs imputation counts by column.
        """
        # Drop rows with missing target
        target_missing = df["kwh_per_household"].isna().sum()
        if target_missing > 0:
            logger.warning("Dropping %d rows with missing target variable", target_missing)
            df = df.dropna(subset=["kwh_per_household"]).copy()

        # Median imputation for features
        feature_cols = (
            self.cfg.WEATHER_FEATURES +
            self.cfg.CENSUS_FEATURES +
            ["kwh_std", "years_available"]
        )
        for col in feature_cols:
            if col not in df.columns:
                continue
            missing_count = df[col].isna().sum()
            if missing_count > 0:
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                logger.debug(
                    "Imputed %d missing values in '%s' with median %.2f",
                    missing_count, col, median_val,
                )
                self._validation_log.append(
                    f"Imputed: {col} — {missing_count} values → median={median_val:.2f}"
                )

        return df

    # ─── Validation ───────────────────────────────────────────────────────────

    def _validate_schema(self, df: pd.DataFrame, required_cols: list[str]):
        """Raises ValueError if required columns are missing."""
        missing = set(required_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Schema validation failed — missing columns: {missing}")

    def _final_validation(self, df: pd.DataFrame):
        """Runs post-processing data quality checks and logs a summary."""
        null_counts = df.isnull().sum()
        null_cols   = null_counts[null_counts > 0]

        if len(null_cols) > 0:
            logger.warning("Residual nulls after imputation:\n%s", null_cols.to_string())
        else:
            logger.info("✓ No null values in final dataset")

        # Check ZIP coverage
        zip_coverage = df["zip"].nunique() / len(self.cfg.TARGET_ZIPS) * 100
        logger.info(
            "ZIP coverage: %d / %d (%.1f%%)",
            df["zip"].nunique(), len(self.cfg.TARGET_ZIPS), zip_coverage,
        )
        if zip_coverage < 80:
            logger.warning("ZIP coverage below 80%% — check data sources")

        self._validation_log.append(f"Final dataset: {len(df)} rows, {df.shape[1]} columns")
        self._validation_log.append(f"ZIP coverage: {zip_coverage:.1f}%")

    def get_validation_report(self) -> str:
        """Returns the full preprocessing validation log as a formatted string."""
        return "\n".join(["=== Preprocessing Validation Log ==="] + self._validation_log)
