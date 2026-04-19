"""
feature_engineering.py
-----------------------
Creates derived features, interaction terms, and applies feature selection.
All transformations are stateless (no data leakage into test split).

Usage:
    from src.feature_engineering import FeatureEngineer
    fe = FeatureEngineer(cfg)
    X, y, feature_names = fe.transform(gdf_enriched)
"""

import logging

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Builds the final feature matrix from the spatially-enriched DataFrame.
    Creates interaction terms and applies variance-based feature filtering.
    """

    def __init__(self, config):
        self.cfg = config
        self.feature_names_: list[str] = []
        self._scaler = StandardScaler()

    # ─── Public API ───────────────────────────────────────────────────────────

    def transform(
        self, gdf: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.Series, list[str]]:
        """
        Builds feature matrix X and target vector y.
        Returns (X_raw, y, feature_names) — scaling done in pipeline.
        """
        df = gdf.copy()

        # Build base features
        df = self._create_climate_interactions(df)
        df = self._create_income_housing_features(df)
        df = self._create_urban_features(df)
        df = self._create_efficiency_proxy(df)

        # Collect all feature columns
        all_features = (
            self.cfg.WEATHER_FEATURES +
            self.cfg.CENSUS_FEATURES +
            self.cfg.GEO_FEATURES +
            self._derived_feature_names()
        )
        available = [f for f in all_features if f in df.columns]
        missing   = set(all_features) - set(available)
        if missing:
            logger.warning("Features not found in DataFrame: %s", missing)

        X = df[available].copy()
        y = df[self.cfg.TARGET_COLUMN].copy()

        # Drop rows where target or any feature is null
        valid = X.notna().all(axis=1) & y.notna()
        X, y  = X[valid], y[valid]

        # Remove zero-variance columns
        X = self._drop_low_variance(X)

        self.feature_names_ = list(X.columns)
        logger.info(
            "Feature matrix: %d rows × %d features | target mean=%.1f kWh",
            len(X), len(self.feature_names_), y.mean(),
        )
        return X, y, self.feature_names_

    def select_top_features(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        k: int = 15,
    ) -> tuple[pd.DataFrame, list[str]]:
        """
        Uses F-regression (ANOVA F-score) to select top k features.
        Applied after train/test split to prevent data leakage.
        """
        selector = SelectKBest(score_func=f_regression, k=min(k, X.shape[1]))
        selector.fit(X, y)
        mask          = selector.get_support()
        selected_cols = [col for col, keep in zip(X.columns, mask) if keep]
        scores        = dict(zip(X.columns, selector.scores_))
        top_scores    = {c: scores[c] for c in selected_cols}

        logger.info(
            "Feature selection: kept %d / %d features",
            len(selected_cols), X.shape[1],
        )
        for feat, score in sorted(top_scores.items(), key=lambda x: -x[1])[:5]:
            logger.info("  %-35s F=%.2f", feat, score)

        return X[selected_cols], selected_cols

    def get_feature_descriptions(self) -> dict[str, str]:
        """Human-readable descriptions for all engineered features."""
        return {
            "hdd_annual":             "Annual Heating Degree Days",
            "cdd_annual":             "Annual Cooling Degree Days",
            "avg_temp_winter":        "Mean Winter Temperature (°F)",
            "avg_temp_summer":        "Mean Summer Temperature (°F)",
            "precip_annual":          "Annual Precipitation (inches)",
            "population":             "Total ZIP Population",
            "housing_units":          "Total Housing Units",
            "median_income":          "Median Household Income ($)",
            "pct_owner_occupied":     "% Owner-Occupied Housing Units",
            "pct_built_before_1980":  "% Housing Built Before 1980",
            "avg_household_size":     "Average Household Size",
            "pct_college_educated":   "% Adults with Bachelor's Degree+",
            "area_sq_km":             "ZIP Area (km²)",
            "pop_density":            "Population Density (per km²)",
            "dist_to_urban_core_km":  "Distance to Denver CBD (km)",
            "pct_commercial_land":    "% Commercial Land Use",
            "pct_industrial_land":    "% Industrial Land Use",
            "hdd_cdd_ratio":          "HDD/CDD Ratio (heating vs cooling balance)",
            "income_per_unit":        "Median Income per Housing Unit",
            "climate_x_income":       "CDD × Income Interaction (AC affluence proxy)",
            "old_stock_x_hdd":        "Old Housing × HDD (efficiency penalty proxy)",
            "density_x_income":       "Population Density × Income",
            "suburban_flag":          "Binary: suburban ZIP (5-25 km from CBD)",
            "large_lot_proxy":        "Large lot proxy: low density + high owner occ.",
            "efficiency_risk_score":  "Composite: age of stock × heating load",
        }

    # ─── Feature creation ─────────────────────────────────────────────────────

    def _create_climate_interactions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Climate interaction features."""
        eps = 1e-6

        # Heating vs cooling balance
        df["hdd_cdd_ratio"] = df["hdd_annual"] / (df["cdd_annual"].clip(lower=eps))

        # AC usage likely where it's hot AND wealthy (can afford to run AC)
        income_norm = df["median_income"] / df["median_income"].median().clip(lower=1)
        df["climate_x_income"] = df["cdd_annual"] * income_norm

        # Old stock in cold climates = high energy inefficiency risk
        df["old_stock_x_hdd"] = df["pct_built_before_1980"] * df["hdd_annual"]

        return df

    def _create_income_housing_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Income and housing composition features."""
        df["income_per_unit"] = (
            df["median_income"] / df["housing_units"].clip(lower=1)
        )
        df["density_x_income"] = df.get("pop_density", 0) * (
            df["median_income"] / 100_000
        )
        return df

    def _create_urban_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Urban proximity and settlement pattern features."""
        dist = df.get("dist_to_urban_core_km", pd.Series(10, index=df.index))

        # Suburban flag: ring 5-25 km — highest residential AC/heating usage
        df["suburban_flag"] = ((dist >= 5) & (dist <= 25)).astype(int)

        # Large lot proxy: low density + high owner occupancy
        pop_density = df.get("pop_density", pd.Series(1000, index=df.index))
        df["large_lot_proxy"] = (
            (pop_density < pop_density.median()) &
            (df["pct_owner_occupied"] > 0.6)
        ).astype(int)

        return df

    def _create_efficiency_proxy(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Composite energy efficiency risk score:
        High score = old housing + high heating load + low income
        (low-income residents less able to invest in weatherization)
        """
        income_norm   = df["median_income"] / df["median_income"].median().clip(lower=1)
        old_stock_norm = df["pct_built_before_1980"]
        hdd_norm      = df["hdd_annual"] / df["hdd_annual"].median().clip(lower=1)

        # Inverted income: lower income → higher risk score
        df["efficiency_risk_score"] = (
            old_stock_norm * hdd_norm * (1 / income_norm.clip(lower=0.1))
        )
        return df

    # ─── Helpers ──────────────────────────────────────────────────────────────

    def _derived_feature_names(self) -> list[str]:
        """Returns names of all engineered features."""
        return [
            "hdd_cdd_ratio",
            "climate_x_income",
            "old_stock_x_hdd",
            "income_per_unit",
            "density_x_income",
            "suburban_flag",
            "large_lot_proxy",
            "efficiency_risk_score",
        ]

    def _drop_low_variance(
        self, X: pd.DataFrame, threshold: float = 1e-6
    ) -> pd.DataFrame:
        """Drops features with near-zero variance (uninformative constants)."""
        variances    = X.var()
        low_var_cols = variances[variances < threshold].index.tolist()
        if low_var_cols:
            logger.info("Dropping %d low-variance features: %s", len(low_var_cols), low_var_cols)
            X = X.drop(columns=low_var_cols)
        return X

    def get_feature_correlation_matrix(self, X: pd.DataFrame) -> pd.DataFrame:
        """Returns Pearson correlation matrix for multicollinearity analysis."""
        return X.corr(method="pearson").round(3)

    def flag_high_correlation_pairs(
        self, X: pd.DataFrame, threshold: float = 0.90
    ) -> list[tuple[str, str, float]]:
        """
        Identifies feature pairs with correlation above threshold.
        Useful for diagnosing multicollinearity before linear regression.
        """
        corr = X.corr().abs()
        pairs = []
        cols  = corr.columns.tolist()
        for i, c1 in enumerate(cols):
            for c2 in cols[i + 1:]:
                val = corr.loc[c1, c2]
                if val > threshold:
                    pairs.append((c1, c2, round(val, 3)))
        return sorted(pairs, key=lambda x: -x[2])
