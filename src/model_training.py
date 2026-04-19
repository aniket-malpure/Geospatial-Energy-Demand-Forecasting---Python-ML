"""
model_training.py
-----------------
Trains Random Forest (primary) and Linear Regression (baseline) models.
Serializes trained models and scaler to disk for inference reuse.

Usage:
    from src.model_training import ModelTrainer
    trainer = ModelTrainer(cfg)
    results = trainer.train(X, y, feature_names)
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Trains and persists energy demand forecasting models.
    Primary: Random Forest (handles non-linear interactions).
    Baseline: Ridge Regression (interpretable linear benchmark).
    """

    def __init__(self, config):
        self.cfg             = config
        self.rf_pipeline_    = None
        self.lr_pipeline_    = None
        self.feature_names_  = []
        self.X_train_        = None
        self.X_test_         = None
        self.y_train_        = None
        self.y_test_         = None

    # ─── Public API ───────────────────────────────────────────────────────────

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        feature_names: list[str],
    ) -> dict:
        """
        Full training workflow:
        1. Train/test split
        2. Fit Random Forest pipeline
        3. Fit Ridge Regression baseline
        4. Serialize both to disk
        Returns dict of trained pipelines and split data.
        """
        self.feature_names_ = feature_names
        logger.info(
            "Starting model training: %d samples, %d features",
            len(X), len(feature_names),
        )

        # Train/test split — stratified by demand quartile for balance
        demand_quartile = pd.qcut(y, q=4, labels=False, duplicates="drop")
        self.X_train_, self.X_test_, self.y_train_, self.y_test_ = train_test_split(
            X, y,
            test_size=self.cfg.TEST_SIZE,
            random_state=self.cfg.RANDOM_STATE,
            stratify=demand_quartile,
        )
        logger.info(
            "Train/test split: %d train, %d test",
            len(self.X_train_), len(self.X_test_),
        )

        # Fit models
        self.rf_pipeline_ = self._train_random_forest()
        self.lr_pipeline_ = self._train_ridge_regression()

        # Serialize
        self._save_models()

        return {
            "rf_pipeline":  self.rf_pipeline_,
            "lr_pipeline":  self.lr_pipeline_,
            "X_train":      self.X_train_,
            "X_test":       self.X_test_,
            "y_train":      self.y_train_,
            "y_test":       self.y_test_,
            "feature_names": self.feature_names_,
        }

    def load_models(self) -> tuple:
        """Loads persisted models from disk. Returns (rf_pipeline, lr_pipeline)."""
        rf_path = self.cfg.MODEL_PATH
        lr_path = self.cfg.MODEL_DIR / "ridge_regression.joblib"

        if not rf_path.exists():
            raise FileNotFoundError(f"Random Forest model not found: {rf_path}")

        rf_pipeline = joblib.load(rf_path)
        lr_pipeline = joblib.load(lr_path) if lr_path.exists() else None
        logger.info("Models loaded from disk")
        return rf_pipeline, lr_pipeline

    def predict(
        self,
        X: pd.DataFrame,
        model: str = "rf",
    ) -> np.ndarray:
        """
        Generates predictions using the trained pipeline.
        Args:
            X    : Feature DataFrame (unscaled — pipeline handles scaling)
            model: 'rf' for Random Forest, 'lr' for Ridge Regression
        """
        pipeline = self.rf_pipeline_ if model == "rf" else self.lr_pipeline_
        if pipeline is None:
            raise RuntimeError(f"Model '{model}' not trained. Run train() first.")
        return pipeline.predict(X)

    # ─── Training methods ─────────────────────────────────────────────────────

    def _train_random_forest(self) -> Pipeline:
        """
        Builds and fits a StandardScaler → RandomForestRegressor pipeline.
        Random Forest handles feature interactions and non-linearities
        without requiring normalized inputs, but we scale for consistency.
        """
        logger.info("Training Random Forest (%d estimators, max_depth=%d)...",
                    self.cfg.RF_PARAMS["n_estimators"],
                    self.cfg.RF_PARAMS["max_depth"])

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("rf", RandomForestRegressor(**self.cfg.RF_PARAMS)),
        ])
        pipeline.fit(self.X_train_, self.y_train_)

        train_score = pipeline.score(self.X_train_, self.y_train_)
        logger.info("RF training R²: %.4f", train_score)

        # Log top 10 feature importances
        rf_model     = pipeline.named_steps["rf"]
        importances  = rf_model.feature_importances_
        feat_imp     = pd.Series(importances, index=self.feature_names_).sort_values(ascending=False)
        logger.info("Top 10 RF feature importances:")
        for feat, imp in feat_imp.head(10).items():
            logger.info("  %-35s %.4f", feat, imp)

        return pipeline

    def _train_ridge_regression(self) -> Pipeline:
        """
        Builds and fits StandardScaler → Ridge Regression pipeline.
        Ridge adds L2 regularization to handle multicollinear features.
        Used as interpretable baseline and for coefficient analysis.
        """
        logger.info("Training Ridge Regression baseline...")

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", Ridge(alpha=1.0, fit_intercept=True)),
        ])
        pipeline.fit(self.X_train_, self.y_train_)

        train_score = pipeline.score(self.X_train_, self.y_train_)
        logger.info("Ridge training R²: %.4f", train_score)

        # Log top 10 coefficients (standardized = interpretable magnitude)
        lr_model     = pipeline.named_steps["lr"]
        coefs        = pd.Series(
            np.abs(lr_model.coef_), index=self.feature_names_
        ).sort_values(ascending=False)
        logger.info("Top 10 Ridge coefficients (absolute, standardized):")
        for feat, coef in coefs.head(10).items():
            logger.info("  %-35s %.4f", feat, coef)

        return pipeline

    # ─── Serialization ────────────────────────────────────────────────────────

    def _save_models(self) -> None:
        """Serializes both trained pipelines and feature names to disk."""
        self.cfg.MODEL_DIR.mkdir(parents=True, exist_ok=True)

        rf_path = self.cfg.MODEL_PATH
        lr_path = self.cfg.MODEL_DIR / "ridge_regression.joblib"
        fn_path = self.cfg.MODEL_DIR / "feature_names.joblib"

        joblib.dump(self.rf_pipeline_, rf_path, compress=3)
        joblib.dump(self.lr_pipeline_, lr_path, compress=3)
        joblib.dump(self.feature_names_, fn_path)

        logger.info("Models saved → %s", self.cfg.MODEL_DIR)

    # ─── Feature importance ───────────────────────────────────────────────────

    def get_feature_importance_df(self) -> pd.DataFrame:
        """
        Returns a DataFrame of RF feature importances with ranking.
        Useful for report generation and SHAP comparison.
        """
        if self.rf_pipeline_ is None:
            raise RuntimeError("Must train Random Forest first")

        rf_model    = self.rf_pipeline_.named_steps["rf"]
        importances = rf_model.feature_importances_
        std_devs    = np.std(
            [tree.feature_importances_ for tree in rf_model.estimators_], axis=0
        )
        df = pd.DataFrame({
            "feature":    self.feature_names_,
            "importance": importances,
            "std_dev":    std_devs,
        }).sort_values("importance", ascending=False).reset_index(drop=True)
        df["rank"] = df.index + 1
        return df

    def get_ridge_coefficients_df(self) -> pd.DataFrame:
        """
        Returns standardized Ridge Regression coefficients.
        Positive = higher value → higher demand.
        Negative = higher value → lower demand.
        """
        if self.lr_pipeline_ is None:
            raise RuntimeError("Must train Ridge Regression first")
        lr_model = self.lr_pipeline_.named_steps["lr"]
        df = pd.DataFrame({
            "feature":     self.feature_names_,
            "coefficient": lr_model.coef_,
            "abs_coef":    np.abs(lr_model.coef_),
        }).sort_values("abs_coef", ascending=False).reset_index(drop=True)
        df["direction"] = df["coefficient"].apply(lambda c: "↑ demand" if c > 0 else "↓ demand")
        return df
