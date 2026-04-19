"""
visualization.py
----------------
Generates all outputs for analyst and stakeholder consumption:
  - Folium interactive choropleth map (HTML — opens in browser)
  - Power BI-ready predictions CSV
  - Static matplotlib spatial plots
  - GeoJSON export for QGIS

Usage:
    from src.visualization import Visualizer
    viz = Visualizer(cfg)
    viz.run(gdf_with_predictions)
"""

import logging

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Try importing folium — optional dependency
try:
    import folium
    from folium import Choropleth, GeoJson, GeoJsonTooltip
    from folium.plugins import FloatImage, MiniMap
    FOLIUM_AVAILABLE = True
except ImportError:
    FOLIUM_AVAILABLE = False
    logger.warning("folium not installed — HTML map will not be generated")


class Visualizer:
    """
    Produces analyst-ready outputs from the prediction-enriched GeoDataFrame.
    All outputs land in cfg.OUTPUT_DIR.
    """

    def __init__(self, config):
        self.cfg = config

    # ─── Public orchestrator ──────────────────────────────────────────────────

    def run(self, gdf: gpd.GeoDataFrame) -> dict[str, str]:
        """
        Generates all visualizations and exports.
        Returns dict of {output_name: file_path}.
        """
        paths = {}

        logger.info("Generating visualizations and exports...")

        paths["predictions_csv"] = self._export_powerbi_csv(gdf)
        paths["choropleth_html"] = self._create_folium_map(gdf)
        paths["demand_map_png"]  = self._create_static_choropleth(gdf)
        paths["feature_chart"]   = self._create_feature_importance_chart(gdf)

        logger.info("All outputs written to: %s", self.cfg.OUTPUT_DIR)
        return paths

    # ─── Power BI CSV export ──────────────────────────────────────────────────

    def _export_powerbi_csv(self, gdf: gpd.GeoDataFrame) -> str:
        """
        Exports a flat CSV formatted for direct import into Power BI.
        Includes: ZIP, centroid lat/lon, actual + predicted kWh,
        residuals, demand tier, and key socioeconomic fields.
        Power BI can use lat/lon columns for map visuals natively.
        """
        export_cols = [
            "zip",
            "centroid_lat",
            "centroid_lon",
            "kwh_per_household",
            "predicted_kwh",
            "residual",
            "residual_pct",
            "demand_tier",
            "urban_cluster",
            "median_income",
            "population",
            "housing_units",
            "pop_density",
            "hdd_annual",
            "cdd_annual",
            "pct_built_before_1980",
            "area_sq_km",
            "dist_to_urban_core_km",
        ]
        export_cols = [c for c in export_cols if c in gdf.columns]
        df_export   = pd.DataFrame(gdf[export_cols]).copy()

        # Round coordinates for readability
        if "centroid_lat" in df_export.columns:
            df_export["centroid_lat"] = df_export["centroid_lat"].round(6)
            df_export["centroid_lon"] = df_export["centroid_lon"].round(6)

        # Rename columns to Power BI-friendly names
        df_export = df_export.rename(columns={
            "kwh_per_household":     "Actual_kWh_Per_Household",
            "predicted_kwh":         "Predicted_kWh_Per_Household",
            "residual":              "Prediction_Error_kWh",
            "residual_pct":          "Prediction_Error_Pct",
            "demand_tier":           "Demand_Tier",
            "urban_cluster":         "Urban_Cluster",
            "median_income":         "Median_Income_USD",
            "pop_density":           "Population_Density_per_km2",
            "hdd_annual":            "Heating_Degree_Days",
            "cdd_annual":            "Cooling_Degree_Days",
            "pct_built_before_1980": "Pct_Housing_Pre1980",
            "dist_to_urban_core_km": "Distance_to_CBD_km",
        })

        df_export.to_csv(str(self.cfg.PREDICTIONS_CSV), index=False)
        logger.info(
            "Power BI CSV exported: %d rows → %s",
            len(df_export), self.cfg.PREDICTIONS_CSV,
        )
        return str(self.cfg.PREDICTIONS_CSV)

    # ─── Folium interactive map ───────────────────────────────────────────────

    def _create_folium_map(self, gdf: gpd.GeoDataFrame) -> str:
        """
        Creates an interactive Folium choropleth map showing predicted demand
        by ZIP code. Includes hover tooltips with key statistics.
        """
        if not FOLIUM_AVAILABLE:
            return ""

        if "predicted_kwh" not in gdf.columns:
            logger.warning("No 'predicted_kwh' column — using actual demand for map")
            map_col = "kwh_per_household"
            map_title = "Actual Energy Demand"
        else:
            map_col = "predicted_kwh"
            map_title = "Predicted Residential Energy Demand (kWh/Household)"

        # Center map on Denver Metro
        m = folium.Map(
            location=[39.75, -104.99],
            zoom_start=10,
            tiles="CartoDB positron",
            control_scale=True,
        )

        # Convert GeoDataFrame to GeoJSON string
        gdf_clean = gdf[gdf.geometry.notna()].copy()
        if gdf_clean.crs is None or gdf_clean.crs.to_epsg() != 4326:
            gdf_clean = gdf_clean.to_crs(epsg=4326)

        geojson_data = gdf_clean.__geo_interface__

        # Choropleth layer
        choropleth = Choropleth(
            geo_data=geojson_data,
            data=pd.DataFrame(gdf_clean[["zip", map_col]]),
            columns=["zip", map_col],
            key_on="feature.properties.zip",
            fill_color="RdYlGn_r",    # Red=high demand, Green=low demand
            fill_opacity=0.75,
            line_opacity=0.4,
            line_color="white",
            legend_name=f"{map_title} (kWh)",
            nan_fill_color="lightgray",
            nan_fill_opacity=0.4,
            highlight=True,
        )
        choropleth.add_to(m)

        # Tooltip with hover details
        tooltip_fields = ["zip", map_col]
        tooltip_aliases = ["ZIP Code:", "Predicted kWh:"]

        for optional_col, alias in [
            ("median_income",      "Median Income:"),
            ("pop_density",        "Pop Density/km²:"),
            ("hdd_annual",         "HDD:"),
            ("cdd_annual",         "CDD:"),
            ("demand_tier",        "Demand Tier:"),
            ("urban_cluster",      "Zone:"),
        ]:
            if optional_col in gdf_clean.columns:
                tooltip_fields.append(optional_col)
                tooltip_aliases.append(alias)

        GeoJson(
            geojson_data,
            style_function=lambda x: {
                "fillOpacity": 0, "color": "transparent", "weight": 0
            },
            tooltip=GeoJsonTooltip(
                fields=tooltip_fields,
                aliases=tooltip_aliases,
                localize=True,
                sticky=False,
                labels=True,
                style="font-family: Arial; font-size: 12px;",
            ),
        ).add_to(m)

        # Mini-map overlay
        MiniMap(toggle_display=True).add_to(m)

        # Legend title
        title_html = f"""
        <div style="position: fixed; top: 10px; left: 50px; z-index:9999;
                    background-color: white; padding: 8px 12px; border-radius: 4px;
                    box-shadow: 2px 2px 6px rgba(0,0,0,0.3);
                    font-family: Arial; font-size: 13px; font-weight: bold;">
            {map_title}
        </div>
        """
        m.get_root().html.add_child(folium.Element(title_html))

        m.save(str(self.cfg.CHOROPLETH_HTML_PATH))
        logger.info("Interactive Folium map saved: %s", self.cfg.CHOROPLETH_HTML_PATH)
        return str(self.cfg.CHOROPLETH_HTML_PATH)

    # ─── Static matplotlib choropleth ────────────────────────────────────────

    def _create_static_choropleth(self, gdf: gpd.GeoDataFrame) -> str:
        """
        Creates a publication-quality static choropleth map using matplotlib.
        QGIS-style styling with labeled ZIP boundaries.
        """
        output_path = self.cfg.OUTPUT_DIR / "demand_map_static.png"

        map_col = "predicted_kwh" if "predicted_kwh" in gdf.columns else "kwh_per_household"
        gdf_plot = gdf[gdf.geometry.notna()].copy()

        if len(gdf_plot) == 0:
            logger.warning("No valid geometry — skipping static map")
            return ""

        fig, axes = plt.subplots(1, 2, figsize=(18, 9), facecolor="#f8f9fa")

        # ─── Left panel: Demand choropleth ───────────────────────────────────
        ax1 = axes[0]
        gdf_plot.plot(
            column=map_col,
            ax=ax1,
            cmap="RdYlGn_r",
            legend=True,
            legend_kwds={
                "label": "Predicted kWh / Household",
                "orientation": "horizontal",
                "shrink": 0.7,
                "pad": 0.05,
            },
            edgecolor="white",
            linewidth=0.5,
            missing_kwds={"color": "lightgray"},
        )

        # Annotate with ZIP labels
        if "centroid_lat" in gdf_plot.columns:
            for _, row in gdf_plot.iterrows():
                ax1.annotate(
                    row["zip"],
                    (row["centroid_lon"], row["centroid_lat"]),
                    fontsize=5.5,
                    ha="center",
                    color="#333333",
                    fontweight="bold",
                )

        ax1.set_title(
            "Predicted Residential Energy Demand\nby ZIP Code — Denver Metro, CO",
            fontsize=12, fontweight="bold", pad=12,
        )
        ax1.set_axis_off()

        # ─── Right panel: Residuals (model error) ────────────────────────────
        ax2 = axes[1]
        if "residual" in gdf_plot.columns:
            vmax = gdf_plot["residual"].abs().quantile(0.95)
            gdf_plot.plot(
                column="residual",
                ax=ax2,
                cmap="RdBu",
                vmin=-vmax, vmax=vmax,
                legend=True,
                legend_kwds={
                    "label": "Prediction Residual (kWh) — Red=Overpredict, Blue=Underpredict",
                    "orientation": "horizontal",
                    "shrink": 0.7,
                    "pad": 0.05,
                },
                edgecolor="white",
                linewidth=0.5,
            )
            ax2.set_title(
                "Model Residuals (Actual − Predicted)\nby ZIP Code",
                fontsize=12, fontweight="bold", pad=12,
            )
            ax2.set_axis_off()
        else:
            axes[1].set_visible(False)

        plt.suptitle(
            "Geospatial Energy Demand Forecast — Random Forest Model",
            fontsize=14, fontweight="bold", y=1.01,
        )
        plt.tight_layout()
        plt.savefig(str(output_path), dpi=150, bbox_inches="tight",
                    facecolor="#f8f9fa")
        plt.close()
        logger.info("Static choropleth saved: %s", output_path)
        return str(output_path)

    # ─── Feature importance bar chart ────────────────────────────────────────

    def _create_feature_importance_chart(self, gdf: gpd.GeoDataFrame) -> str:
        """
        Creates a horizontal bar chart of top feature importances.
        Colored by feature category: climate / demographic / geospatial / engineered.
        """
        output_path = self.cfg.OUTPUT_DIR / "feature_importance.png"

        # Load feature importance from saved model if available
        try:
            import joblib
            rf_pipeline = joblib.load(self.cfg.MODEL_PATH)
            feature_names = joblib.load(self.cfg.MODEL_DIR / "feature_names.joblib")
            importances   = rf_pipeline.named_steps["rf"].feature_importances_
            feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=True).tail(15)
        except Exception:
            logger.warning("Could not load model for feature chart — using placeholder data")
            return ""

        # Category color mapping
        climate_feats = set(self.cfg.WEATHER_FEATURES + ["hdd_cdd_ratio", "climate_x_income", "old_stock_x_hdd"])
        demo_feats    = set(self.cfg.CENSUS_FEATURES + ["income_per_unit", "density_x_income", "efficiency_risk_score"])
        geo_feats     = set(self.cfg.GEO_FEATURES + ["suburban_flag", "large_lot_proxy"])

        colors = []
        for feat in feat_imp.index:
            if feat in climate_feats:   colors.append("#e07b39")   # orange = climate
            elif feat in demo_feats:    colors.append("#4a90d9")   # blue = demographic
            elif feat in geo_feats:     colors.append("#5cb85c")   # green = geospatial
            else:                       colors.append("#9b59b6")   # purple = engineered

        fig, ax = plt.subplots(figsize=(10, 8), facecolor="white")
        bars = ax.barh(feat_imp.index, feat_imp.values, color=colors, edgecolor="white", height=0.7)

        # Value labels
        for bar, val in zip(bars, feat_imp.values):
            ax.text(
                val + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8.5, color="#444444",
            )

        # Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor="#e07b39", label="Climate / Weather"),
            Patch(facecolor="#4a90d9", label="Demographic (Census)"),
            Patch(facecolor="#5cb85c", label="Geospatial"),
            Patch(facecolor="#9b59b6", label="Engineered Interaction"),
        ]
        ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

        ax.set_xlabel("Feature Importance (Mean Decrease in Impurity)", fontsize=10)
        ax.set_title(
            "Top 15 Feature Importances\nRandom Forest — Energy Demand Forecast",
            fontsize=12, fontweight="bold", pad=12,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlim(0, feat_imp.values.max() * 1.15)

        plt.tight_layout()
        plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Feature importance chart saved: %s", output_path)
        return str(output_path)
