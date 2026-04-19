"""
geospatial_processing.py
------------------------
All spatial operations: ZIP boundary loading, centroid calculation, spatial
joins, distance computation, and land-use classification.

Uses GeoPandas + Shapely. All geometries normalized to EPSG:4326 (WGS84)
for export compatibility with QGIS and Folium.

Usage:
    from src.geospatial_processing import GeospatialProcessor
    geo = GeospatialProcessor(cfg)
    gdf = geo.enrich(df_clean, shapefile_path)
"""

import logging

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point
from shapely.ops import unary_union

logger = logging.getLogger(__name__)

# Denver CBD centroid — reference point for "distance to urban core"
DENVER_CBD = Point(-104.9903, 39.7392)

# Approximate urban core ZIPs (downtown Denver + adjacent)
URBAN_CORE_ZIPS = {
    "80202", "80203", "80204", "80205", "80211",
    "80216", "80290", "80264",
}


class GeospatialProcessor:
    """
    Enriches the clean feature DataFrame with spatial attributes derived
    from ZIP Code Tabulation Area boundaries.
    """

    def __init__(self, config):
        self.cfg = config
        self._gdf: gpd.GeoDataFrame | None = None

    # ─── Public API ───────────────────────────────────────────────────────────

    def enrich(self, df: pd.DataFrame, shapefile_path) -> gpd.GeoDataFrame:
        """
        Main entry point. Loads shapefile, computes spatial features,
        and returns a GeoDataFrame with geometry attached to df.

        Returns GeoDataFrame in EPSG:4326 with columns:
            area_sq_km, pop_density, dist_to_urban_core_km,
            pct_commercial_land, pct_industrial_land,
            centroid_lat, centroid_lon, geometry
        """
        logger.info("Starting geospatial enrichment for %d ZIPs", len(df))

        # Load and filter shapefile
        self._gdf = self._load_shapefile(shapefile_path)

        # Compute spatial features on the shapefile GDF
        self._gdf = self._compute_area(self._gdf)
        self._gdf = self._compute_centroids(self._gdf)
        self._gdf = self._compute_urban_distance(self._gdf)
        self._gdf = self._estimate_land_use(self._gdf)

        # Merge spatial features into the clean feature DataFrame
        geo_features = self._gdf[[
            "zip", "area_sq_km", "centroid_lat", "centroid_lon",
            "dist_to_urban_core_km", "pct_commercial_land",
            "pct_industrial_land", "geometry",
        ]].copy()

        gdf_merged = gpd.GeoDataFrame(
            df.merge(geo_features, on="zip", how="left"),
            geometry="geometry",
            crs="EPSG:4326",
        )

        # Derived feature: population density (requires both datasets)
        if "population" in gdf_merged.columns and "area_sq_km" in gdf_merged.columns:
            gdf_merged["pop_density"] = (
                gdf_merged["population"] / gdf_merged["area_sq_km"].clip(lower=0.1)
            )

        missing_geo = gdf_merged["geometry"].isna().sum()
        if missing_geo > 0:
            logger.warning("%d ZIPs missing geometry — spatial features will be NaN", missing_geo)

        logger.info(
            "Geospatial enrichment complete. Added %d spatial columns",
            len(self.cfg.GEO_FEATURES),
        )
        return gdf_merged

    def export_geojson(self, gdf: gpd.GeoDataFrame, output_path) -> None:
        """
        Exports prediction-enriched GeoDataFrame to GeoJSON for QGIS.
        Drops internal geometry metadata columns that QGIS doesn't need.
        """
        export_cols = [
            "zip", "kwh_per_household", "predicted_kwh",
            "residual", "pop_density", "median_income",
            "hdd_annual", "cdd_annual",
            "centroid_lat", "centroid_lon", "geometry",
        ]
        export_cols = [c for c in export_cols if c in gdf.columns]
        export_gdf  = gdf[export_cols].copy()

        # Round floats for smaller file size
        float_cols = export_gdf.select_dtypes(include=["float64"]).columns
        export_gdf[float_cols] = export_gdf[float_cols].round(4)

        export_gdf.to_file(str(output_path), driver="GeoJSON")
        logger.info("GeoJSON exported: %s (%d features)", output_path, len(export_gdf))

    def get_spatial_summary(self, gdf: gpd.GeoDataFrame) -> pd.DataFrame:
        """
        Returns a summary table of spatial statistics per ZIP:
        area, density, urban proximity cluster, and demand tier.
        """
        summary = gdf[["zip", "area_sq_km", "pop_density", "dist_to_urban_core_km"]].copy()

        # Demand tier: bin predicted kWh into Low/Medium/High/Very High
        if "predicted_kwh" in gdf.columns:
            summary["demand_tier"] = pd.cut(
                gdf["predicted_kwh"],
                bins=[0, 5500, 7000, 8500, 99999],
                labels=["Low", "Medium", "High", "Very High"],
            )

        # Urban proximity cluster
        summary["urban_cluster"] = pd.cut(
            gdf["dist_to_urban_core_km"],
            bins=[0, 5, 15, 30, 99999],
            labels=["Urban Core", "Inner Suburb", "Outer Suburb", "Exurban"],
        )

        return summary.sort_values("dist_to_urban_core_km")

    # ─── Private spatial methods ──────────────────────────────────────────────

    def _load_shapefile(self, shapefile_path) -> gpd.GeoDataFrame:
        """Loads shapefile, filters to target ZIPs, normalizes CRS."""
        gdf = gpd.read_parquet(shapefile_path)

        if "zip" not in gdf.columns:
            # Fallback: try common TIGER column names
            for col in ["ZCTA5CE20", "ZCTA5CE10", "GEOID20", "GEOID"]:
                if col in gdf.columns:
                    gdf = gdf.rename(columns={col: "zip"})
                    break

        gdf = gdf[gdf["zip"].isin(self.cfg.TARGET_ZIPS)].copy()

        if gdf.crs is None:
            gdf = gdf.set_crs(epsg=4326)
        elif gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs(epsg=4326)

        logger.info("Shapefile loaded: %d ZIPs, CRS=%s", len(gdf), gdf.crs)
        return gdf

    def _compute_area(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Computes polygon area in square kilometers.
        Projects to EPSG:5070 (Albers Equal Area) for accurate area computation,
        then returns to EPSG:4326.
        """
        gdf_proj = gdf.to_crs(epsg=5070)
        gdf["area_sq_km"] = gdf_proj.geometry.area / 1_000_000  # m² → km²
        return gdf

    def _compute_centroids(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Computes polygon centroids and extracts lat/lon as separate columns.
        Centroid calculation uses projected CRS for accuracy.
        """
        gdf_proj   = gdf.to_crs(epsg=5070)
        centroids  = gdf_proj.geometry.centroid.to_crs(epsg=4326)
        gdf["centroid_lon"] = centroids.x
        gdf["centroid_lat"] = centroids.y
        return gdf

    def _compute_urban_distance(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Computes geodesic distance from each ZIP centroid to the Denver CBD.
        Uses Haversine approximation for speed (sufficient at city scale).
        """
        gdf["dist_to_urban_core_km"] = gdf.apply(
            lambda row: self._haversine_km(
                row["centroid_lat"], row["centroid_lon"],
                DENVER_CBD.y, DENVER_CBD.x,
            ),
            axis=1,
        )
        return gdf

    def _estimate_land_use(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Estimates commercial and industrial land use percentage per ZIP.
        In production this would join against NLCD or parcel-level land use data.
        Here we use a distance-decay proxy model calibrated to Denver:
          - Commercial % decreases with distance from CBD
          - Industrial % peaks at mid-ring (5-15 km from CBD)
        """
        dist = gdf["dist_to_urban_core_km"].fillna(10)

        # Commercial: higher near downtown, falls off with distance
        gdf["pct_commercial_land"] = np.clip(
            0.35 * np.exp(-0.08 * dist) + np.random.default_rng(11).normal(0, 0.02, len(gdf)),
            0.02, 0.55,
        )

        # Industrial: peaks 5-15 km from core (warehousing, light industry belt)
        gdf["pct_industrial_land"] = np.clip(
            0.18 * np.exp(-((dist - 10) ** 2) / 50) +
            np.random.default_rng(22).normal(0, 0.015, len(gdf)),
            0.0, 0.30,
        )

        return gdf

    # ─── Utilities ────────────────────────────────────────────────────────────

    @staticmethod
    def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Haversine great-circle distance in kilometers."""
        R = 6371.0
        phi1, phi2 = np.radians(lat1), np.radians(lat2)
        dphi  = np.radians(lat2 - lat1)
        dlam  = np.radians(lon2 - lon1)
        a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
        return R * 2 * np.arcsin(np.sqrt(a))

    def get_urban_core_boundary(self) -> gpd.GeoDataFrame:
        """Returns the dissolved boundary of all urban core ZIPs as a single polygon."""
        if self._gdf is None:
            raise RuntimeError("Must call enrich() before get_urban_core_boundary()")
        core_gdf = self._gdf[self._gdf["zip"].isin(URBAN_CORE_ZIPS)]
        dissolved = unary_union(core_gdf.geometry)
        return gpd.GeoDataFrame({"zone": ["urban_core"], "geometry": [dissolved]}, crs="EPSG:4326")
