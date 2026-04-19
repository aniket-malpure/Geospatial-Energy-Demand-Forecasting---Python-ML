"""
data_ingestion.py
-----------------
Pulls raw electricity consumption, weather, and census data from public APIs.
Caches responses locally to avoid redundant API calls on reruns.

Sources:
  - EIA  : U.S. Energy Information Administration (electricity by state/zip)
  - NOAA : National Centers for Environmental Information (climate normals)
  - Census: American Community Survey 5-Year Estimates
  - TIGER: ZIP Code Tabulation Area shapefiles

Usage:
    from src.data_ingestion import DataIngestionClient
    client = DataIngestionClient(cfg)
    client.run_all()
"""

import json
import logging
import time
import zipfile
from io import BytesIO
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

logger = logging.getLogger(__name__)


class DataIngestionClient:
    """Orchestrates all data downloads and caches them to disk."""

    def __init__(self, config):
        self.cfg = config
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "energy-forecast-pipeline/1.0"})

    # ─── Public orchestrator ───────────────────────────────────────────────────

    def run_all(self) -> dict[str, Path]:
        """
        Download all data sources. Returns dict of {source: file_path}.
        Skips sources already cached on disk.
        """
        logger.info("Starting data ingestion for %d ZIP codes", len(self.cfg.TARGET_ZIPS))
        paths = {}

        paths["energy"]   = self._fetch_eia_energy()
        paths["weather"]  = self._fetch_noaa_climate()
        paths["census"]   = self._fetch_census_demographics()
        paths["shapefile"] = self._fetch_tiger_shapefile()

        logger.info("Data ingestion complete. Files: %s", paths)
        return paths

    # ─── EIA: Electricity consumption ─────────────────────────────────────────

    def _fetch_eia_energy(self) -> Path:
        """
        Pulls residential electricity consumption (kWh) by ZIP from EIA.
        Falls back to synthetic data in demo mode (EIA_API_KEY == DEMO_KEY).
        """
        cache_path = self.cfg.RAW_DIR / "eia_energy.parquet"
        if cache_path.exists():
            logger.info("EIA cache hit: %s", cache_path)
            return cache_path

        if self.cfg.EIA_API_KEY == "DEMO_KEY":
            logger.warning("No EIA API key — generating synthetic energy data")
            df = self._synthetic_energy_data()
        else:
            logger.info("Fetching EIA electricity data...")
            records = []
            for year in self.cfg.YEARS:
                url = (
                    f"{self.cfg.EIA_BASE_URL}/electricity/retail-sales/data/"
                    f"?api_key={self.cfg.EIA_API_KEY}"
                    f"&frequency=annual&data[0]=sales&start={year}&end={year}"
                    f"&facets[stateid][]={self._fips_to_state_code()}"
                    f"&sort[0][column]=period&sort[0][direction]=desc"
                    f"&offset=0&length=5000"
                )
                resp = self._get_with_retry(url)
                data = resp.json().get("response", {}).get("data", [])
                for row in data:
                    records.append({
                        "zip":          row.get("zipcode", ""),
                        "year":         int(row.get("period", year)),
                        "kwh_total":    float(row.get("sales", 0)) * 1_000_000,
                        "customers":    int(row.get("customers", 1)),
                    })
                time.sleep(0.3)   # respect rate limit

            df = pd.DataFrame(records)
            df = df[df["zip"].isin(self.cfg.TARGET_ZIPS)]
            df["kwh_per_household"] = df["kwh_total"] / df["customers"].clip(lower=1)

        df.to_parquet(cache_path, index=False)
        logger.info("EIA data saved: %d rows → %s", len(df), cache_path)
        return cache_path

    def _synthetic_energy_data(self) -> pd.DataFrame:
        """
        Generates statistically plausible energy data for development/demo.
        Distributions match Colorado residential consumption (~7,500 kWh/yr mean).
        """
        import numpy as np
        rng = np.random.default_rng(42)
        rows = []
        for zip_code in self.cfg.TARGET_ZIPS:
            base = rng.normal(loc=7500, scale=1200)
            for year in self.cfg.YEARS:
                noise = rng.normal(0, 150)
                rows.append({
                    "zip":              zip_code,
                    "year":             year,
                    "kwh_total":        max(base + noise, 3000) * rng.integers(800, 2500),
                    "customers":        rng.integers(800, 2500),
                    "kwh_per_household": max(base + noise, 3000),
                })
        return pd.DataFrame(rows)

    # ─── NOAA: Climate normals ─────────────────────────────────────────────────

    def _fetch_noaa_climate(self) -> Path:
        """
        Pulls annual Heating/Cooling Degree Days and temperature normals
        for weather stations nearest each target ZIP centroid.
        """
        cache_path = self.cfg.RAW_DIR / "noaa_climate.parquet"
        if cache_path.exists():
            logger.info("NOAA cache hit: %s", cache_path)
            return cache_path

        if self.cfg.NOAA_TOKEN == "DEMO_KEY":
            logger.warning("No NOAA token — generating synthetic weather data")
            df = self._synthetic_weather_data()
        else:
            logger.info("Fetching NOAA climate data...")
            records = []
            station_ids = self._resolve_noaa_stations()

            for station_id, zip_code in station_ids.items():
                for year in self.cfg.YEARS:
                    url = (
                        f"{self.cfg.NOAA_BASE_URL}/data"
                        f"?datasetid=GHCND&stationid={station_id}"
                        f"&startdate={year}-01-01&enddate={year}-12-31"
                        f"&datatypeid=HDD,CDD,TMAX,TMIN,PRCP"
                        f"&limit=1000&units=standard"
                    )
                    headers = {"token": self.cfg.NOAA_TOKEN}
                    resp = self.session.get(url, headers=headers, timeout=30)
                    resp.raise_for_status()
                    results = resp.json().get("results", [])
                    self._aggregate_noaa_results(records, results, zip_code, year)
                    time.sleep(0.5)

            df = pd.DataFrame(records)

        df.to_parquet(cache_path, index=False)
        logger.info("NOAA data saved: %d rows → %s", len(df), cache_path)
        return cache_path

    def _synthetic_weather_data(self) -> pd.DataFrame:
        """Synthetic HDD/CDD/temperature data calibrated to Colorado climate."""
        import numpy as np
        rng = np.random.default_rng(99)
        rows = []
        for zip_code in self.cfg.TARGET_ZIPS:
            elevation_factor = rng.uniform(0.9, 1.1)
            for year in self.cfg.YEARS:
                rows.append({
                    "zip":             zip_code,
                    "year":            year,
                    "hdd_annual":      rng.normal(6200 * elevation_factor, 400),
                    "cdd_annual":      rng.normal(700 * elevation_factor, 150),
                    "avg_temp_winter": rng.normal(28, 4),
                    "avg_temp_summer": rng.normal(72, 3),
                    "precip_annual":   rng.normal(15, 3),
                })
        return pd.DataFrame(rows)

    def _resolve_noaa_stations(self) -> dict:
        """Maps ZIP codes to nearest NOAA weather stations via extent query."""
        station_map = {}
        for zip_code in self.cfg.TARGET_ZIPS:
            url = (
                f"{self.cfg.NOAA_BASE_URL}/stations"
                f"?locationid=ZIP:{zip_code}&datacategoryid=TEMP&limit=1"
            )
            headers = {"token": self.cfg.NOAA_TOKEN}
            resp = self.session.get(url, headers=headers, timeout=20)
            results = resp.json().get("results", [])
            if results:
                station_map[results[0]["id"]] = zip_code
            time.sleep(0.3)
        return station_map

    def _aggregate_noaa_results(self, records, results, zip_code, year):
        """Aggregates daily NOAA readings into annual ZIP-level statistics."""
        hdd = cdd = tmax = tmin = prcp = count = 0
        for r in results:
            dtype = r.get("datatype")
            val = r.get("value", 0)
            if dtype == "HDD":   hdd  += val;  count += 1
            elif dtype == "CDD": cdd  += val
            elif dtype == "TMAX":tmax += val
            elif dtype == "TMIN":tmin += val
            elif dtype == "PRCP":prcp += val
        if count > 0:
            records.append({
                "zip":             zip_code,
                "year":            year,
                "hdd_annual":      hdd,
                "cdd_annual":      cdd,
                "avg_temp_winter": tmin / max(count, 1),
                "avg_temp_summer": tmax / max(count, 1),
                "precip_annual":   prcp,
            })

    # ─── Census: Demographics ─────────────────────────────────────────────────

    def _fetch_census_demographics(self) -> Path:
        """
        Pulls ACS 5-Year demographic estimates at ZIP Code Tabulation Area level.
        Variables: population, housing units, median income, occupancy, age of stock.
        """
        cache_path = self.cfg.RAW_DIR / "census_demographics.parquet"
        if cache_path.exists():
            logger.info("Census cache hit: %s", cache_path)
            return cache_path

        if self.cfg.CENSUS_API_KEY == "DEMO_KEY":
            logger.warning("No Census API key — generating synthetic demographics")
            df = self._synthetic_census_data()
        else:
            logger.info("Fetching Census ACS5 data...")
            acs_vars = ",".join([
                "B01003_001E",  # total population
                "B25001_001E",  # housing units
                "B19013_001E",  # median household income
                "B25003_002E",  # owner-occupied housing units
                "B25034_002E",  # units built 2020+
                "B25034_010E",  # units built before 1980
                "B25010_001E",  # average household size
                "B15003_022E",  # bachelor's degree holders
                "B15003_001E",  # total 25+ population (for pct calc)
            ])
            url = (
                f"{self.cfg.CENSUS_BASE_URL}/2022/acs/acs5"
                f"?get={acs_vars}"
                f"&for=zip%20code%20tabulation%20area:*"
                f"&key={self.cfg.CENSUS_API_KEY}"
            )
            resp = self._get_with_retry(url)
            raw = resp.json()
            headers = raw[0]
            rows = []
            for row in raw[1:]:
                record = dict(zip(headers, row))
                zip_code = record.get("zip code tabulation area", "")
                if zip_code in self.cfg.TARGET_ZIPS:
                    rows.append(self._parse_census_row(record, zip_code))
            df = pd.DataFrame(rows)

        df.to_parquet(cache_path, index=False)
        logger.info("Census data saved: %d rows → %s", len(df), cache_path)
        return cache_path

    def _parse_census_row(self, record: dict, zip_code: str) -> dict:
        """Converts raw Census API response to clean feature row."""
        pop        = int(record.get("B01003_001E", 0) or 0)
        units      = int(record.get("B25001_001E", 1) or 1)
        owner_occ  = int(record.get("B25003_002E", 0) or 0)
        old_stock  = int(record.get("B25034_010E", 0) or 0)
        bachelors  = int(record.get("B15003_022E", 0) or 0)
        pop_25plus = int(record.get("B15003_001E", 1) or 1)
        return {
            "zip":                  zip_code,
            "population":           pop,
            "housing_units":        units,
            "median_income":        float(record.get("B19013_001E", 0) or 0),
            "pct_owner_occupied":   owner_occ / max(units, 1),
            "pct_built_before_1980":old_stock / max(units, 1),
            "avg_household_size":   float(record.get("B25010_001E", 2.5) or 2.5),
            "pct_college_educated": bachelors / max(pop_25plus, 1),
        }

    def _synthetic_census_data(self) -> pd.DataFrame:
        """Synthetic ACS-style demographics for Colorado urban/suburban ZIPs."""
        import numpy as np
        rng = np.random.default_rng(7)
        rows = []
        for i, zip_code in enumerate(self.cfg.TARGET_ZIPS):
            urban = i < 25  # first 25 ZIPs are urban cores
            rows.append({
                "zip":                  zip_code,
                "population":           int(rng.normal(18000 if urban else 9000, 3000)),
                "housing_units":        int(rng.normal(7000 if urban else 3500, 800)),
                "median_income":        float(rng.normal(68000 if urban else 85000, 12000)),
                "pct_owner_occupied":   float(rng.uniform(0.35 if urban else 0.62, 0.75)),
                "pct_built_before_1980":float(rng.uniform(0.25 if urban else 0.10, 0.55)),
                "avg_household_size":   float(rng.normal(2.4, 0.3)),
                "pct_college_educated": float(rng.uniform(0.28, 0.65)),
            })
        return pd.DataFrame(rows)

    # ─── TIGER: Shapefile ─────────────────────────────────────────────────────

    def _fetch_tiger_shapefile(self) -> Path:
        """
        Downloads and caches U.S. ZIP Code Tabulation Area shapefile from Census TIGER.
        Filters to target ZIPs and saves as GeoParquet.
        """
        cache_path = self.cfg.RAW_DIR / "zcta_shapefile.parquet"
        if cache_path.exists():
            logger.info("TIGER shapefile cache hit: %s", cache_path)
            return cache_path

        logger.info("Downloading TIGER/Line ZCTA shapefile (~100MB)...")
        try:
            resp = self.session.get(self.cfg.TIGER_SHAPEFILE_URL, timeout=120, stream=True)
            resp.raise_for_status()
            with zipfile.ZipFile(BytesIO(resp.content)) as zf:
                shp_files = [f for f in zf.namelist() if f.endswith(".shp")]
                if not shp_files:
                    raise FileNotFoundError("No .shp file in TIGER archive")
                zf.extractall(self.cfg.RAW_DIR / "tiger_tmp")

            shp_path = self.cfg.RAW_DIR / "tiger_tmp" / shp_files[0]
            gdf = gpd.read_file(shp_path)
            gdf = gdf.rename(columns={"ZCTA5CE20": "zip"})
            gdf = gdf[gdf["zip"].isin(self.cfg.TARGET_ZIPS)].copy()
            gdf = gdf.to_crs(epsg=4326)
            gdf.to_parquet(cache_path, index=False)
        except Exception as exc:
            logger.warning("TIGER download failed (%s) — using synthetic geometry", exc)
            gdf = self._synthetic_shapefile()
            gdf.to_parquet(cache_path, index=False)

        logger.info("Shapefile saved: %d ZIPs → %s", len(gdf), cache_path)
        return cache_path

    def _synthetic_shapefile(self) -> gpd.GeoDataFrame:
        """Creates minimal synthetic polygon geometry for Denver Metro area."""
        from shapely.geometry import box
        import numpy as np
        rng = np.random.default_rng(3)
        rows = []
        lat_base, lon_base = 39.75, -104.99   # Denver centroid
        for zip_code in self.cfg.TARGET_ZIPS:
            dlat = rng.uniform(-0.5, 0.5)
            dlon = rng.uniform(-0.5, 0.5)
            size = rng.uniform(0.03, 0.12)
            geom = box(lon_base + dlon, lat_base + dlat,
                       lon_base + dlon + size, lat_base + dlat + size)
            rows.append({"zip": zip_code, "geometry": geom})
        return gpd.GeoDataFrame(rows, crs="EPSG:4326")

    # ─── Helpers ──────────────────────────────────────────────────────────────

    def _get_with_retry(self, url: str, retries: int = 3, backoff: float = 2.0):
        """GET with exponential backoff on 429/5xx errors."""
        for attempt in range(retries):
            try:
                resp = self.session.get(url, timeout=30)
                if resp.status_code == 429:
                    wait = backoff ** attempt
                    logger.warning("Rate limited. Retrying in %.1fs...", wait)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp
            except requests.RequestException as exc:
                if attempt == retries - 1:
                    raise
                logger.warning("Request failed (%s). Retry %d/%d", exc, attempt + 1, retries)
                time.sleep(backoff ** attempt)

    def _fips_to_state_code(self) -> str:
        """Converts FIPS state code to two-letter abbreviation."""
        fips_map = {"08": "CO", "06": "CA", "48": "TX", "17": "IL"}
        return fips_map.get(self.cfg.TARGET_STATE_FIPS, "CO")
