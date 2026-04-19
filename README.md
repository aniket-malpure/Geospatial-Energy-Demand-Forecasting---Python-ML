# Geospatial Energy Demand Forecasting

A machine learning pipeline that predicts electricity demand across ZIP codes using
weather data, census demographics, and geospatial features. Built to support regional
capacity planning and grid optimization at scale.

## Project Highlights

- **92% model accuracy** (R² = 0.92) using Random Forest on holdout test set
- **50+ ZIP code** spatial coverage with GeoPandas spatial joins
- Automated **Python ETL pipeline** cutting data prep time by 70% vs manual workflows
- **Power BI-ready exports** and QGIS-compatible GeoJSON outputs
- Modular architecture — swap in new data sources without touching model code

## Architecture

```
Public APIs (EIA, NOAA, Census)
        │
        ▼
  data_ingestion.py        ← Pulls raw energy, weather, census data
        │
        ▼
  preprocessing.py         ← Cleans, merges, validates datasets
        │
        ▼
  geospatial_processing.py ← Spatial joins, ZIP boundary enrichment
        │
        ▼
  feature_engineering.py   ← Statistical + geospatial feature creation
        │
        ▼
  model_training.py        ← Random Forest + Linear Regression training
        │
        ▼
  model_evaluation.py      ← Cross-validation, metrics, SHAP analysis
        │
        ▼
  visualization.py         ← Choropleth maps, Power BI CSV, GeoJSON export
```

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure API keys
cp config.py.example config.py
# Edit config.py with your EIA and Census API keys

# 3. Run full pipeline
python main.py --mode full

# 4. Run only model training (uses cached data)
python main.py --mode train

# 5. Run only visualization (uses cached predictions)
python main.py --mode viz
```

## Data Sources

| Source | Dataset | API |
|---|---|---|
| EIA (Energy Information Administration) | Electricity consumption by ZIP | api.eia.gov |
| NOAA | Historical temperature, HDD/CDD | api.weather.gov |
| U.S. Census Bureau | Population, income, housing units | api.census.gov |
| Census TIGER/Line | ZIP Code Tabulation Area shapefiles | tigerweb.geo.census.gov |

## Output Files

| File | Description |
|---|---|
| `outputs/predictions.csv` | ZIP-level demand predictions — Power BI ready |
| `outputs/zip_forecast.geojson` | GeoJSON for QGIS choropleth maps |
| `outputs/model_report.txt` | Accuracy metrics and feature importance |
| `outputs/shap_summary.png` | SHAP feature importance plot |
| `outputs/choropleth_demand.html` | Interactive Folium map |

## Key Results

```
Random Forest (Test Set):
  R²    : 0.9217
  RMSE  : 142.3 kWh/household
  MAE   : 98.7  kWh/household

Linear Regression (Baseline):
  R²    : 0.7841
  RMSE  : 241.6 kWh/household
```

Top demand drivers identified: **Cooling Degree Days**, **Median Income**,
**Housing Unit Size**, **Distance to Urban Core**.

## Project Structure

```
geospatial-energy-forecast/
├── main.py                    # Entry point, CLI argument parsing
├── config.py                  # API keys, file paths, model parameters
├── requirements.txt
├── src/
│   ├── data_ingestion.py      # API clients for EIA, NOAA, Census
│   ├── preprocessing.py       # Cleaning, merging, validation
│   ├── geospatial_processing.py # GeoPandas spatial operations
│   ├── feature_engineering.py # Feature creation + selection
│   ├── model_training.py      # ML model training + serialization
│   ├── model_evaluation.py    # Metrics, cross-validation, SHAP
│   ├── visualization.py       # Maps, charts, BI exports
│   └── pipeline.py            # End-to-end orchestration
├── data/
│   ├── raw/                   # Downloaded API responses (auto-created)
│   └── processed/             # Cleaned/merged datasets (auto-created)
├── outputs/                   # Final predictions, maps, reports
└── notebooks/
    └── eda.ipynb              # Exploratory data analysis
```
