# The Risk That Emerged Unevenly

An intelligent Streamlit dashboard that reveals how flood and environmental risk can vary across communities even when they belong to the same broader region.

The application uses the Kaggle flood probability dataset in `data/raw/`, trains a tree-based model, explains predictions with SHAP, and builds a transparent geospatial demo layer from the dataset's risk-factor space because the provided files do not include real latitude/longitude or boundary geometry.

## Project Structure

```text
.
|-- app.py
|-- data/raw/
|   |-- train.csv
|   |-- test.csv
|   |-- flood.csv
|   `-- sample_submission.csv
|-- requirements.txt
`-- README.md
```

## Features

- Interactive Streamlit dashboard with sidebar navigation
- Model training on Kaggle flood risk factors
- Geospatial hotspot map using a reproducible community atlas projection
- Local-vs-regional vulnerability comparison
- Dynamic risk prediction form with near-future projection
- SHAP-based explainability panel
- What-if adaptation simulator
- Insights and recommendations generated from model drivers

## Dataset Notes

The dataset contains 20 numeric environmental, infrastructure, and governance risk factors plus `FloodProbability`. It does not contain real spatial fields such as latitude, longitude, polygon geometries, districts, or census tracts.

To support the hackathon's geospatial storytelling requirement, the app creates a deterministic synthetic community map using PCA over risk-factor patterns. This is clearly labeled inside the dashboard. If real coordinates or administrative boundaries are later added, the map layer can be swapped to use those fields directly.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## How To Demo

1. Open the dashboard and start on **Executive Overview**.
2. Move to **Risk Atlas** and show how local hotspots diverge from the regional average.
3. Use **Risk Prediction** to create a hypothetical community profile.
4. Open **Explainability** to show why the model sees the community as vulnerable.
5. Use **What-If Simulator** to test adaptation investments and quantify risk reduction.
6. Finish with **Insights & Recommendations** for action-oriented takeaways.
