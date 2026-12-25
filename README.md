# SIBT — Satellite Image-Based Land Transformation Detection

A lightweight, reproducible system for detecting ~5×5 km land-cover transformations and producing indicative environmental impact summaries from Sentinel-2 L2A imagery.

- **Offline Pipeline (`pipeline/`)**: fetches least-cloudy Sentinel-2 L2A scenes from Microsoft Planetary Computer, applies SCL cloud masking, aligns both dates to a common 10 m UTM grid, checks/corrects sub-pixel shifts with OpenCV phase correlation, computes NDVI/MNDWI/NDBI, runs rule-based classification & 0.5 ha minimum-area change filtering, writes PNG overlays + `bounds.json` to `outputs/<region>/`, persists metadata/stats to SQLite (`data/landchange.db` via SQLAlchemy), and generates 60 stratified random validation points (`data/validation_points.csv`).
- **Interactive App (`app.py`)**: Streamlit dashboard that **only reads precomputed files** (`outputs/`, `data/landchange.db`).
## 📸 Screenshots

### Before/after comparison
![Hero screen](docs/hero.png)

### Draw-and-analyse tool
![Draw tool](docs/map.png)

### Validation results
![Validation](docs/validation.png)

## Repository Layout

```text
config/regions.yaml          # AOIs, date ranges, classification & filter thresholds
pipeline/
  db.py                      # SQLAlchemy schema for data/landchange.db
  run_pipeline.py            # Offline Sentinel-2 processing pipeline
  validate.py                # Computes accuracy metrics from labelled CSV
app.py                       # Lightweight Streamlit app (reads precomputed outputs only)
data/
  landchange.db              # Precomputed SQLite DB (committed for Streamlit Cloud)
  validation_points.csv      # 60 stratified random points (true_label left blank for QA)
outputs/<region>/            # before_rgb.png, after_rgb.png, change.png, mask_*.png, bounds.json
requirements.txt             # Light dependencies for Streamlit app only
requirements-pipeline.txt    # Heavy geospatial dependencies for offline pipeline
DATASET_LIMITATIONS.md       # Honest technical & data limitations
```

## How to Run

### 1. Run the Offline Pipeline (Python 3.11 recommended)

```bash
pip install -r requirements-pipeline.txt
python -m pipeline.run_pipeline
```

To test a single region first:

```bash
python -m pipeline.run_pipeline --region noida_expansion
```

### 2. Run Validation (After Manual Labelling)

Open `data/validation_points.csv`, fill the `true_label` column for the 60 stratified random points (using high-resolution reference imagery), then run:

```bash
python -m pipeline.validate
```

This computes the confusion matrix, overall accuracy, macro precision, macro recall, macro F1, and Cohen's kappa, and saves them to `data/landchange.db` and `outputs/`.

### 3. Run the Streamlit App Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## How to Deploy on Streamlit Community Cloud

1. Push this repository (including `outputs/`, `data/landchange.db`, and `requirements.txt`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and create a new app pointing to:
   - **Repository:** `codewithsufi-cmd/SIBT`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. Streamlit Cloud automatically installs only `requirements.txt` (lightweight app dependencies; no GDAL/Rasterio build required).
