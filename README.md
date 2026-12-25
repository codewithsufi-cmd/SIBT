<h1 align="center">🛰️ SIBT: Satellite Land Change Explorer</h1>

<p align="center">
Detect and measure land transformation from free Sentinel-2 imagery.
</p>

<p align="center">
  <a href="https://sibt-land-change.streamlit.app/"><img src="https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white"></a>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/Data-Sentinel--2-2DD4BF">
  <img src="https://img.shields.io/badge/License-MIT-green">
</p>

[![Open the live app](docs/hero.png)](https://sibt-land-change.streamlit.app/)

## 📑 Contents
[Problem](#-problem) · [Features](#-features) · [How it works](#-how-it-works) · [Results](#-results) · [Screenshots](#-screenshots) · [Project structure](#-project-structure) · [Run locally](#-run-locally) · [Limitations](#-limitations) · [Roadmap](#-roadmap)

## 🎯 Problem
Researchers and local authorities need to monitor urban growth, deforestation and water-body change. This project compares satellite images from two dates, categorises the changes and measures them in hectares.

## ✨ Features
- Multi-date Sentinel-2 comparison for 2 regions
- Detects vegetation loss/gain, urban expansion, agricultural change and water change
- Area estimates in hectares and football fields
- Before/after slider, region and date selectors, category toggles
- Draw a circle, square or polygon to analyse any area
- Validated against manually labelled points

## ⚙️ How it works
```mermaid
flowchart LR
    A[Sentinel-2 imagery] --> B[Cloud mask and grid alignment]
    B --> C[Index computation: NDVI, MNDWI, NDBI]
    C --> D[Land-cover classes per date]
    D --> E[Change detection and noise filter]
    E --> F[Area in hectares]
    F --> G[(SQLite database)]
    G --> H[Streamlit dashboard]
    E --> I[Validation vs manual labels]
```

## 📊 Results
| Region | Dates | Total change (ha) |
|---|---|---|
| Greater Noida West | 30 Apr 2019 vs 8 Apr 2024 | 665.9 |
| Varthur-Whitefield | 30 Mar 2019 vs 13 Mar 2024 | 563.5 |

**Validation (60 manually labelled points):** Accuracy 45.0% · Kappa 0.355 · F1 0.414

## 📸 Screenshots
<p>
  <img src="docs/map.png" width="49%" alt="Draw tool">
  <img src="docs/validation.png" width="49%" alt="Validation">
</p>

## 🗂️ Project structure
```text
SIBT/
├── app.py                  # Streamlit dashboard
├── area_analysis.py        # draw-and-analyse logic
├── icons.py, styles.css    # UI
├── pipeline/               # offline processing and validation
├── config/regions.yaml     # regions and dates
├── data/landchange.db      # SQLite results
├── outputs/                # overlays and masks
├── docs/                   # screenshots
└── DATASET_LIMITATIONS.md
```

## 🚀 Run locally
```bash
git clone https://github.com/codewithsufi-cmd/SIBT.git
cd SIBT
pip install -r requirements.txt
streamlit run app.py
```

## ⚠️ Limitations
See [DATASET_LIMITATIONS.md](DATASET_LIMITATIONS.md). Main points: 10 m resolution, season differences between dates, rule-based classes and a small validation sample.

## 🗺️ Roadmap
- [x] Multi-date change detection
- [x] Interactive dashboard and draw tool
- [x] Manual validation
- [ ] Hosted database (Supabase)
- [ ] More regions and time-series view

## 👤 Author
Shaik Sufiyan · Built for IGNITE 2K26 · [GitHub](https://github.com/codewithsufi-cmd)