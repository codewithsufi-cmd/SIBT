# Dataset & Methodology Limitations

This document records the known limitations of the Sentinel-2 L2A land transformation pipeline so results are interpreted honestly.

1. **10 m Spatial Resolution**
   - Each pixel covers `10 m × 10 m` (`0.01 ha`), while SWIR band `B11` is natively `20 m` and resampled to `10 m`.
   - Sub-pixel features (narrow roads, single houses, small ponds, thin tree lines) are mixed pixels and cannot be reliably resolved.

2. **Clouds, Shadows & Haze**
   - Cloud and shadow masking relies on Sentinel-2's Scene Classification Layer (`SCL` classes `0, 1, 3, 8, 9, 10, 11`).
   - Thin haze, unflagged cloud shadows, or atmospheric dust can survive masking and cause false changes. Masked areas are excluded from valid-area totals.

3. **Seasonal & Phenological Effects**
   - Although same-season dry-weather windows are configured, inter-annual rainfall timing and temperature differences shift greenness (`NDVI`) and soil moisture (`NDBI`/`MNDWI`).
   - Crops harvested earlier/later in one year appear as apparent `vegetation loss`, `vegetation gain`, or `agricultural change`.

4. **Threshold-Based Classification Confusion**
   - Fixed spectral index thresholds (`MNDWI > 0.1`, `NDBI > 0.0 & NDVI < 0.2`, `NDVI > 0.5`, `0.2–0.5`) are simple, transparent, and transferable—but routinely confuse:
     - **Cropland vs. sparse/dense vegetation** (depending on growth stage).
     - **Bare soil vs. built-up areas** (bright dry soil or construction lots often exhibit `NDBI > 0` and low `NDVI`).
     - **Eutrophic/algae-covered water vs. vegetation** (e.g., water hyacinth in urban lakes can suppress `MNDWI` and raise `NDVI`).
   - The `0.5 ha` (`50 px`) minimum-area filter reduces speckle noise but removes genuine small-scale clearing or ponds.

5. **Small Manual Validation Sample**
   - `data/validation_points.csv` contains **60 stratified random points** intended for hand labelling against higher-resolution imagery.
   - Sixty points provide only a rough accuracy indication with wide confidence intervals, especially for rare classes (e.g., water gain/loss). **No metrics are fabricated**—validation metrics remain empty until manual labels are entered and `python -m pipeline.validate` is executed.

6. **Registration Residuals**
   - Sentinel-2 L2A scenes already have high geolocation accuracy, and OpenCV phase correlation estimates residual translational shift on `B08` (correcting shifts `> 0.5 px`).
   - Phase correlation assumes pure 2D translation; large land-cover changes, illumination differences, or residual haze can reduce correlation peak sharpness and leave sub-pixel or localized misregistration artifacts along sharp edges (roads, buildings, shorelines).

7. **Indicative Environmental Impact Summary**
   - The app's environmental impact bullets are heuristic interpretations of pixel-count transitions only. They are **not** calibrated carbon, biodiversity, runoff, or regulatory Environmental Impact Assessments (EIAs).
