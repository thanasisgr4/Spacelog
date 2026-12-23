# 0.8.0 · 23 December 2026

See ../README_EL.md for the thesis experiments. Added four-rule portfolio, event replay with storage audits, paired resource comparisons, separate selection and evaluation draws, headroom sizing and Greek dashboard. Earlier benchmark commands below belong to their respective archives.

# 0.7.0 · 23 December 2026

Added the Site01 crop, full-elevation clone interpretation, split ensemble objective, mass and energy controls, greedy challengers, stronger schedule checks, zero-service handling, exportable dashboard, exact scout illustration and locked replay. Removed the departure epsilon from the energy objective, requested zero relative gap and retained the final tie preference. Historical launcher, superseded legacy engine and outputs remain in their original archives. The prior instructions below apply only to those versions.

# LCR-O changelog

## v0.6.1 — Scientific validity hardening (2026-12-22)
- Decoupled operational route-event generation from optimizer route-risk score to remove circular risk evaluation.
- Added single-rover payload capacity in MILP and queue-aware shared fleet / repair propagation in Monte Carlo.
- Added path start-cell feasibility and no-diagonal-corner-cutting checks.
- Missing support data remains unknown; it is not imputed as safe.
- Added raster provenance audit (SHA-256, CRS, affine, dimensions, pixel scale, nodata, ranges, valid fraction).
- Expanded terrain-error stress to Gaussian/Laplace, 0/100 m assumed correlation and 0.5/1.0/1.5 RMS scales.
- Added Verification/Validation matrix, threats-to-validity register and scientific-validity dossier.
- Added optional Site01 100-clone DEM error-realization ingestion, clone slope reconstruction, finite-ensemble route exceedance reporting and slope-derivation comparison against the official slope raster. Added CLI tools for slope-derivation audit and clone ensemble path assessment. NASA raster binaries were not downloaded in this build.
- 21 software tests pass. No real NASA raster run, calibration or external validation is claimed.

# LCR-O changelog

## v0.5 — Research validation and robustness (2026-12-22)
- Compared three decision policies: nominal-map energy-first, soft map-confidence penalty, and hard confidence feasibility.
- Added 500 fixed-plan Monte Carlo stress scenarios per policy with common random numbers.
- Added paired bootstrap intervals, low/reference/high synthetic stress sweeps and slope/power sensitivity analysis.
- Added independent schedule feasibility checker and reproducible metadata/CSV outputs.
- Added deterministic third MILP tie-break stage to avoid schedule degeneracy in repeated experiments.
- Added tests for conservative raster aggregation and rover round-trip occupancy.
- Explicit caveats: synthetic scenarios only; no real NASA rasters loaded; no validated thermal, battery, rover-dynamics, illumination or communications model.

## v0.4 — Integrated mission logistics
- Connected alternative terrain routes to departure-time scheduling.
- Added staging/destination storage limits, shared power budgets, rover occupancy and cumulative no-conditioning exposure constraints.
- Added fixed-plan Monte Carlo stress testing for route failures, rover faults, delays and power outages.

## v0.3 — Terrain-aware routing
- Added GeoTIFF layer ingestion for DEM, slope, slope uncertainty, elevation uncertainty and data support.
- Added nominal and confidence-buffered route candidates.
- Added layer-specific downsampling: bilinear elevation, maximum slope/uncertainty, minimum data support.
- Added synthetic GeoTIFF fixtures to test ingestion and conservative aggregation.

## Earlier work
- v0.1/v0.2 supplied the initial cargo-readiness scheduling concept and baseline MILP prototype; see the previous release artifacts for detailed history.
