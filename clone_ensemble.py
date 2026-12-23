"""Legacy additive residuals ONLY. For PGDA Site01 use lcr_o.site_check.

Only use measured additive error layers with explicit residual semantics here.
The delivered PGDA Site01 centre windows contain complete elevations.

Ensemble exceedance fractions are descriptive frequencies over the provided
clone set. They are NOT automatically calibrated probabilities of failure,
accident, traversability, or mission success.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject


def _axis_derivative(a: np.ndarray, axis: int, spacing_m: float) -> np.ndarray:
    """Finite-difference derivative with one-sided edges and NaN awareness."""
    if spacing_m <= 0:
        raise ValueError("Pixel spacing must be positive.")
    arr = np.asarray(a, dtype=float)
    valid = np.isfinite(arr)
    prev = np.roll(arr, 1, axis=axis)
    nxt = np.roll(arr, -1, axis=axis)
    prev_ok = np.roll(valid, 1, axis=axis)
    next_ok = np.roll(valid, -1, axis=axis)
    # Disable wrapped neighbors at array boundaries.
    if axis == 0:
        prev_ok[0, :] = False
        next_ok[-1, :] = False
    elif axis == 1:
        prev_ok[:, 0] = False
        next_ok[:, -1] = False
    else:
        raise ValueError("axis must be 0 (rows) or 1 (columns)")
    out = np.full(arr.shape, np.nan, dtype=float)
    both = valid & prev_ok & next_ok
    forward = valid & ~prev_ok & next_ok
    backward = valid & prev_ok & ~next_ok
    out[both] = (nxt[both] - prev[both]) / (2.0 * spacing_m)
    out[forward] = (nxt[forward] - arr[forward]) / spacing_m
    out[backward] = (arr[backward] - prev[backward]) / spacing_m
    return out


def slope_from_dem(elevation_m: np.ndarray, pixel_size_x_m: float,
                   pixel_size_y_m: float) -> np.ndarray:
    """Derive local slope in degrees from a DEM in a metric projected CRS."""
    dem = np.asarray(elevation_m, dtype=float)
    if dem.ndim != 2 or min(dem.shape) < 2:
        raise ValueError("DEM must be a 2-D array at least 2x2.")
    dz_dx = _axis_derivative(dem, axis=1, spacing_m=pixel_size_x_m)
    dz_dy = _axis_derivative(dem, axis=0, spacing_m=pixel_size_y_m)
    valid = np.isfinite(dz_dx) & np.isfinite(dz_dy)
    slope = np.full(dem.shape, np.nan, dtype=float)
    slope[valid] = np.degrees(np.arctan(np.hypot(dz_dx[valid], dz_dy[valid])))
    return slope


def load_clone_slope_grid(
    dem_path: str | Path,
    clone_error_path: str | Path,
    window: tuple[int, int, int, int] | None = None,
    out_shape: tuple[int, int] | None = None,
) -> tuple[np.ndarray, dict]:
    """Build clone DEM = nominal DEM + clone error, then derive slope.

    If downsampling is requested, slope is aggregated with rasterio Resampling.max
    to preserve local steep cells. This is a conservative screening choice and
    must be reported with the output grid resolution.
    """
    if Path(clone_error_path).name.startswith("Site01_final_adj_5mpp_"):
        raise ValueError("Site01 clone is an elevation product. Use lcr_o.site_check.")
    with rasterio.open(dem_path) as dem_ds, rasterio.open(clone_error_path) as err_ds:
        if dem_ds.crs is None or err_ds.crs is None:
            raise ValueError("Both DEM and clone-error rasters must have a CRS.")
        if dem_ds.crs != err_ds.crs:
            raise ValueError("DEM and clone-error CRS differ.")
        if (dem_ds.width, dem_ds.height) != (err_ds.width, err_ds.height):
            raise ValueError("DEM and clone-error dimensions differ.")
        if not np.allclose(tuple(dem_ds.transform)[:6], tuple(err_ds.transform)[:6], rtol=0, atol=1e-8):
            raise ValueError("DEM and clone-error affine transforms differ.")
        if window is None:
            dem_raw = dem_ds.read(1, masked=True).filled(np.nan).astype(float)
            err_raw = err_ds.read(1, masked=True).filled(np.nan).astype(float)
            src_transform = dem_ds.transform
        else:
            row_off, col_off, height, width = map(int, window)
            if row_off < 0 or col_off < 0 or height <= 0 or width <= 0:
                raise ValueError("Invalid raster window.")
            if row_off + height > dem_ds.height or col_off + width > dem_ds.width:
                raise ValueError("Raster window extends beyond source bounds.")
            win = rasterio.windows.Window(col_off, row_off, width, height)
            dem_raw = dem_ds.read(1, window=win, masked=True).filled(np.nan).astype(float)
            err_raw = err_ds.read(1, window=win, masked=True).filled(np.nan).astype(float)
            src_transform = rasterio.windows.transform(win, dem_ds.transform)
        px = abs(float(dem_ds.transform.a))
        py = abs(float(dem_ds.transform.e))
        source_crs = dem_ds.crs
        if dem_ds.transform.b != 0 or dem_ds.transform.d != 0:
            raise ValueError("Rotated/sheared rasters are outside this module's current scope.")

    valid = np.isfinite(dem_raw) & np.isfinite(err_raw)
    clone_dem = np.full(dem_raw.shape, np.nan, dtype=float)
    clone_dem[valid] = dem_raw[valid] + err_raw[valid]
    native_slope = slope_from_dem(clone_dem, px, py)

    if out_shape is None or tuple(out_shape) == tuple(native_slope.shape):
        out = native_slope
        dst_transform = src_transform
    else:
        out_h, out_w = map(int, out_shape)
        if out_h <= 0 or out_w <= 0 or out_h > native_slope.shape[0] or out_w > native_slope.shape[1]:
            raise ValueError("out_shape must be positive and no larger than the native window.")
        scale_x = native_slope.shape[1] / out_w
        scale_y = native_slope.shape[0] / out_h
        dst_transform = src_transform * Affine.scale(scale_x, scale_y)
        out = np.full((out_h, out_w), np.nan, dtype=np.float32)
        reproject(
            source=native_slope.astype(np.float32),
            destination=out,
            src_transform=src_transform,
            src_crs=source_crs,
            dst_transform=dst_transform,
            dst_crs=source_crs,
            src_nodata=np.nan,
            dst_nodata=np.nan,
            resampling=Resampling.max,
            init_dest_nodata=True,
        )
        out = out.astype(float)

    metadata = {
        "dem_file": Path(dem_path).name,
        "clone_error_file": Path(clone_error_path).name,
        "source_crs": str(source_crs),
        "native_window_shape": list(dem_raw.shape),
        "output_shape": list(out.shape),
        "native_pixel_size_x_m": px,
        "native_pixel_size_y_m": py,
        "downsampling": bool(tuple(out.shape) != tuple(native_slope.shape)),
        "downsampling_method": "maximum slope aggregation" if tuple(out.shape) != tuple(native_slope.shape) else "none",
        "clone_construction": "nominal DEM + published clone error realization (requires source semantics verification)",
        "interpretation": "Clone ensemble terrain sensitivity; not an automatically calibrated probability of rover failure.",
    }
    return out, metadata



def compare_derived_slope_to_reference(
    dem_path: str | Path,
    reference_slope_path: str | Path,
    window: tuple[int, int, int, int] | None = None,
) -> dict:
    """Compare finite-difference slope derived from the DEM with NASA's slope layer.

    This is a method-consistency diagnostic, not validation of rover traversability.
    The comparison must be run on the same ROI and native grid before clone-derived
    slopes are used in a scientific route analysis.
    """
    with rasterio.open(dem_path) as dem_ds, rasterio.open(reference_slope_path) as slp_ds:
        if dem_ds.crs is None or slp_ds.crs is None or dem_ds.crs != slp_ds.crs:
            raise ValueError("DEM and reference slope CRS differ or are undefined.")
        if (dem_ds.width, dem_ds.height) != (slp_ds.width, slp_ds.height):
            raise ValueError("DEM and reference slope dimensions differ.")
        if not np.allclose(tuple(dem_ds.transform)[:6], tuple(slp_ds.transform)[:6], rtol=0, atol=1e-8):
            raise ValueError("DEM and reference slope affine transforms differ.")
        if dem_ds.transform.b != 0 or dem_ds.transform.d != 0:
            raise ValueError("Rotated/sheared rasters are outside this module's current scope.")
        if window is None:
            dem = dem_ds.read(1, masked=True).filled(np.nan).astype(float)
            ref = slp_ds.read(1, masked=True).filled(np.nan).astype(float)
        else:
            row_off, col_off, height, width = map(int, window)
            if row_off < 0 or col_off < 0 or height <= 0 or width <= 0:
                raise ValueError("Invalid raster window.")
            if row_off + height > dem_ds.height or col_off + width > dem_ds.width:
                raise ValueError("Raster window extends beyond source bounds.")
            win = rasterio.windows.Window(col_off, row_off, width, height)
            dem = dem_ds.read(1, window=win, masked=True).filled(np.nan).astype(float)
            ref = slp_ds.read(1, window=win, masked=True).filled(np.nan).astype(float)
        px = abs(float(dem_ds.transform.a))
        py = abs(float(dem_ds.transform.e))
    derived = slope_from_dem(dem, px, py)
    valid = np.isfinite(derived) & np.isfinite(ref)
    if not valid.any():
        raise ValueError("No overlapping valid pixels for slope comparison.")
    delta = derived[valid] - ref[valid]
    return {
        "n_valid_pixels": int(valid.sum()),
        "bias_deg": float(np.mean(delta)),
        "mae_deg": float(np.mean(np.abs(delta))),
        "rmse_deg": float(np.sqrt(np.mean(delta ** 2))),
        "p95_abs_error_deg": float(np.quantile(np.abs(delta), 0.95)),
        "median_abs_error_deg": float(np.median(np.abs(delta))),
        "interpretation": "Finite-difference implementation consistency versus reference slope layer; not rover traversability validation.",
        "slope_algorithm": "Central finite differences with one-sided finite edges/adjacent nodata handling.",
    }


def evaluate_clone_ensemble(
    schedule,
    routes_by_cargo: dict[str, list[dict]],
    dem_path: str | Path,
    clone_error_paths: Iterable[str | Path],
    slope_limit_deg: float,
    window: tuple[int, int, int, int] | None = None,
    out_shape: tuple[int, int] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Evaluate selected routes across a supplied clone-error ensemble.

    The output `ensemble_route_exceedance_fraction` is a frequency over the
    finite provided clone set, not a probability unless a justified sampling
    and weighting interpretation is separately established.
    """
    selected = schedule[schedule.route_id.astype(str) != "NONE"]
    route_lookup = {str(cid): {str(r["route_id"]): r for r in routes}
                    for cid, routes in routes_by_cargo.items()}
    paths = {}
    for row in selected.itertuples(index=False):
        route = route_lookup.get(str(row.cargo_id), {}).get(str(row.route_id))
        if route is None or not route.get("path_rc"):
            raise ValueError(f"Missing path geometry for {row.cargo_id} / {row.route_id}")
        paths[str(row.cargo_id)] = route["path_rc"]

    trials = []
    summaries = []
    paths_exceed = {cid: 0 for cid in paths}
    cells_exceed = {cid: 0 for cid in paths}
    total_cells = {cid: 0 for cid in paths}
    for clone_idx, err_path in enumerate(clone_error_paths, start=1):
        slope_grid, metadata = load_clone_slope_grid(
            dem_path, err_path, window=window, out_shape=out_shape
        )
        for cargo_id, path in paths.items():
            rc = np.asarray(path, dtype=int)
            rr, cc = rc[:, 0], rc[:, 1]
            if np.any(rr < 0) or np.any(cc < 0) or np.any(rr >= slope_grid.shape[0]) or np.any(cc >= slope_grid.shape[1]):
                raise ValueError(f"Route cells for {cargo_id} fall outside clone grid {slope_grid.shape}")
            vals = slope_grid[rr, cc]
            valid = np.isfinite(vals)
            exceed = (~valid) | (vals > slope_limit_deg)
            any_exceed = bool(np.any(exceed))
            paths_exceed[cargo_id] += int(any_exceed)
            cells_exceed[cargo_id] += int(np.sum(exceed))
            total_cells[cargo_id] += int(len(vals))
            trials.append({
                "clone_index": clone_idx,
                "clone_error_file": Path(err_path).name,
                "cargo_id": cargo_id,
                "route_id": str(selected.loc[selected.cargo_id.astype(str) == cargo_id, "route_id"].iloc[0]),
                "max_clone_slope_deg": float(np.nanmax(vals)) if np.isfinite(vals).any() else np.nan,
                "route_has_any_slope_exceedance": int(any_exceed),
                "exceeding_or_unknown_cells": int(np.sum(exceed)),
                "path_cells": int(len(vals)),
                "slope_limit_deg": float(slope_limit_deg),
                "interpretation": "Finite clone-set exceedance; not an accident/failure probability.",
            })
    # Infer count from emitted rows so generators are supported without a second pass.
    n_clones = len(trials) // max(1, len(paths))
    if n_clones == 0:
        raise ValueError("No clone-error rasters were provided.")
    for cargo_id in paths:
        n = n_clones
        summaries.append({
            "cargo_id": cargo_id,
            "n_clones": n,
            "ensemble_route_exceedance_fraction": paths_exceed[cargo_id] / n,
            "mean_exceeding_or_unknown_cell_fraction": cells_exceed[cargo_id] / max(1, total_cells[cargo_id]),
            "slope_limit_deg": float(slope_limit_deg),
            "interpretation": "Finite NASA-style clone ensemble fraction; not a calibrated probability of failure or traversability.",
        })
    return trials, summaries
