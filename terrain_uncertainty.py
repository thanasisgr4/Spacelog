"""Out-of-sample terrain-error stress evaluation for selected rover routes.

NASA's published slope-error rasters are RMS error products. The code below
uses those rasters as spatially varying error *scales* in explicitly assumed
Gaussian/Laplace perturbation experiments. Results are exceedance fractions
under these assumptions, not calibrated accident or traversability probabilities.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from .terrain import TerrainGrid


def _standardized_error_field(
    rng: np.random.Generator,
    shape: tuple[int, int],
    pixel_size_x_m: float,
    pixel_size_y_m: float,
    correlation_length_m: float,
    distribution: str,
) -> np.ndarray:
    if distribution == "gaussian":
        white = rng.normal(0.0, 1.0, size=shape)
    elif distribution == "laplace":
        # Laplace with unit variance: scale = 1/sqrt(2).
        white = rng.laplace(0.0, 1.0 / math.sqrt(2.0), size=shape)
    else:
        raise ValueError("distribution must be 'gaussian' or 'laplace'")
    if correlation_length_m > 0:
        sigma_y = max(0.01, correlation_length_m / max(pixel_size_y_m, 1e-9))
        sigma_x = max(0.01, correlation_length_m / max(pixel_size_x_m, 1e-9))
        field = gaussian_filter(white, sigma=(sigma_y, sigma_x), mode="reflect")
    else:
        field = white
    sd = float(np.nanstd(field))
    if not np.isfinite(sd) or sd <= 1e-12:
        raise RuntimeError("Could not standardize random terrain-error field")
    field = (field - float(np.nanmean(field))) / sd
    return field


def evaluate_selected_routes(
    schedule: pd.DataFrame,
    routes_by_cargo: dict[str, list[dict]],
    terrain: TerrainGrid,
    n_scenarios: int = 500,
    seed: int = 20261223,
    slope_limit_deg: float = 15.0,
    rms_scale: float = 1.0,
    correlation_length_m: float = 0.0,
    distribution: str = "gaussian",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate whether sampled local slope exceeds a configured threshold.

    Same spatial error field is applied to every selected route in a scenario,
    preserving common spatial realizations and route overlap. Error scale is
    ``rms_scale * source_slope_RMS``. Correlation length and distribution are
    assumptions for sensitivity analysis; they are not inferred from RMS data.
    """
    if terrain.is_synthetic not in (True, False):
        raise ValueError("Terrain provenance flag must be explicit")
    if n_scenarios <= 0 or rms_scale < 0 or correlation_length_m < 0:
        raise ValueError("Invalid terrain uncertainty experiment configuration")
    if not np.isfinite(terrain.slope_deg).any() or not np.isfinite(terrain.slope_sigma_deg).any():
        raise ValueError("Terrain slope and slope RMS error layers are required")

    route_lookup: dict[str, dict[str, dict]] = {}
    for cargo_id, candidates in routes_by_cargo.items():
        route_lookup[str(cargo_id)] = {str(r["route_id"]): r for r in candidates}

    selected = schedule[schedule.route_id.astype(str) != "NONE"].copy()
    if selected.empty:
        raise ValueError("No selected routes in schedule")
    selected_paths: dict[str, list[tuple[int, int]]] = {}
    for row in selected.itertuples(index=False):
        choices = route_lookup.get(str(row.cargo_id), {})
        if str(row.route_id) not in choices:
            raise ValueError(f"Could not find route {row.route_id} for cargo {row.cargo_id}")
        path = choices[str(row.route_id)].get("path_rc")
        if not path:
            raise ValueError(f"Route {row.route_id} for {row.cargo_id} has no path_rc")
        selected_paths[str(row.cargo_id)] = [(int(r), int(c)) for r, c in path]

    rng = np.random.default_rng(seed)
    trial_rows = []
    route_exceed_counts = {cid: 0 for cid in selected_paths}
    cell_exceed_counts = {cid: 0 for cid in selected_paths}
    cell_counts = {cid: 0 for cid in selected_paths}
    max_slope_samples = {cid: [] for cid in selected_paths}

    slope = terrain.slope_deg
    rms = terrain.slope_sigma_deg
    for scenario_id in range(n_scenarios):
        field = _standardized_error_field(
            rng, terrain.shape, terrain.pixel_size_x_m, terrain.pixel_size_y_m,
            correlation_length_m, distribution,
        )
        error_map = field * np.nan_to_num(rms, nan=0.0) * rms_scale
        realized = slope + error_map
        for cargo_id, path in selected_paths.items():
            rr = np.asarray([p[0] for p in path], dtype=int)
            cc = np.asarray([p[1] for p in path], dtype=int)
            path_values = realized[rr, cc]
            valid = np.isfinite(path_values)
            if not np.all(valid):
                # Missing terrain error is not silently treated as a safe cell.
                route_exceed = True
                max_value = float("nan")
                n_exceed = int((~valid).sum())
            else:
                max_value = float(np.max(path_values))
                n_exceed = int(np.sum(path_values > slope_limit_deg))
                route_exceed = bool(n_exceed > 0)
            route_exceed_counts[cargo_id] += int(route_exceed)
            cell_exceed_counts[cargo_id] += n_exceed
            cell_counts[cargo_id] += len(path)
            max_slope_samples[cargo_id].append(max_value)
            trial_rows.append({
                "scenario": scenario_id,
                "cargo_id": cargo_id,
                "max_sampled_slope_deg": max_value,
                "cells_exceeding_limit": n_exceed,
                "path_cells": len(path),
                "route_has_any_exceedance": int(route_exceed),
                "slope_limit_deg": slope_limit_deg,
                "rms_scale_assumption": rms_scale,
                "correlation_length_m_assumption": correlation_length_m,
                "error_distribution_assumption": distribution,
            })

    summary_rows = []
    for cargo_id in selected_paths:
        maxima = np.asarray(max_slope_samples[cargo_id], dtype=float)
        exceed_fraction = route_exceed_counts[cargo_id] / n_scenarios
        summary_rows.append({
            "cargo_id": cargo_id,
            "selected_route_id": str(selected.loc[selected.cargo_id.astype(str) == cargo_id, "route_id"].iloc[0]),
            "n_scenarios": n_scenarios,
            "route_any_cell_exceedance_fraction": exceed_fraction,
            "mean_exceeding_cell_fraction": cell_exceed_counts[cargo_id] / max(1, cell_counts[cargo_id]),
            "median_sampled_max_slope_deg": float(np.nanmedian(maxima)),
            "p95_sampled_max_slope_deg": float(np.nanquantile(maxima, 0.95)),
            "slope_limit_deg": slope_limit_deg,
            "rms_scale_assumption": rms_scale,
            "correlation_length_m_assumption": correlation_length_m,
            "error_distribution_assumption": distribution,
            "interpretation": "Exceedance fraction under an assumed error field; not a calibrated route-failure or accident probability.",
        })
    return pd.DataFrame(trial_rows), pd.DataFrame(summary_rows)
