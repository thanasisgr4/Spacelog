"""Raster provenance and alignment audits for the LCR-O research workflow."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import numpy as np
import rasterio


LAYER_KEYS = ("dem", "slope", "slope_rms", "elevation_rms", "count")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_raster_bundle(paths: Mapping[str, str | Path], expected_pixel_size_m: float | None = 5.0) -> dict:
    """Audit dimensions, CRS, affine alignment, resolution, ranges and hashes.

    This checks data integrity and internal consistency. It does not certify
    scientific accuracy of the source product or prove that layers are from the
    claimed NASA release; compare file names/URLs/checksums to the official
    download manifest and cite the PGDA product page separately.
    """
    missing = {"dem", "slope", "slope_rms"} - set(paths)
    if missing:
        raise ValueError(f"Required raster layers missing: {sorted(missing)}")

    layers = {}
    for key, raw_path in paths.items():
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(path)
        with rasterio.open(path) as ds:
            array = ds.read(1, masked=True)
            valid = np.asarray(~array.mask) if np.ma.isMaskedArray(array) else np.isfinite(array)
            values = np.asarray(array.compressed() if np.ma.isMaskedArray(array) else array, dtype=float)
            info = {
                "path": str(path),
                "filename": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "width": ds.width,
                "height": ds.height,
                "crs": str(ds.crs) if ds.crs is not None else None,
                "transform": tuple(float(x) for x in tuple(ds.transform)[:6]),
                "pixel_size_x_m": abs(float(ds.transform.a)),
                "pixel_size_y_m": abs(float(ds.transform.e)),
                "nodata": ds.nodata,
                "dtype": ds.dtypes[0],
                "valid_fraction": float(np.mean(valid)),
                "minimum": float(np.nanmin(values)) if values.size else None,
                "maximum": float(np.nanmax(values)) if values.size else None,
                "units_metadata": ds.units[0] if ds.units else None,
            }
            layers[key] = info

    reference = layers["dem"]
    errors = []
    for key, info in layers.items():
        if key == "dem":
            continue
        if (info["width"], info["height"]) != (reference["width"], reference["height"]):
            errors.append(f"{key}: raster dimensions differ from DEM")
        if info["crs"] != reference["crs"]:
            errors.append(f"{key}: CRS differs from DEM")
        if not np.allclose(info["transform"], reference["transform"], rtol=0, atol=1e-8):
            errors.append(f"{key}: affine transform differs from DEM")
    if reference["crs"] in (None, "None"):
        errors.append("DEM has no CRS")
    if expected_pixel_size_m is not None:
        for axis in ("pixel_size_x_m", "pixel_size_y_m"):
            if abs(reference[axis] - expected_pixel_size_m) > max(0.1, expected_pixel_size_m * 0.02):
                errors.append(f"DEM {axis}={reference[axis]} differs from expected ~{expected_pixel_size_m} m")
    if layers["slope"]["minimum"] is not None and (layers["slope"]["minimum"] < 0 or layers["slope"]["maximum"] > 90):
        errors.append("Slope values outside [0, 90] degrees")
    for key in ("slope_rms", "elevation_rms", "count"):
        if key in layers and layers[key]["minimum"] is not None and layers[key]["minimum"] < 0:
            errors.append(f"{key}: negative values found")
    for key, info in layers.items():
        if info["valid_fraction"] <= 0:
            errors.append(f"{key}: no valid raster cells")
    return {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "reference_layer": "dem",
        "layers": layers,
        "interpretation": "Internal file/alignment/range audit only; not scientific validation or source authenticity certification.",
    }
