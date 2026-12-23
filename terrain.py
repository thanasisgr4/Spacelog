"""Terrain ingestion and uncertainty-aware lunar surface routing for LCR-O v0.3+.

NASA layers are supported through GeoTIFF ingestion. The included demonstration
terrain is synthetic and is never represented as NASA data.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import heapq
import math
import numpy as np
import pandas as pd

try:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window
except Exception:  # optional until a real GeoTIFF is loaded
    rasterio = None
    Resampling = None
    Window = None


@dataclass
class TerrainGrid:
    elevation_m: np.ndarray
    slope_deg: np.ndarray
    slope_sigma_deg: np.ndarray
    elevation_sigma_m: np.ndarray
    data_count: np.ndarray
    pixel_size_x_m: float
    pixel_size_y_m: float
    x_origin_m: float = 0.0
    y_origin_m: float = 0.0
    crs: str = "LOCAL_SYNTHETIC_LUNAR_GRID"
    is_synthetic: bool = True
    source_name: str = "synthetic demo terrain"

    @property
    def shape(self):
        return self.elevation_m.shape

    def xy(self, row: int, col: int) -> tuple[float, float]:
        x = self.x_origin_m + (col + 0.5) * self.pixel_size_x_m
        y = self.y_origin_m - (row + 0.5) * self.pixel_size_y_m
        return float(x), float(y)


def make_synthetic_terrain(rows: int = 100, cols: int = 120, pixel_m: float = 50.0,
                           seed: int = 23) -> TerrainGrid:
    """Create a deliberately challenging, clearly synthetic terrain fixture."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:rows, 0:cols]
    x = xx * pixel_m
    y = yy * pixel_m
    # Broad undulation + a steep north-south ridge with two synthetic crossing
    # saddles. This produces a meaningful choice between a shorter, less certain
    # northern saddle and a longer, better-supported southern saddle.
    broad = 12*np.sin(x/260) + 8*np.cos(y/310) + 5*np.sin((x+y)/420)
    ridge_envelope = 1.0 - 0.96*np.exp(-((yy-12)/8.5)**2) - 0.97*np.exp(-((yy-88)/9.0)**2)
    ridge_envelope = np.clip(ridge_envelope, 0.02, 1.0)
    ridge = 118*np.exp(-((xx-58)/3.1)**2) * ridge_envelope
    crater_r = np.sqrt(((xx-82)/1.0)**2 + ((yy-68)/1.0)**2)
    crater = -34*np.exp(-((crater_r-13)/3.2)**2) + 8*np.exp(-((crater_r-18)/2.5)**2)
    noise = rng.normal(0, 0.55, size=(rows, cols))
    elev = broad + ridge + crater + noise
    gy, gx = np.gradient(elev, pixel_m, pixel_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    # Confidence deliberately degrades near the northern saddle and the crater rim.
    sigma = 0.45 + 1.55*np.exp(-((xx-58)/8)**2 - ((yy-12)/10)**2)
    sigma += 1.15*np.exp(-((crater_r-13)/6)**2)
    sigma += 0.35*np.exp(-((xx-37)/10)**2 - ((yy-44)/19)**2)
    sigma = np.clip(sigma, 0.30, 3.8)
    elev_sigma = 0.25 + 0.75*(sigma/3.8)
    count = np.clip(8 - 1.8*sigma + rng.normal(0, 0.35, size=(rows, cols)), 0, None)
    return TerrainGrid(elev, slope, sigma, elev_sigma, count,
                       pixel_m, pixel_m, -1200.0, 900.0,
                       "LOCAL_SYNTHETIC_LUNAR_GRID", True,
                       f"synthetic DEM fixture (seed={seed})")


def _read_layer(path: str | Path, window=None, out_shape=None, resampling=None):
    if rasterio is None:
        raise ImportError("rasterio is required to ingest NASA GeoTIFF layers. Install rasterio.")
    from rasterio.warp import reproject
    with rasterio.open(path) as ds:
        method = resampling if resampling is not None else Resampling.bilinear
        if window is None:
            source = ds.read(1, masked=True).filled(np.nan).astype(np.float32)
            src_transform = ds.transform
        else:
            row_off, col_off, height, width = window
            win = Window(col_off, row_off, width, height)
            source = ds.read(1, window=win, masked=True).filled(np.nan).astype(np.float32)
            src_transform = rasterio.windows.transform(win, ds.transform)
        if out_shape is None or tuple(source.shape) == tuple(out_shape):
            return source.astype(float), src_transform, ds.crs, ds.nodata
        if ds.crs is None:
            raise ValueError(f"GeoTIFF {path} has no CRS; resampling requires a defined CRS.")
        out_h, out_w = int(out_shape[0]), int(out_shape[1])
        scale_x = source.shape[1] / out_w
        scale_y = source.shape[0] / out_h
        dst_transform = src_transform * rasterio.Affine.scale(scale_x, scale_y)
        destination = np.full((out_h, out_w), np.nan, dtype=np.float32)
        reproject(
            source=source,
            destination=destination,
            src_transform=src_transform,
            src_crs=ds.crs,
            dst_transform=dst_transform,
            dst_crs=ds.crs,
            src_nodata=np.nan,
            dst_nodata=np.nan,
            resampling=method,
            init_dest_nodata=True,
        )
        return destination.astype(float), dst_transform, ds.crs, ds.nodata


def load_nasa_site_layers(dem_path: str | Path, slope_path: str | Path,
                          slope_sigma_path: str | Path,
                          elevation_sigma_path: str | Path | None = None,
                          count_path: str | Path | None = None,
                          window: tuple[int, int, int, int] | None = None,
                          max_dimension: int = 220) -> TerrainGrid:
    """Load NASA PGDA site layers; expects layers on the same pixel grid.

    window is (row_off, col_off, height, width), useful for a local study area.
    """
    if rasterio is None:
        raise ImportError("Install rasterio to read NASA GeoTIFF files.")
    with rasterio.open(dem_path) as ds:
        if window is None:
            r0, c0, h, w = 0, 0, ds.height, ds.width
        else:
            r0, c0, h, w = window
        factor = max(1.0, h/max_dimension, w/max_dimension)
        out_h, out_w = int(math.ceil(h/factor)), int(math.ceil(w/factor))
    # Downsampling policy is deliberately layer-specific. Elevation is a
    # continuous field (bilinear), while hazards use conservative aggregation:
    # maximum slope/uncertainty and minimum support count. This avoids smoothing
    # away a local steep cell or weakly supported map patch in a coarse grid.
    dem, tr, crs, _ = _read_layer(dem_path, window, (out_h, out_w), Resampling.bilinear)
    slope, tr_s, crs_s, _ = _read_layer(slope_path, window, (out_h, out_w), Resampling.max)
    slope_sig, tr_ss, crs_ss, _ = _read_layer(slope_sigma_path, window, (out_h, out_w), Resampling.max)
    if not (dem.shape == slope.shape == slope_sig.shape and
            np.allclose(tuple(tr)[:6], tuple(tr_s)[:6]) and
            np.allclose(tuple(tr)[:6], tuple(tr_ss)[:6]) and
            str(crs) == str(crs_s) == str(crs_ss)):
        raise ValueError("NASA DEM/slope/error layers are not aligned (shape, transform or CRS). Reproject/resample them to a common grid before loading.")
    if elevation_sigma_path:
        elev_sig, tr_e, crs_e, _ = _read_layer(elevation_sigma_path, window, (out_h, out_w), Resampling.max)
        if not (dem.shape == elev_sig.shape and np.allclose(tuple(tr)[:6], tuple(tr_e)[:6]) and str(crs) == str(crs_e)):
            raise ValueError("Elevation-uncertainty layer is not aligned with the DEM.")
    else:
        elev_sig = np.full_like(dem, np.nan)
    if count_path:
        counts, tr_c, crs_c, _ = _read_layer(count_path, window, (out_h, out_w), Resampling.min)
        if not (dem.shape == counts.shape and np.allclose(tuple(tr)[:6], tuple(tr_c)[:6]) and str(crs) == str(crs_c)):
            raise ValueError("Data-count layer is not aligned with the DEM.")
    else:
        counts = np.full_like(dem, np.nan)
    px = abs(float(tr.a)); py = abs(float(tr.e))
    # Basic metadata/value sanity checks. NASA PGDA documents slope and slope
    # RMS error in degrees, elevation and elevation RMS error in metres, and
    # LDEC as a non-negative LOLA-return count.
    if np.isfinite(slope).any() and ((np.nanmin(slope) < 0.0) or (np.nanmax(slope) > 90.0)):
        raise ValueError("Slope raster contains values outside the physical [0, 90] degree range.")
    if np.isfinite(slope_sig).any() and (np.nanmin(slope_sig) < 0.0):
        raise ValueError("Slope RMS-error raster contains negative values.")
    if np.isfinite(elev_sig).any() and (np.nanmin(elev_sig) < 0.0):
        raise ValueError("Elevation RMS-error raster contains negative values.")
    if np.isfinite(counts).any() and (np.nanmin(counts) < 0.0):
        raise ValueError("LOLA data-count raster contains negative values.")
    valid = np.isfinite(dem) & np.isfinite(slope) & np.isfinite(slope_sig)
    if not valid.any():
        raise ValueError("The selected raster window has no jointly valid DEM/slope/slope-error cells.")
    for arr in (dem, slope, slope_sig):
        arr[~valid] = np.nan
    return TerrainGrid(dem, slope, slope_sig, elev_sig, counts, px, py,
                       float(tr.c), float(tr.f), str(crs), False,
                       f"NASA PGDA GeoTIFFs: {Path(dem_path).name}")


def _edge_metrics(terrain: TerrainGrid, r: int, c: int, rr: int, cc: int,
                  rms_buffer_factor: float, max_slope_deg: float):
    slope = float(terrain.slope_deg[rr, cc])
    sigma = float(terrain.slope_sigma_deg[rr, cc])
    if not np.isfinite(slope) or not np.isfinite(sigma):
        return None
    upper = slope + rms_buffer_factor*sigma
    if upper > max_slope_deg:
        return None
    distance = math.hypot((cc-c)*terrain.pixel_size_x_m,
                          (rr-r)*terrain.pixel_size_y_m)
    return distance, slope, sigma, upper


def find_route(terrain: TerrainGrid, start: tuple[int, int], goal: tuple[int, int],
               mode: str = "confidence_shortest", max_slope_deg: float = 15.0,
               z_confidence: float | None = None, uncertainty_weight: float = 0.8,
               slope_weight: float = 0.25, rms_buffer_factor: float = 1.0) -> dict:
    """Dijkstra route using nominal or RMS-buffered slope feasibility.

    ``slope_sigma_deg`` is retained as a legacy field name but NASA's source
    product is an RMS error layer, not automatically a calibrated standard
    deviation. Therefore ``rms_buffer_factor`` is an engineering stress buffer,
    not a confidence level or a probability statement. ``z_confidence`` is a
    backwards-compatible alias and should not be used in new experiments.
    """
    buffer_factor = float(rms_buffer_factor if z_confidence is None else z_confidence)
    if buffer_factor < 0:
        raise ValueError("RMS buffer factor must be non-negative.")
    rows, cols = terrain.shape
    for p in (start, goal):
        if not (0 <= p[0] < rows and 0 <= p[1] < cols):
            raise ValueError(f"Grid point {p} outside terrain map {terrain.shape}.")
    aliases = {"rms_buffered_shortest": "confidence_shortest",
               "rms_buffered_priority": "confidence_priority"}
    mode = aliases.get(mode, mode)
    if mode not in {"distance_nominal", "confidence_shortest", "confidence_priority"}:
        raise ValueError("Unknown route mode.")
    # The start cell is part of the traversed path and must satisfy the same
    # feasibility rule as every subsequent cell.
    start_slope = float(terrain.slope_deg[start])
    start_rms = float(terrain.slope_sigma_deg[start])
    if not np.isfinite(start_slope) or not np.isfinite(start_rms):
        raise RuntimeError("Start cell has missing slope or slope-error data.")
    start_governing = start_slope if mode == "distance_nominal" else start_slope + buffer_factor * start_rms
    if start_governing > max_slope_deg:
        raise RuntimeError("Start cell violates the selected slope-feasibility rule.")
    dist = np.full((rows, cols), np.inf)
    prev = {}
    dist[start] = 0.0
    heap = [(0.0, start[0], start[1])]
    dirs = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    while heap:
        cost, r, c = heapq.heappop(heap)
        if cost != dist[r,c]:
            continue
        if (r,c) == goal:
            break
        for dr,dc in dirs:
            rr,cc=r+dr,c+dc
            if not (0<=rr<rows and 0<=cc<cols):
                continue
            slope=float(terrain.slope_deg[rr,cc]); sig=float(terrain.slope_sigma_deg[rr,cc])
            if not np.isfinite(slope) or not np.isfinite(sig):
                continue
            if mode == "distance_nominal":
                feasible = slope <= max_slope_deg
                governing = slope
            else:
                governing = slope + buffer_factor*sig
                feasible = governing <= max_slope_deg
            if not feasible:
                continue
            # A diagonal move may not pass between two blocked / unknown
            # orthogonal cells (no corner cutting).
            if dr != 0 and dc != 0:
                side_a = (r + dr, c)
                side_b = (r, c + dc)
                side_ok = True
                for sr, sc in (side_a, side_b):
                    side_slope = float(terrain.slope_deg[sr, sc])
                    side_rms = float(terrain.slope_sigma_deg[sr, sc])
                    if not np.isfinite(side_slope) or not np.isfinite(side_rms):
                        side_ok = False
                        break
                    side_limit_value = side_slope if mode == "distance_nominal" else side_slope + buffer_factor * side_rms
                    if side_limit_value > max_slope_deg:
                        side_ok = False
                        break
                if not side_ok:
                    continue
            d=math.hypot(dc*terrain.pixel_size_x_m, dr*terrain.pixel_size_y_m)
            if mode == "distance_nominal":
                edge=d*(1.0+slope_weight*(slope/max_slope_deg)**2)
            elif mode == "confidence_shortest":
                edge=d*(1.0+slope_weight*(governing/max_slope_deg)**2)
            else:
                support = terrain.data_count[rr,cc]
                support_penalty = 0.0
                if np.isfinite(support):
                    support_penalty = 1.0/(1.0+max(0.0,support))
                edge=d*(1.0+slope_weight*(governing/max_slope_deg)**2+
                        (uncertainty_weight*4.0)*(sig/max_slope_deg)**2+
                        2.0*support_penalty)
            new=cost+edge
            if new < dist[rr,cc]:
                dist[rr,cc]=new; prev[(rr,cc)]=(r,c)
                heapq.heappush(heap,(new,rr,cc))
    if not np.isfinite(dist[goal]):
        raise RuntimeError(f"No feasible route for {mode}; try a larger slope limit or inspect nodata.")
    path=[goal]; cur=goal
    while cur != start:
        cur=prev[cur]; path.append(cur)
    path.reverse()
    cell_slopes=np.array([terrain.slope_deg[r,c] for r,c in path],float)
    cell_sigma=np.array([terrain.slope_sigma_deg[r,c] for r,c in path],float)
    upper=cell_slopes+buffer_factor*cell_sigma
    path_len=0.0
    for (r,c),(rr,cc) in zip(path[:-1],path[1:]):
        path_len+=math.hypot((cc-c)*terrain.pixel_size_x_m,(rr-r)*terrain.pixel_size_y_m)
    support=np.array([terrain.data_count[r,c] for r,c in path],float)
    support_valid=support[np.isfinite(support)]
    unsupported_pct=float(np.mean(support_valid<0.5)*100) if len(support_valid) else float("nan")
    return {
        "route_id": mode, "mode": mode, "path_rc": path,
        "path_length_m": path_len, "path_length_km": path_len/1000,
        "mean_slope_deg": float(np.mean(cell_slopes)),
        "max_slope_deg": float(np.max(cell_slopes)),
        "mean_slope_sigma_deg": float(np.mean(cell_sigma)),
        "max_slope_ucb_deg": float(np.max(upper)),
        "mean_slope_ucb_deg": float(np.mean(upper)),
        "unsupported_pixels_pct": unsupported_pct,
        "route_cost": float(dist[goal]),
        "rms_buffer_factor": buffer_factor,
        "support_data_available": bool(np.isfinite(support).any()),
        "support_missing_pct": float(np.mean(~np.isfinite(support))*100.0),
    }


def routes_to_dataframe(routes: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{k:v for k,v in r.items() if k!="path_rc"} for r in routes])


def route_to_pixel_csv(terrain: TerrainGrid, route: dict, out_path: str | Path):
    rows=[]
    for idx,(r,c) in enumerate(route["path_rc"]):
        x,y=terrain.xy(r,c)
        rows.append({"sequence":idx,"row":r,"col":c,"x_map_m":x,"y_map_m":y})
    pd.DataFrame(rows).to_csv(out_path,index=False)
