from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from lcr_o.terrain import make_synthetic_terrain, find_route, load_nasa_site_layers
from lcr_o.demo import build_demo
from lcr_o.route_scheduler import RouteScenario, solve_route_integrated, default_manifest_v03, enrich_routes
from lcr_o.robustness import monte_carlo_schedule
from lcr_o.validation import validate_schedule


def test_synthetic_fixture_is_explicitly_not_nasa():
    terrain = make_synthetic_terrain()
    assert terrain.is_synthetic is True
    assert terrain.shape == (100, 120)
    assert "synthetic" in terrain.source_name.lower()


def test_uncertainty_aware_route_respects_upper_slope_bound():
    terrain = make_synthetic_terrain()
    a = find_route(terrain, (48, 7), (20, 107), mode="distance_nominal", max_slope_deg=15.0)
    b = find_route(terrain, (48, 7), (20, 107), mode="confidence_priority", max_slope_deg=15.0)
    assert a["max_slope_deg"] <= 15.0
    assert a["max_slope_ucb_deg"] > 15.0
    assert b["max_slope_ucb_deg"] <= 15.0
    assert a["path_rc"] != b["path_rc"]


def test_nasa_geotiff_loader_reads_window_and_aligned_layers(tmp_path):
    transform = from_origin(1000, 2000, 5, 5)
    crs = "EPSG:3031"
    arrays = {
        "dem": np.arange(600, dtype=np.float32).reshape(20, 30),
        "slope": np.full((20, 30), 4.0, dtype=np.float32),
        "sigma": np.full((20, 30), 0.5, dtype=np.float32),
        "zerr": np.full((20, 30), 0.4, dtype=np.float32),
        "count": np.full((20, 30), 8.0, dtype=np.float32),
    }
    paths = {}
    for key, arr in arrays.items():
        path = tmp_path / f"{key}.tif"
        with rasterio.open(path, "w", driver="GTiff", height=20, width=30,
                           count=1, dtype="float32", crs=crs,
                           transform=transform, nodata=-9999) as dst:
            dst.write(arr, 1)
        paths[key] = path
    grid = load_nasa_site_layers(paths["dem"], paths["slope"], paths["sigma"],
                                 paths["zerr"], paths["count"],
                                 window=(2, 3, 10, 12), max_dimension=8)
    assert grid.is_synthetic is False
    assert grid.shape[1] == 8
    assert grid.shape[0] <= 8
    assert grid.pixel_size_x_m > 5
    assert grid.crs == crs
    x, y = grid.xy(0, 0)
    assert x > 1015 and y < 1990


def test_nasa_loader_rejects_misaligned_optional_layer(tmp_path):
    transform = from_origin(1000, 2000, 5, 5)
    crs = "EPSG:3031"
    paths = []
    for idx, (name, tr) in enumerate([
        ("dem", transform), ("slope", transform), ("sigma", transform),
        ("zerr", from_origin(1001, 2000, 5, 5))
    ]):
        path = tmp_path / f"{name}.tif"
        with rasterio.open(path, "w", driver="GTiff", height=10, width=10,
                           count=1, dtype="float32", crs=crs,
                           transform=tr, nodata=-9999) as dst:
            dst.write(np.ones((10, 10), dtype=np.float32), 1)
        paths.append(path)
    with pytest.raises(ValueError, match="Elevation-uncertainty"):
        load_nasa_site_layers(paths[0], paths[1], paths[2], paths[3], max_dimension=10)


def test_milp_schedule_passes_independent_feasibility_checker(tmp_path):
    scenario = RouteScenario()
    _, manifest, _, routes, _ = build_demo(tmp_path, scenario)
    schedule, metrics = solve_route_integrated(manifest, routes, scenario)
    violations = validate_schedule(schedule, manifest, scenario)
    assert violations.empty, violations.to_string(index=False)
    assert metrics["ready_mass_kg"] > 0
    assert "Optimal" in metrics["solver_stage1"]
    assert "Optimal" in metrics["solver_stage2"]
    assert "Optimal" in metrics["solver_stage3"]


def test_hard_confidence_schedule_passes_slope_checker(tmp_path):
    from dataclasses import replace
    scenario = replace(RouteScenario(), require_confidence_feasibility=True)
    _, manifest, _, routes, _ = build_demo(tmp_path, scenario)
    schedule, _ = solve_route_integrated(manifest, routes, scenario)
    violations = validate_schedule(schedule, manifest, scenario)
    assert violations.empty, violations.to_string(index=False)


def test_monte_carlo_is_reproducible_and_marks_unscheduled_cargo(tmp_path):
    scenario = RouteScenario()
    _, manifest, _, routes, _ = build_demo(tmp_path, scenario)
    schedule, _ = solve_route_integrated(manifest, routes, scenario)
    a, cargo_a, _ = monte_carlo_schedule(schedule, manifest, n_scenarios=30, seed=7)
    b, cargo_b, _ = monte_carlo_schedule(schedule, manifest, n_scenarios=30, seed=7)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(cargo_a, cargo_b)
    not_scheduled = cargo_a[cargo_a.status == "NOT SCHEDULED"]
    if not not_scheduled.empty:
        assert not_scheduled.scenarios.eq(0).all()
        assert not not_scheduled.readiness_probability_under_assumptions.notna().any()


def test_downsampling_preserves_local_hazard_and_low_support(tmp_path):
    transform = from_origin(0, 40, 5, 5)
    crs = "EPSG:3031"
    dem = np.zeros((8, 8), dtype=np.float32)
    slope = np.full((8, 8), 3.0, dtype=np.float32)
    sigma = np.full((8, 8), 0.2, dtype=np.float32)
    zerr = np.full((8, 8), 0.1, dtype=np.float32)
    count = np.full((8, 8), 8.0, dtype=np.float32)
    slope[1, 1] = 28.0       # isolated steep cell in the upper-left 4x4 block
    sigma[1, 1] = 2.8
    count[1, 1] = 0.0       # unsupported pixel in the same block
    paths = []
    for name, arr in [("dem", dem), ("slope", slope), ("sigma", sigma), ("zerr", zerr), ("count", count)]:
        path = tmp_path / f"{name}.tif"
        with rasterio.open(path, "w", driver="GTiff", height=8, width=8,
                           count=1, dtype="float32", crs=crs,
                           transform=transform, nodata=-9999) as dst:
            dst.write(arr, 1)
        paths.append(path)
    grid = load_nasa_site_layers(paths[0], paths[1], paths[2], paths[3], paths[4], max_dimension=2)
    assert grid.shape == (2, 2)
    assert grid.slope_deg[0, 0] == pytest.approx(28.0)
    assert grid.slope_sigma_deg[0, 0] == pytest.approx(2.8)
    assert grid.data_count[0, 0] == pytest.approx(0.0)


def test_rover_payload_capacity_is_enforced(tmp_path):
    scenario = RouteScenario(rover_capacity_kg=100.0)
    _, manifest, _, routes, _ = build_demo(tmp_path, scenario)
    one = manifest.iloc[[0]].copy()
    one.loc[:, "mass_kg"] = 101.0
    route_one = {str(one.iloc[0].cargo_id): routes[str(one.iloc[0].cargo_id)]}
    schedule, _ = solve_route_integrated(one, route_one, scenario)
    assert schedule.iloc[0].route_id == "NONE"
    assert schedule.iloc[0].status == "NOT SCHEDULED"


def test_monte_carlo_is_independent_of_optimizer_route_risk_score(tmp_path):
    from lcr_o.robustness import generate_scenario_bank
    scenario = RouteScenario()
    _, manifest, _, routes, _ = build_demo(tmp_path, scenario)
    schedule, _ = solve_route_integrated(manifest, routes, scenario)
    bank = generate_scenario_bank(manifest, n_scenarios=40, seed=123)
    a = schedule.copy()
    b = schedule.copy()
    b["route_risk_index"] = 99999.0
    trials_a, _, _ = monte_carlo_schedule(a, manifest, scenario_bank=bank,
                                          route_hazard_rate_per_km=0.005)
    trials_b, _, _ = monte_carlo_schedule(b, manifest, scenario_bank=bank,
                                          route_hazard_rate_per_km=0.005)
    pd.testing.assert_frame_equal(trials_a, trials_b)


def test_terrain_uncertainty_evaluation_is_reproducible(tmp_path):
    from lcr_o.terrain_uncertainty import evaluate_selected_routes
    scenario = RouteScenario()
    terrain, manifest, _, routes, _ = build_demo(tmp_path, scenario)
    schedule, _ = solve_route_integrated(manifest, routes, scenario)
    a_trials, a_summary = evaluate_selected_routes(
        schedule, routes, terrain, n_scenarios=20, seed=77,
        slope_limit_deg=15.0, rms_scale=1.0, correlation_length_m=50.0,
        distribution="gaussian")
    b_trials, b_summary = evaluate_selected_routes(
        schedule, routes, terrain, n_scenarios=20, seed=77,
        slope_limit_deg=15.0, rms_scale=1.0, correlation_length_m=50.0,
        distribution="gaussian")
    pd.testing.assert_frame_equal(a_trials, b_trials)
    pd.testing.assert_frame_equal(a_summary, b_summary)
    assert a_summary.route_any_cell_exceedance_fraction.between(0, 1).all()
    assert a_summary.interpretation.str.contains("not a calibrated").all()


def test_terrain_start_cell_must_obey_slope_limit():
    from lcr_o.terrain import TerrainGrid
    slope = np.array([[30.0, 1.0], [1.0, 1.0]], dtype=float)
    grid = TerrainGrid(
        elevation_m=np.zeros((2, 2)), slope_deg=slope,
        slope_sigma_deg=np.zeros((2, 2)), elevation_sigma_m=np.zeros((2, 2)),
        data_count=np.ones((2, 2)), pixel_size_x_m=5.0, pixel_size_y_m=5.0,
    )
    with pytest.raises(RuntimeError, match="Start cell"):
        find_route(grid, (0, 0), (1, 1), mode="distance_nominal", max_slope_deg=15.0)


def test_diagonal_route_cannot_cut_between_blocked_cells():
    from lcr_o.terrain import TerrainGrid
    slope = np.array([[1.0, 30.0], [30.0, 1.0]], dtype=float)
    grid = TerrainGrid(
        elevation_m=np.zeros((2, 2)), slope_deg=slope,
        slope_sigma_deg=np.zeros((2, 2)), elevation_sigma_m=np.zeros((2, 2)),
        data_count=np.ones((2, 2)), pixel_size_x_m=5.0, pixel_size_y_m=5.0,
    )
    with pytest.raises(RuntimeError, match="No feasible route"):
        find_route(grid, (0, 0), (1, 1), mode="distance_nominal", max_slope_deg=15.0)


def test_missing_support_layer_is_not_imputed_as_safe(tmp_path):
    from lcr_o.terrain import TerrainGrid, find_route
    from lcr_o.route_scheduler import enrich_routes
    terrain = make_synthetic_terrain()
    terrain.data_count[:] = np.nan
    route = find_route(terrain, (48, 7), (20, 107), mode="distance_nominal")
    assert np.isnan(route["unsupported_pixels_pct"])
    manifest = default_manifest_v03().iloc[[0]]
    enriched = enrich_routes({str(manifest.iloc[0].cargo_id): [route]}, manifest, RouteScenario())
    assert not enriched[str(manifest.iloc[0].cargo_id)][0]["support_data_available"]
    assert np.isnan(enriched[str(manifest.iloc[0].cargo_id)][0]["risk_index"])


def test_shared_rover_queue_delays_following_sortie():
    from lcr_o.robustness import monte_carlo_schedule
    manifest = pd.DataFrame([
        {"cargo_id": "A", "destination": "N", "mass_kg": 10.0, "release_h": 0.0,
         "use_h": 60.0, "max_unpowered_h": 60.0},
        {"cargo_id": "B", "destination": "N", "mass_kg": 10.0, "release_h": 0.0,
         "use_h": 60.0, "max_unpowered_h": 60.0},
    ])
    schedule = pd.DataFrame([
        {"cargo_id": "A", "destination": "N", "route_id": "r", "departure_h": 0.0,
         "travel_h": 10.0, "distance_km": 1.0, "mass_kg": 10.0, "use_h": 60.0,
         "stage_power_slots_h": "", "destination_power_slots_h": ""},
        {"cargo_id": "B", "destination": "N", "route_id": "r", "departure_h": 0.0,
         "travel_h": 10.0, "distance_km": 1.0, "mass_kg": 10.0, "use_h": 60.0,
         "stage_power_slots_h": "", "destination_power_slots_h": ""},
    ])
    bank = [{
        "scenario": 0,
        "outages": {"__STAGING__": None, "N": None},
        "cargo_draws": {
            "A": {"travel_multiplier": 1.0, "route_uniform": 0.0, "rover_uniform": 1.0, "repair_delay_h": 0.0},
            "B": {"travel_multiplier": 1.0, "route_uniform": 0.0, "rover_uniform": 1.0, "repair_delay_h": 0.0},
        },
    }]
    trials, _, summary = monte_carlo_schedule(
        schedule, manifest, scenario_bank=bank, route_hazard_rate_per_km=0.0,
        rover_count=1, turnaround_h=4.0, rover_failure_probability=0.0,
        time_step_h=2.0,
    )
    assert summary["mean_rover_queue_delay_h"] == pytest.approx(24.0)
    assert trials.iloc[0].ready_mass_kg == pytest.approx(20.0)


def test_raster_bundle_audit_checks_provenance_and_alignment(tmp_path):
    from rasterio.transform import from_origin
    from lcr_o.provenance import audit_raster_bundle
    transform = from_origin(1000, 2000, 5, 5)
    crs = "EPSG:3031"
    arrays = {
        "dem": np.full((4, 5), 10.0, dtype=np.float32),
        "slope": np.full((4, 5), 4.0, dtype=np.float32),
        "slope_rms": np.full((4, 5), 1.0, dtype=np.float32),
        "elevation_rms": np.full((4, 5), 0.3, dtype=np.float32),
        "count": np.full((4, 5), 8.0, dtype=np.float32),
    }
    paths = {}
    for key, array in arrays.items():
        path = tmp_path / f"{key}.tif"
        with rasterio.open(path, "w", driver="GTiff", height=4, width=5,
                           count=1, dtype="float32", crs=crs,
                           transform=transform, nodata=-9999) as dst:
            dst.write(array, 1)
        paths[key] = path
    report = audit_raster_bundle(paths, expected_pixel_size_m=5.0)
    assert report["status"] == "PASS"
    assert all(len(v["sha256"]) == 64 for v in report["layers"].values())


def test_raster_bundle_audit_detects_transform_mismatch(tmp_path):
    from rasterio.transform import from_origin
    from lcr_o.provenance import audit_raster_bundle
    crs = "EPSG:3031"
    paths = {}
    for key, transform in [
        ("dem", from_origin(1000, 2000, 5, 5)),
        ("slope", from_origin(1000, 2000, 5, 5)),
        ("slope_rms", from_origin(1001, 2000, 5, 5)),
    ]:
        path = tmp_path / f"{key}.tif"
        with rasterio.open(path, "w", driver="GTiff", height=4, width=5,
                           count=1, dtype="float32", crs=crs,
                           transform=transform, nodata=-9999) as dst:
            dst.write(np.ones((4, 5), dtype=np.float32), 1)
        paths[key] = path
    report = audit_raster_bundle(paths, expected_pixel_size_m=5.0)
    assert report["status"] == "FAIL"
    assert any("transform differs" in e for e in report["errors"])


def test_clone_error_raster_builds_clone_slope_and_evaluates_ensemble(tmp_path):
    from lcr_o.clone_ensemble import load_clone_slope_grid, evaluate_clone_ensemble
    transform = from_origin(0, 50, 5, 5)
    crs = "EPSG:3031"
    rows, cols = np.mgrid[0:10, 0:10]
    dem = (0.02 * cols * 5).astype(np.float32)  # nominal planar slope ~1.15 deg
    err = np.zeros((10, 10), dtype=np.float32)
    err[4, 5] = 4.0  # one spatially localized error realization feature
    dem_path = tmp_path / "nominal_dem.tif"
    err_path = tmp_path / "clone_0001_err.tif"
    for path, arr in [(dem_path, dem), (err_path, err)]:
        with rasterio.open(path, "w", driver="GTiff", height=10, width=10,
                           count=1, dtype="float32", crs=crs,
                           transform=transform, nodata=-9999) as dst:
            dst.write(arr, 1)

    nominal_slope = __import__("lcr_o.clone_ensemble", fromlist=["slope_from_dem"]).slope_from_dem(dem, 5, 5)
    clone_slope, metadata = load_clone_slope_grid(dem_path, err_path)
    assert np.nanmax(clone_slope) > np.nanmax(nominal_slope)
    assert metadata["clone_construction"].startswith("nominal DEM + published clone error")

    schedule = pd.DataFrame([{
        "cargo_id": "C1", "route_id": "r1", "departure_h": 0.0,
    }])
    routes = {"C1": [{"route_id": "r1", "path_rc": [(4, 4), (4, 5), (4, 6)]}]}
    trials, summary = evaluate_clone_ensemble(
        schedule, routes, dem_path, [err_path], slope_limit_deg=10.0
    )
    assert len(trials) == 1
    assert len(summary) == 1
    assert summary[0]["n_clones"] == 1
    assert 0.0 <= summary[0]["ensemble_route_exceedance_fraction"] <= 1.0
    assert "not a calibrated probability" in summary[0]["interpretation"]


def test_clone_error_loader_rejects_misaligned_affine(tmp_path):
    from lcr_o.clone_ensemble import load_clone_slope_grid
    crs = "EPSG:3031"
    a = tmp_path / "dem.tif"
    b = tmp_path / "err.tif"
    for path, transform in [
        (a, from_origin(0, 50, 5, 5)),
        (b, from_origin(5, 50, 5, 5)),
    ]:
        with rasterio.open(path, "w", driver="GTiff", height=10, width=10,
                           count=1, dtype="float32", crs=crs,
                           transform=transform, nodata=-9999) as dst:
            dst.write(np.zeros((10, 10), dtype=np.float32), 1)
    with pytest.raises(ValueError, match="affine transforms differ"):
        load_clone_slope_grid(a, b)


def test_clone_ensemble_rejects_empty_input(tmp_path):
    from lcr_o.clone_ensemble import evaluate_clone_ensemble
    schedule = pd.DataFrame([{"cargo_id": "C1", "route_id": "r1"}])
    routes = {"C1": [{"route_id": "r1", "path_rc": [(0, 0), (0, 1)]}]}
    with pytest.raises(ValueError, match="No clone-error rasters"):
        evaluate_clone_ensemble(schedule, routes, tmp_path / "none.tif", [], slope_limit_deg=10)


def test_derived_slope_matches_reference_plane(tmp_path):
    from lcr_o.clone_ensemble import compare_derived_slope_to_reference
    transform = from_origin(0, 40, 5, 5)
    crs = "EPSG:3031"
    rows, cols = np.mgrid[0:8, 0:8]
    dem = (0.1 * cols * 5).astype(np.float32)
    expected = np.full((8, 8), np.degrees(np.arctan(0.1)), dtype=np.float32)
    dem_path = tmp_path / "plane_dem.tif"
    slope_path = tmp_path / "plane_slope.tif"
    for path, arr in [(dem_path, dem), (slope_path, expected)]:
        with rasterio.open(path, "w", driver="GTiff", height=8, width=8,
                           count=1, dtype="float32", crs=crs,
                           transform=transform, nodata=-9999) as dst:
            dst.write(arr, 1)
    result = compare_derived_slope_to_reference(dem_path, slope_path)
    assert result["n_valid_pixels"] == 64
    assert result["mae_deg"] < 1e-5
    assert result["rmse_deg"] < 1e-5
