"""Independent feasibility checks for LCR-O schedules.

Checks modeled constraints against a returned schedule. This is a software
consistency checker, not a physical validation of lunar hardware models.
"""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from .route_scheduler import RouteScenario

def _power_profile(s,node,n):
    prefix="staging" if node=="stage" else "destination"
    start=s.power_reduction_start_h
    end=start+s.power_reduction_duration_h
    return [getattr(s,prefix+"_power_"+("reduced" if end>start and t*s.time_step_h<end and (t+1)*s.time_step_h>start else "normal")+"_kw") for t in range(n)]



def _slots(value):
    if value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() == "":
        return []
    return [int(round(float(x))) for x in str(value).split(";") if str(x).strip()]


def validate_schedule(schedule: pd.DataFrame, manifest: pd.DataFrame,
                      scenario: RouteScenario) -> pd.DataFrame:
    """Return one row per modeled constraint violation; empty means passes.

    This independently recomputes storage, node power and rover occupancy on
    the discretized model grid. It validates only assumptions represented by
    the current mathematical model.
    """
    required_s = {"cargo_id", "route_id", "departure_h", "arrival_h", "travel_h",
                  "status", "mass_kg", "stage_power_slots_h", "destination_power_slots_h",
                  "unpowered_exposure_h", "max_slope_deg", "max_slope_ucb_deg"}
    required_m = {"cargo_id", "destination", "mass_kg", "release_h", "use_h",
                  "max_unpowered_h", "conditioning_stage_kw", "conditioning_destination_kw"}
    if required_s - set(schedule.columns):
        raise ValueError(f"Schedule missing: {sorted(required_s-set(schedule.columns))}")
    if required_m - set(manifest.columns):
        raise ValueError(f"Manifest missing: {sorted(required_m-set(manifest.columns))}")
    if schedule.cargo_id.astype(str).duplicated().any():
        raise ValueError("Schedule contains duplicate cargo IDs")
    if set(schedule.cargo_id.astype(str)) != set(manifest.cargo_id.astype(str)):
        raise ValueError("Schedule and manifest cargo IDs differ")

    dt = float(scenario.time_step_h)
    n = int(math.ceil(scenario.horizon_h / dt))
    stage_power_cap = _power_profile(scenario, "stage", n)
    dest_power_cap = _power_profile(scenario, "dest", n)
    m = manifest.set_index("cargo_id")
    s = schedule.set_index("cargo_id")
    violations: list[dict] = []

    def flag(code: str, message: str, slot: int | None = None):
        violations.append({"constraint": code, "slot_h": np.nan if slot is None else slot*dt,
                           "message": message})

    # Per-cargo temporal, route, and conditioning limits.
    for cid, row in s.iterrows():
        item = m.loc[cid]
        if str(row.route_id) == "NONE":
            if str(row.status) != "NOT SCHEDULED":
                flag("UNSCHEDULED_STATUS", f"{cid}: route NONE but status is {row.status}")
            continue
        dep = float(row.departure_h); arr = float(row.arrival_h); travel = float(row.travel_h)
        if dep < float(item.release_h) - 1e-8:
            flag("RELEASE_TIME", f"{cid}: departure before release")
        if arr > float(item.use_h) + 1e-8:
            flag("DEADLINE", f"{cid}: arrival after required-use time")
        if abs((arr-dep)-travel) > 1e-8:
            flag("TRAVEL_TIME", f"{cid}: arrival-departure does not equal modeled travel_h")
        if float(item.mass_kg) > float(scenario.rover_capacity_kg) + 1e-8:
            flag("ROVER_PAYLOAD_CAPACITY", f"{cid}: cargo mass exceeds single-trip rover payload capacity")
        if float(row.max_slope_deg) > scenario.max_slope_deg + 1e-8:
            flag("NOMINAL_SLOPE", f"{cid}: nominal max slope exceeds configured limit")
        if scenario.require_confidence_feasibility and float(row.max_slope_ucb_deg) > scenario.max_slope_deg + 1e-8:
            flag("CONFIDENCE_SLOPE", f"{cid}: upper-confidence slope exceeds configured limit")
        if float(row.unpowered_exposure_h) > float(item.max_unpowered_h) + 1e-7:
            flag("UNPOWERED_BUDGET", f"{cid}: modeled unpowered exposure exceeds limit")
        if str(row.status) != "READY":
            flag("SCHEDULED_NOT_READY", f"{cid}: scheduled cargo is not marked READY")

    # Node storage and power constraints on each discrete slot.
    for t in range(n):
        stage_mass = 0.0
        for cid, row in s.iterrows():
            if str(row.route_id) == "NONE":
                continue
            item = m.loc[cid]
            dep = float(row.departure_h)
            if float(item.release_h) <= t*dt < dep:
                stage_mass += float(item.mass_kg)
        if stage_mass > scenario.staging_capacity_kg + 1e-7:
            flag("STAGING_CAPACITY", f"Staging mass {stage_mass:.3f} kg exceeds capacity {scenario.staging_capacity_kg:.3f} kg", t)

        stage_kw = 0.0; dest_kw_total = 0.0; dest_mass: dict[str, float] = {}
        for cid, row in s.iterrows():
            if str(row.route_id) == "NONE":
                continue
            item = m.loc[cid]
            if t*dt in _slots(row.stage_power_slots_h):
                stage_kw += float(item.conditioning_stage_kw)
            if t*dt in _slots(row.destination_power_slots_h):
                dest_kw_total += float(item.conditioning_destination_kw)
            if float(row.arrival_h) <= t*dt < float(item.use_h):
                dest_mass[str(item.destination)] = dest_mass.get(str(item.destination), 0.0) + float(item.mass_kg)
        if stage_kw > stage_power_cap[t] + 1e-7:
            flag("STAGING_POWER", f"Staging demand {stage_kw:.4f} kW exceeds cap {stage_power_cap[t]:.4f} kW", t)
        if dest_kw_total > dest_power_cap[t] + 1e-7:
            flag("DESTINATION_POWER", f"Shared destination demand {dest_kw_total:.4f} kW exceeds cap {dest_power_cap[t]:.4f} kW", t)
        for dest, mass in dest_mass.items():
            if mass > scenario.destination_capacity_kg_per_node + 1e-7:
                flag("DESTINATION_CAPACITY", f"{dest} mass {mass:.3f} kg exceeds capacity {scenario.destination_capacity_kg_per_node:.3f} kg", t)

        fleet_used = 0
        for cid, row in s.iterrows():
            if str(row.route_id) == "NONE":
                continue
            dep_slot = int(round(float(row.departure_h)/dt))
            trip_slots = int(math.ceil((2*float(row.travel_h)+scenario.turnaround_h)/dt-1e-12))
            if dep_slot <= t < dep_slot + max(1, trip_slots):
                fleet_used += 1
        if fleet_used > scenario.rover_count:
            flag("FLEET_CAPACITY", f"Rovers occupied {fleet_used}; fleet size {scenario.rover_count}", t)

    return pd.DataFrame(violations, columns=["constraint", "slot_h", "message"])
