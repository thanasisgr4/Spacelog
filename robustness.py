"""Independent, assumption-explicit stress evaluation for LCR-O v0.6.1.

The optimizer's composite terrain score is deliberately NOT used to generate
route-failure events. Operational stress is parameterized by distance exposure,
common random numbers, explicit rover queues, and node outages. The resulting
readiness estimates are conditional on user-specified stress assumptions;
they are not empirical reliability estimates or mission predictions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd


def _parse_slots(value: Any) -> list[float]:
    if value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() == "":
        return []
    return [float(x) for x in str(value).split(";") if str(x).strip() != ""]


def generate_scenario_bank(
    manifest: pd.DataFrame,
    n_scenarios: int = 500,
    seed: int = 20261222,
    power_outage_probability: float = 0.15,
    travel_cv: float = 0.10,
    rover_failure_probability: float = 0.04,
    repair_delay_triangular: tuple[float, float, float] = (4.0, 10.0, 20.0),
    outage_duration_triangular: tuple[float, float, float] = (2.0, 8.0, 18.0),
    outage_horizon_h: float = 120.0,
) -> list[dict]:
    """Generate common random numbers once and reuse across policy schedules.

    Per-cargo exogenous draws are keyed by cargo ID, so a change in schedule
    order or selected route does not shift the random stream for later cargo.
    Route obstruction probability is evaluated later from route distance only.
    """
    if n_scenarios <= 0:
        raise ValueError("n_scenarios must be positive")
    for name, value in (("power_outage_probability", power_outage_probability),
                        ("rover_failure_probability", rover_failure_probability)):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
    if travel_cv < 0:
        raise ValueError("travel_cv must be non-negative")
    lo, mode, hi = map(float, repair_delay_triangular)
    if not (0 <= lo <= mode <= hi):
        raise ValueError("repair_delay_triangular must satisfy 0 <= low <= mode <= high")
    olo, omode, ohi = map(float, outage_duration_triangular)
    if not (0 <= olo <= omode <= ohi):
        raise ValueError("outage_duration_triangular must satisfy 0 <= low <= mode <= high")

    cargo_ids = sorted(manifest.cargo_id.astype(str).unique())
    destinations = sorted(manifest.destination.astype(str).unique())
    bank: list[dict] = []
    master = np.random.SeedSequence(int(seed))
    child_seeds = master.spawn(n_scenarios)
    sigma = math.sqrt(math.log(1.0 + travel_cv**2))

    for scenario_id, child in enumerate(child_seeds):
        rng = np.random.default_rng(child)
        outages: dict[str, tuple[float, float] | None] = {"__STAGING__": None}
        if rng.random() < power_outage_probability:
            start = float(rng.uniform(0.0, outage_horizon_h))
            duration = float(rng.triangular(olo, omode, ohi))
            outages["__STAGING__"] = (start, start + duration)
        for destination in destinations:
            outages[destination] = None
            if rng.random() < power_outage_probability:
                start = float(rng.uniform(0.0, outage_horizon_h))
                duration = float(rng.triangular(olo, omode, ohi))
                outages[destination] = (start, start + duration)

        draws = {}
        for cargo_id in cargo_ids:
            # Mean-one lognormal travel multiplier; not fitted to rover data.
            z = float(rng.normal())
            travel_multiplier = float(math.exp(-0.5 * sigma**2 + sigma * z))
            draws[cargo_id] = {
                "travel_multiplier": travel_multiplier,
                "route_uniform": float(rng.random()),
                "rover_uniform": float(rng.random()),
                "repair_delay_h": float(rng.triangular(lo, mode, hi)),
            }
        bank.append({"scenario": scenario_id, "outages": outages, "cargo_draws": draws})
    return bank


def _overlap_hours(a: float, b: float, outage: tuple[float, float] | None) -> float:
    if outage is None or b <= a:
        return 0.0
    c, d = outage
    return max(0.0, min(b, d) - max(a, c))


def monte_carlo_schedule(
    schedule: pd.DataFrame,
    manifest: pd.DataFrame,
    n_scenarios: int = 500,
    seed: int = 20261222,
    time_step_h: float = 2.0,
    route_hazard_rate_per_km: float = 0.005,
    rover_count: int = 1,
    turnaround_h: float = 3.0,
    power_outage_probability: float = 0.15,
    travel_cv_base: float = 0.10,
    rover_failure_probability: float = 0.04,
    repair_delay_triangular: tuple[float, float, float] = (4.0, 10.0, 20.0),
    outage_duration_triangular: tuple[float, float, float] = (2.0, 8.0, 18.0),
    scenario_bank: list[dict] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Stress-test a fixed planned schedule with a queue-aware fleet evaluator.

    Separation from optimizer:
      * route hazard is a homogeneous Poisson exposure per kilometre,
        P(event | route length d) = 1 - exp(-lambda*d);
      * it is independent of route_risk_index, slope score, and policy name;
      * rover faults are independent Bernoulli stress events per sortie;
      * repair, travel, and power-outage distributions are scenario assumptions.

    Shared rover availability is simulated chronologically. If a planned rover
    is still busy due to a preceding delayed/failed sortie, the next sortie is
    delayed until the earliest rover becomes available. The planned power slots
    are not automatically extended, so this delay consumes additional exposure.
    This is still a fixed-plan recourse model, not an online re-optimizer.
    """
    if route_hazard_rate_per_km < 0:
        raise ValueError("route_hazard_rate_per_km must be non-negative")
    if rover_count < 1:
        raise ValueError("rover_count must be >= 1")
    if time_step_h <= 0:
        raise ValueError("time_step_h must be > 0")

    m = manifest.set_index("cargo_id")
    planned = schedule[schedule.route_id.astype(str) != "NONE"].copy()
    if planned.empty:
        raise ValueError("Schedule contains no selected deliveries.")
    planned = planned.sort_values(["departure_h", "cargo_id"]).reset_index(drop=True)

    if scenario_bank is None:
        scenario_bank = generate_scenario_bank(
            manifest=manifest,
            n_scenarios=n_scenarios,
            seed=seed,
            power_outage_probability=power_outage_probability,
            travel_cv=travel_cv_base,
            rover_failure_probability=rover_failure_probability,
            repair_delay_triangular=repair_delay_triangular,
            outage_duration_triangular=outage_duration_triangular,
        )
    else:
        n_scenarios = len(scenario_bank)
        if n_scenarios == 0:
            raise ValueError("scenario_bank cannot be empty")

    per_cargo = {
        cid: {"successes": 0, "n": 0, "ready_mass_sum": 0.0,
              "deadline_misses": 0, "route_events": 0, "rover_faults": 0,
              "queue_delay_sum_h": 0.0}
        for cid in m.index.astype(str)
    }
    trial_records: list[dict] = []

    for bank_row in scenario_bank:
        sim = int(bank_row["scenario"])
        outages = bank_row["outages"]
        draws = bank_row["cargo_draws"]
        rover_available = np.zeros(rover_count, dtype=float)
        ready_mass = 0.0
        scheduled_mass = float(planned.mass_kg.sum())
        ready_count = 0
        route_events = 0
        rover_faults = 0
        deadline_misses = 0
        total_queue_delay = 0.0
        per_sortie: list[dict] = []

        for row in planned.itertuples(index=False):
            cargo_id = str(row.cargo_id)
            item = m.loc[cargo_id]
            draw = draws[cargo_id]
            planned_departure = float(row.departure_h)
            rover_idx = int(np.argmin(rover_available))
            actual_departure = max(planned_departure, float(rover_available[rover_idx]))
            queue_delay = max(0.0, actual_departure - planned_departure)
            total_queue_delay += queue_delay

            actual_travel = max(0.0, float(row.travel_h) * float(draw["travel_multiplier"]))
            distance_km = max(0.0, float(row.distance_km))
            # Homogeneous hazard rate per travelled kilometre, unrelated to the
            # optimizer's composite route score.
            p_route_event = 1.0 - math.exp(-route_hazard_rate_per_km * distance_km)
            route_event = bool(float(draw["route_uniform"]) < p_route_event)
            rover_fault = bool(float(draw["rover_uniform"]) < rover_failure_probability)
            repair_delay = float(draw["repair_delay_h"]) if rover_fault else 0.0
            route_events += int(route_event)
            rover_faults += int(rover_fault)

            actual_arrival = actual_departure + actual_travel
            round_trip_busy = 2.0 * actual_travel + float(turnaround_h) + repair_delay
            rover_available[rover_idx] = actual_departure + round_trip_busy

            stage_outage = outages.get("__STAGING__")
            destination_outage = outages.get(str(row.destination))
            stage_power_effective = 0.0
            for slot_start in _parse_slots(row.stage_power_slots_h):
                stage_power_effective += max(
                    0.0,
                    time_step_h - _overlap_hours(slot_start, slot_start + time_step_h, stage_outage),
                )
            destination_power_effective = 0.0
            for slot_start in _parse_slots(row.destination_power_slots_h):
                slot_end = slot_start + time_step_h
                if slot_end <= actual_arrival or slot_start >= float(row.use_h):
                    continue
                overlap_start = max(slot_start, actual_arrival)
                overlap_end = min(slot_end, float(row.use_h))
                destination_power_effective += max(
                    0.0,
                    (overlap_end - overlap_start)
                    - _overlap_hours(overlap_start, overlap_end, destination_outage),
                )

            release = float(item.release_h)
            use = float(row.use_h)
            stage_duration = max(0.0, actual_departure - release)
            destination_duration = max(0.0, use - actual_arrival)
            stage_unpowered = max(0.0, stage_duration - stage_power_effective)
            destination_unpowered = max(0.0, destination_duration - destination_power_effective)
            unpowered_exposure = stage_unpowered + actual_travel + destination_unpowered

            on_time = actual_arrival <= use + 1e-9
            success = (
                not route_event
                and not rover_fault
                and on_time
                and unpowered_exposure <= float(item.max_unpowered_h) + 1e-9
            )
            if success:
                ready_mass += float(row.mass_kg)
                ready_count += 1
            else:
                if not on_time:
                    deadline_misses += 1
            per_cargo[cargo_id]["successes"] += int(success)
            per_cargo[cargo_id]["n"] += 1
            per_cargo[cargo_id]["ready_mass_sum"] += float(row.mass_kg) * int(success)
            per_cargo[cargo_id]["deadline_misses"] += int(not on_time)
            per_cargo[cargo_id]["route_events"] += int(route_event)
            per_cargo[cargo_id]["rover_faults"] += int(rover_fault)
            per_cargo[cargo_id]["queue_delay_sum_h"] += queue_delay
            per_sortie.append({
                "scenario": sim,
                "cargo_id": cargo_id,
                "planned_departure_h": planned_departure,
                "actual_departure_h": actual_departure,
                "queue_delay_h": queue_delay,
                "actual_arrival_h": actual_arrival,
                "actual_travel_h": actual_travel,
                "route_distance_km": distance_km,
                "route_event_probability_assumption": p_route_event,
                "route_event": int(route_event),
                "rover_fault": int(rover_fault),
                "repair_delay_h": repair_delay,
                "unpowered_exposure_h": unpowered_exposure,
                "ready": int(success),
            })

        trial_records.append({
            "scenario": sim,
            "ready_mass_kg": ready_mass,
            "scheduled_mass_kg": scheduled_mass,
            "ready_mass_pct_of_total": 100.0 * ready_mass / float(m.mass_kg.sum()),
            "ready_fraction_of_scheduled": ready_mass / scheduled_mass if scheduled_mass else 0.0,
            "ready_shipments": ready_count,
            "route_events": route_events,
            "rover_faults": rover_faults,
            "deadline_misses": deadline_misses,
            "total_rover_queue_delay_h": total_queue_delay,
            "staging_power_outage": int(outages["__STAGING__"] is not None),
            "destination_outages": sum(v is not None for k, v in outages.items() if k != "__STAGING__"),
        })

    trials = pd.DataFrame(trial_records)
    per_rows = []
    for cargo_id, data in per_cargo.items():
        n = int(data["n"])
        if n == 0:
            per_rows.append({"cargo_id": cargo_id, "readiness_probability_under_assumptions": np.nan,
                             "ci95_low": np.nan, "ci95_high": np.nan, "scenarios": 0,
                             "status": "NOT SCHEDULED"})
            continue
        p = data["successes"] / n
        # Wilson interval applies to this Bernoulli simulation experiment only.
        z = 1.96
        denom = 1 + z*z/n
        centre = (p + z*z/(2*n)) / denom
        half = z * math.sqrt((p*(1-p)+z*z/(4*n))/n) / denom
        per_rows.append({
            "cargo_id": cargo_id,
            "readiness_probability_under_assumptions": p,
            "ci95_low": max(0.0, centre-half),
            "ci95_high": min(1.0, centre+half),
            "scenarios": n,
            "mean_queue_delay_h": data["queue_delay_sum_h"] / n,
            "route_event_fraction": data["route_events"] / n,
            "rover_fault_fraction": data["rover_faults"] / n,
            "deadline_miss_fraction": data["deadline_misses"] / n,
            "status": "SIMULATED UNDER DECLARED ASSUMPTIONS",
        })
    per_df = pd.DataFrame(per_rows)
    summary = {
        "n_scenarios": int(len(trials)),
        "seed": int(seed),
        "mean_ready_mass_kg": float(trials.ready_mass_kg.mean()),
        "median_ready_mass_kg": float(trials.ready_mass_kg.median()),
        "p05_ready_mass_kg": float(trials.ready_mass_kg.quantile(0.05)),
        "p95_ready_mass_kg": float(trials.ready_mass_kg.quantile(0.95)),
        "probability_all_scheduled_ready_under_assumptions": float((trials.ready_fraction_of_scheduled >= 0.999999).mean()),
        "mean_ready_fraction_of_scheduled": float(trials.ready_fraction_of_scheduled.mean()),
        "mean_rover_queue_delay_h": float(trials.total_rover_queue_delay_h.mean()),
        "route_hazard_rate_per_km_assumption": float(route_hazard_rate_per_km),
        "rover_failure_probability_assumption": float(rover_failure_probability),
        "power_outage_probability_assumption": float(power_outage_probability),
        "assumptions_note": "Synthetic stress experiment only. Route event intensity is per km and independent of optimizer route score; none of the event rates are empirical lunar reliability estimates.",
    }
    sorties = pd.DataFrame(per_sortie) if per_sortie else pd.DataFrame()
    return trials, per_df, summary
