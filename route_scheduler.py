"""Route-choice + cargo/readiness MILP for LCR-O v0.3+.

This model couples candidate terrain paths with launch/arrival slots, powered
conditioning, finite node storage, and rover fleet occupancy. It is a research
prototype, not a flight-qualified planner.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import ceil
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


@dataclass(frozen=True)
class RouteScenario:
    horizon_h: int = 120
    objective: str = "priority"
    energy_budget_kwh: float | None = None
    time_step_h: int = 2
    rover_count: int = 1
    rover_capacity_kg: float = 600.0
    rover_speed_kmh: float = 1.2
    turnaround_h: float = 3.0
    staging_capacity_kg: float = 500.0
    destination_capacity_kg_per_node: float = 450.0
    staging_power_normal_kw: float = 0.10
    staging_power_reduced_kw: float = 0.025
    destination_power_normal_kw: float = 0.14
    destination_power_reduced_kw: float = 0.035
    power_reduction_start_h: int = 24
    power_reduction_duration_h: int = 48
    transport_kwh_per_tonne_km: float = 0.70
    route_risk_weight_kwh_equiv: float = 0.0
    max_slope_deg: float = 15.0
    require_confidence_feasibility: bool = False  # legacy name; uses RMS buffer, not a statistical confidence bound
    solver_time_limit_s: float = 30.0


def default_manifest_v03() -> pd.DataFrame:
    """Illustrative manifest; all cargo parameters are synthetic."""
    return pd.DataFrame([
        {"cargo_id":"LIFE-SUPPORT-FILTERS","destination":"Habitat","mass_kg":120,"priority":5,"release_h":0,"use_h":28,"max_unpowered_h":18,"conditioning_stage_kw":0.04,"conditioning_destination_kw":0.04,"start_row":48,"start_col":7,"goal_row":20,"goal_col":107},
        {"cargo_id":"COMMS-ELECTRONICS","destination":"Comms Node","mass_kg":80,"priority":5,"release_h":0,"use_h":28,"max_unpowered_h":120,"conditioning_stage_kw":0.00,"conditioning_destination_kw":0.00,"start_row":48,"start_col":7,"goal_row":36,"goal_col":108},
        {"cargo_id":"SCIENCE-SAMPLE-UNIT","destination":"Science Site","mass_kg":45,"priority":2,"release_h":0,"use_h":34,"max_unpowered_h":20,"conditioning_stage_kw":0.10,"conditioning_destination_kw":0.10,"start_row":48,"start_col":7,"goal_row":57,"goal_col":109},
        {"cargo_id":"ROVER-SPARES","destination":"Maintenance Bay","mass_kg":180,"priority":4,"release_h":24,"use_h":66,"max_unpowered_h":30,"conditioning_stage_kw":0.06,"conditioning_destination_kw":0.06,"start_row":48,"start_col":7,"goal_row":73,"goal_col":106},
        {"cargo_id":"WATER-PROCESSING-KIT","destination":"ISRU Site","mass_kg":260,"priority":4,"release_h":24,"use_h":74,"max_unpowered_h":16,"conditioning_stage_kw":0.04,"conditioning_destination_kw":0.04,"start_row":48,"start_col":7,"goal_row":28,"goal_col":91},
        {"cargo_id":"STRUCTURAL-KIT","destination":"Habitat","mass_kg":420,"priority":3,"release_h":48,"use_h":108,"max_unpowered_h":48,"conditioning_stage_kw":0.10,"conditioning_destination_kw":0.10,"start_row":48,"start_col":7,"goal_row":20,"goal_col":107},
    ])


def _power_profile(s: RouteScenario, node: str, n: int):
    if node == "stage": normal, reduced = s.staging_power_normal_kw, s.staging_power_reduced_kw
    else: normal, reduced = s.destination_power_normal_kw, s.destination_power_reduced_kw
    p = np.full(n, normal, dtype=float)
    if s.power_reduction_duration_h > 0:
        start = int(s.power_reduction_start_h // s.time_step_h)
        end = min(n, int(ceil((s.power_reduction_start_h+s.power_reduction_duration_h)/s.time_step_h)))
        p[max(0,start):end] = reduced
    return p


def enrich_routes(terrain_routes: dict, manifest: pd.DataFrame, s: RouteScenario,
                  base_speed_kmh: float | None = None, slope_time_penalty: float = 0.65,
                  slope_energy_penalty: float = 0.90) -> dict:
    """Add explicit, calibratable travel-time/energy assumptions to raster paths."""
    result = {}
    if base_speed_kmh is None:
        base_speed_kmh = float(s.rover_speed_kmh)
    for cargo in manifest.itertuples(index=False):
        cid = cargo.cargo_id
        candidates = terrain_routes[cid]
        vals=[]
        for r in candidates:
            mean_u = float(r["mean_slope_ucb_deg"])
            mean_sigma = float(r["mean_slope_sigma_deg"])
            slope_ratio = min(1.0, mean_u/max(0.1,s.max_slope_deg))
            uncertainty_ratio = min(1.0, mean_sigma/max(0.1,s.max_slope_deg))
            distance_km=float(r["path_length_km"])
            speed_factor = 1.0 + slope_time_penalty*slope_ratio**2 + 0.25*uncertainty_ratio
            travel_h = distance_km/base_speed_kmh*speed_factor
            energy = (float(cargo.mass_kg)/1000.0)*distance_km*s.transport_kwh_per_tonne_km*(1+slope_energy_penalty*slope_ratio)
            unsupported=float(r.get("unsupported_pixels_pct",np.nan))
            ucb_excess=max(0.0,float(r["max_slope_ucb_deg"])-s.max_slope_deg)/max(0.1,s.max_slope_deg)
            if np.isfinite(unsupported):
                risk_index = (0.30*(mean_sigma/3.0) + 0.20*slope_ratio +
                              0.35*ucb_excess + 0.15*(unsupported/100.0))
            else:
                # Missing support data remains unknown; do not impute it as 0.
                risk_index = np.nan
            vals.append({
                "route_id":r["route_id"],"distance_km":distance_km,
                "travel_time_h":travel_h,"transport_energy_kwh":energy,
                "risk_index":risk_index,"mean_slope_ucb_deg":mean_u,
                "path_rc":r.get("path_rc", []),
                "support_data_available":bool(r.get("support_data_available", False)),
                "mean_slope_sigma_deg":mean_sigma,
                "max_slope_deg":float(r["max_slope_deg"]),
                "max_slope_ucb_deg":float(r["max_slope_ucb_deg"]),
                "unsupported_pixels_pct":unsupported,
                "support_data_available":bool(r.get("support_data_available", False)),
                "route_cost":float(r["route_cost"]),
            })
        result[cid]=vals
    return result


def solve_route_integrated(manifest: pd.DataFrame, routes: dict, s: RouteScenario) -> tuple[pd.DataFrame, dict]:
    from time import perf_counter
    start_clock=perf_counter()
    if s.objective not in ("priority","mass","ensemble"): raise ValueError("Invalid objective")
    required={"cargo_id","destination","mass_kg","priority","release_h","use_h","max_unpowered_h","conditioning_stage_kw","conditioning_destination_kw"}
    miss=required-set(manifest.columns)
    if miss: raise ValueError(f"Manifest missing columns: {sorted(miss)}")
    df=manifest.copy().reset_index(drop=True)
    num=["mass_kg","priority","release_h","use_h","max_unpowered_h","conditioning_stage_kw","conditioning_destination_kw"]
    for c in num: df[c]=pd.to_numeric(df[c],errors="raise")
    if df.cargo_id.astype(str).duplicated().any(): raise ValueError("cargo_id must be unique")
    if (df.mass_kg<=0).any() or ((df.priority<1)|(df.priority>5)).any(): raise ValueError("Invalid mass or priority")
    if s.time_step_h<=0 or s.horizon_h<=0 or s.rover_count<1: raise ValueError("Invalid scenario horizon/time step/fleet")
    dt=float(s.time_step_h); n=int(ceil(s.horizon_h/dt))
    for c in ["release_h","use_h"]:
        if not np.allclose(df[c]/dt,np.round(df[c]/dt)): raise ValueError(f"{c} must align to the time grid")
    df["rs"]=(df.release_h/dt).round().astype(int); df["us"]=(df.use_h/dt).round().astype(int)
    p_stage=_power_profile(s,"stage",n); p_dest=_power_profile(s,"dest",n)
    # Route-departure variables x[(cargo, route index, departure slot)].
    allowed={}; xidx={}; cursor=0
    for i,row in df.iterrows():
        cid=row.cargo_id
        if cid not in routes: raise ValueError(f"Missing candidate route list for {cid}")
        allowed[i]=[]
        for ri,route in enumerate(routes[cid]):
            if route["distance_km"] < 0 or route["travel_time_h"] <= 0: continue
            # A cargo item heavier than one rover's payload capacity cannot be
            # assigned to a single trip in this model. Split-load missions are
            # intentionally outside the current model scope.
            if float(row.mass_kg) > float(s.rover_capacity_kg) + 1e-9: continue
            # Physical hard limit is applied to nominal slope; map uncertainty is
            # represented as a separate risk penalty and assessed via stress tests.
            if route["max_slope_deg"] > s.max_slope_deg+1e-8: continue
            if s.route_risk_weight_kwh_equiv > 0 and not np.isfinite(route.get("risk_index", np.nan)):
                raise ValueError("A positive route-risk objective weight requires an available, finite support/risk score.")
            if s.require_confidence_feasibility and route["max_slope_ucb_deg"] > s.max_slope_deg+1e-8: continue
            if route["travel_time_h"] > row.max_unpowered_h+1e-8: continue
            tr_slots=max(1,int(ceil(route["travel_time_h"]/dt-1e-12)))
            last=min(n-1,int(row.us)-tr_slots)
            for dep in range(int(row.rs),last+1):
                xidx[(i,ri,dep)]=cursor; allowed[i].append((ri,dep,tr_slots)); cursor+=1
    ys={}; yd={}
    for i,row in df.iterrows():
        if row.conditioning_stage_kw>0:
            for t in range(int(row.rs),n): ys[(i,t)]=cursor; cursor+=1
        if row.conditioning_destination_kw>0:
            for t in range(0,int(row.us)): yd[(i,t)]=cursor; cursor+=1
    u={i:cursor+i for i in range(len(df))}; nv=cursor+len(df)
    lb=np.zeros(nv); ub=np.ones(nv); integ=np.ones(nv,dtype=int)
    rows=[]; lows=[]; highs=[]
    def add(co,lo=-np.inf,hi=np.inf): rows.append(co); lows.append(lo); highs.append(hi)
    # exactly one route-departure or unserved state
    for i in range(len(df)):
        co={xidx[(i,ri,dep)]:1.0 for ri,dep,_ in allowed[i]}; co[u[i]]=1.0
        add(co,1.0,1.0)
    # conditioning only while physically present at staging/destination
    for (i,t),y in ys.items():
        co={y:1.0}
        for ri,dep,ts in allowed[i]:
            if dep>t: co[xidx[(i,ri,dep)]]=-1.0
        add(co,hi=0.0)
    for (i,t),y in yd.items():
        co={y:1.0}
        for ri,dep,ts in allowed[i]:
            if dep+ts<=t<int(df.iloc[i].us): co[xidx[(i,ri,dep)]]=-1.0
        add(co,hi=0.0)
    # shared staging and destination power budgets
    for t in range(n):
        co={y:float(df.iloc[i].conditioning_stage_kw) for (i,tt),y in ys.items() if tt==t}
        add(co,hi=float(p_stage[t]))
        co={y:float(df.iloc[i].conditioning_destination_kw) for (i,tt),y in yd.items() if tt==t}
        add(co,hi=float(p_dest[t]))
    # staging capacity
    for t in range(n):
        co={}
        for i,row in df.iterrows():
            if int(row.rs)<=t:
                for ri,dep,ts in allowed[i]:
                    if dep>t: co[xidx[(i,ri,dep)]]=float(row.mass_kg)
        add(co,hi=float(s.staging_capacity_kg))
    # per-destination capacity
    for dest in sorted(df.destination.astype(str).unique()):
        for t in range(n):
            co={}
            for i,row in df.iterrows():
                if str(row.destination)!=dest: continue
                for ri,dep,ts in allowed[i]:
                    if dep+ts<=t<int(row.us): co[xidx[(i,ri,dep)]]=float(row.mass_kg)
            add(co,hi=float(s.destination_capacity_kg_per_node))
    # unpowered exposure budget: stage wait + transit + destination dwell - powered hours
    for i,row in df.iterrows():
        co={}
        for ri,dep,ts in allowed[i]:
            arr=dep+ts
            travel_h=ts*dt  # conservative grid-rounded transit duration
            stage=(dep-int(row.rs))*dt; dest=(int(row.us)-arr)*dt
            co[xidx[(i,ri,dep)]]=stage+travel_h+dest
        for (ii,t),y in ys.items():
            if ii==i: co[y]=-dt
        for (ii,t),y in yd.items():
            if ii==i: co[y]=-dt
        co[u[i]]=-(s.horizon_h+float(row.max_unpowered_h)+1.0)
        add(co,hi=float(row.max_unpowered_h))
    # fleet occupancy using rounded travel time + turnaround, both ways
    for t in range(n):
        co={}
        for i in range(len(df)):
            for ri,dep,ts in allowed[i]:
                rt=max(1,int(ceil((2*ts*dt+s.turnaround_h)/dt-1e-12)))
                if dep<=t<dep+rt: co[xidx[(i,ri,dep)]]=1.0
        add(co,hi=float(s.rover_count))
    if s.energy_budget_kwh is not None:
        cost={j:routes[df.iloc[i].cargo_id][ri]["transport_energy_kwh"] for (i,ri,d),j in xidx.items()}
        cost.update({j:df.iloc[i].conditioning_stage_kw*dt for (i,t),j in ys.items()})
        cost.update({j:df.iloc[i].conditioning_destination_kw*dt for (i,t),j in yd.items()})
        add(cost,hi=s.energy_budget_kwh)
    A=lil_matrix((len(rows),nv),dtype=float)
    for r,co in enumerate(rows):
        for j,v in co.items(): A[r,j]=v
    cons=LinearConstraint(A.tocsr(),np.array(lows),np.array(highs))
    weights=np.array([float(r.mass_kg)*(float(r.priority) if s.objective=="priority" else 1) for _,r in df.iterrows()])
    c1=np.zeros(nv)
    for i in u: c1[u[i]]=weights[i]
    if s.objective=="ensemble":
        for (i,ri,dep),j in xidx.items():
            fraction=routes[df.iloc[i].cargo_id][ri]["screen_fraction"]
            if not 0<=fraction<=1: raise ValueError("Invalid screen fraction")
            c1[j]=weights[i]*(1-fraction)
    opts={"time_limit":float(s.solver_time_limit_s),"mip_rel_gap":0.0}
    first=milp(c=c1,integrality=integ,bounds=Bounds(lb,ub),constraints=cons,options=opts)
    if first.x is None: raise RuntimeError(f"Stage 1 did not return feasible solution: {first.message}")
    best=float(c1 @ first.x)
    c2=np.zeros(nv)
    for (i,t),y in ys.items(): c2[y]=float(df.iloc[i].conditioning_stage_kw)*dt
    for (i,t),y in yd.items(): c2[y]=float(df.iloc[i].conditioning_destination_kw)*dt
    for (i,ri,dep),x in xidx.items():
        r=routes[df.iloc[i].cargo_id][ri]
        risk_value = float(r.get("risk_index", 0.0))
        if not np.isfinite(risk_value):
            risk_value = 0.0  # missing optional support data is not treated as safe evidence
        c2[x]=float(r["transport_energy_kwh"])+s.route_risk_weight_kwh_equiv*risk_value
    lex=lil_matrix((1,nv),dtype=float)
    for j in np.flatnonzero(c1): lex[0,j]=c1[j]
    A2=lil_matrix((A.shape[0]+1,nv),dtype=float); A2[:A.shape[0],:]=A; A2[A.shape[0],:]=lex
    c_lo=np.concatenate([np.array(lows),[-np.inf]]); c_hi=np.concatenate([np.array(highs),[best+1e-6]])
    second=milp(c=c2,integrality=integ,bounds=Bounds(lb,ub),constraints=LinearConstraint(A2.tocsr(),c_lo,c_hi),options=opts)
    chosen=second if second.x is not None else first
    third=None
    if second.x is not None:
        # Deterministic tie-break stage: among solutions with the same service
        # and near-identical energy/risk objective, prefer earlier power-slot
        # assignments. This removes arbitrary MILP degeneracy in reproducible
        # schedule stress comparisons.
        opt2=float(np.dot(c2,second.x))
        A3=lil_matrix((A2.shape[0]+1,nv),dtype=float); A3[:A2.shape[0],:]=A2
        for j,v in enumerate(c2):
            if v: A3[A2.shape[0],j]=v
        lo3=np.concatenate([c_lo,[-np.inf]])
        hi3=np.concatenate([c_hi,[opt2+1e-7]])
        c3=np.zeros(nv)
        for (i,t),y in ys.items(): c3[y]=1.0+(t*1e-3)
        for (i,t),y in yd.items(): c3[y]=1.0+(t*1e-3)
        for (i,ri,dep),x in xidx.items(): c3[x]=1e-4*(dep+1)
        third=milp(c=c3,integrality=integ,bounds=Bounds(lb,ub),
                   constraints=LinearConstraint(A3.tocsr(),lo3,hi3),options=opts)
        if third.x is not None: chosen=third
    records=[]
    for i,row in df.iterrows():
        selected=[(ri,dep,ts) for ri,dep,ts in allowed[i] if chosen.x[xidx[(i,ri,dep)]]>0.5]
        if not selected:
            records.append({"cargo_id":row.cargo_id,"destination":row.destination,"mass_kg":row.mass_kg,"priority":row.priority,"route_id":"NONE","max_slope_deg":np.nan,"max_slope_ucb_deg":np.nan,"departure_h":np.nan,"arrival_h":np.nan,"use_h":row.use_h,"travel_h":np.nan,"distance_km":np.nan,"transport_energy_kwh":0.0,"route_risk_index":np.nan,"stage_powered_h":0.0,"destination_powered_h":0.0,"unpowered_exposure_h":np.nan,"stage_power_slots_h":"","destination_power_slots_h":"","status":"NOT SCHEDULED"})
            continue
        ri,dep,ts=selected[0]; route=routes[row.cargo_id][ri]; arr=dep+ts
        sp=[t for t in range(int(row.rs),dep) if (i,t) in ys and chosen.x[ys[(i,t)]]>0.5]
        dp=[t for t in range(arr,int(row.us)) if (i,t) in yd and chosen.x[yd[(i,t)]]>0.5]
        sph=len(sp)*dt; dph=len(dp)*dt
        exposure=(dep-int(row.rs))*dt+ts*dt+(int(row.us)-arr)*dt-sph-dph
        records.append({"cargo_id":row.cargo_id,"destination":row.destination,"mass_kg":float(row.mass_kg),"priority":int(row.priority),"route_id":route["route_id"],"departure_h":dep*dt,"arrival_h":arr*dt,"use_h":float(row.use_h),"travel_h":ts*dt,"distance_km":float(route["distance_km"]),"transport_energy_kwh":float(route["transport_energy_kwh"]),"route_risk_index":float(route["risk_index"]) if np.isfinite(route.get("risk_index",np.nan)) else np.nan,"mean_slope_ucb_deg":float(route["mean_slope_ucb_deg"]),"max_slope_deg":float(route["max_slope_deg"]),"max_slope_ucb_deg":float(route["max_slope_ucb_deg"]),"stage_powered_h":sph,"destination_powered_h":dph,"unpowered_exposure_h":exposure,"stage_power_slots_h":";".join(str(t*dt) for t in sp),"destination_power_slots_h":";".join(str(t*dt) for t in dp),"status":"READY" if exposure<=float(row.max_unpowered_h)+1e-6 else "NOT READY"})
    schedule=pd.DataFrame(records)
    total=float(df.mass_kg.sum()); ready=float(schedule.loc[schedule.status=="READY","mass_kg"].sum())
    metrics={"total_mass_kg":total,"ready_mass_kg":ready,"readiness_pct":100*ready/total if total else 0.0,"weighted_ready_mass":float((schedule.loc[schedule.status=="READY","mass_kg"]*schedule.loc[schedule.status=="READY","priority"]).sum()),"conditioning_energy_kwh":float(sum(schedule.stage_powered_h.to_numpy()*schedule.cargo_id.map(df.set_index('cargo_id').conditioning_stage_kw).to_numpy())+sum(schedule.destination_powered_h.to_numpy()*schedule.cargo_id.map(df.set_index('cargo_id').conditioning_destination_kw).to_numpy())),"transport_energy_kwh":float(schedule.transport_energy_kwh.sum()),"mean_route_risk_index":float(schedule.loc[schedule.route_id!="NONE","route_risk_index"].mean()),
             "unserved_mass_kg":float(total-ready),
             "rover_capacity_kg":float(s.rover_capacity_kg),"solver_stage1":str(first.message),"solver_stage2":str(second.message),"solver_stage3":str(third.message) if third is not None else "not run",
             "solver_status":"three-stage lexicographic MILP with deterministic tie-break" if third is not None and third.x is not None else ("two-stage lexicographic MILP" if second.x is not None else "stage-1 feasible fallback")}
    metrics.update(runtime_s=perf_counter()-start_clock,objective=s.objective,
                   gaps=[getattr(x,"mip_gap",None) for x in (first,second,third)],
                   optimal=all(x is not None and x.success for x in (first,second,third)))
    return schedule,metrics
