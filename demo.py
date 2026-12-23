"""Build the synthetic terrain/cargo benchmark used for reproducible demos."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .terrain import make_synthetic_terrain, find_route, route_to_pixel_csv
from .route_scheduler import default_manifest_v03, RouteScenario, enrich_routes


def build_demo(out_dir: str | Path, scenario: RouteScenario | None=None):
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    terrain=make_synthetic_terrain(pixel_m=50.0)
    manifest=default_manifest_v03()
    np.savez_compressed(out/"synthetic_terrain_fixture.npz",
        elevation_m=terrain.elevation_m,slope_deg=terrain.slope_deg,
        slope_sigma_deg=terrain.slope_sigma_deg,elevation_sigma_m=terrain.elevation_sigma_m,
        data_count=terrain.data_count,pixel_size_x_m=terrain.pixel_size_x_m,
        pixel_size_y_m=terrain.pixel_size_y_m)
    route_dict={}; route_rows=[]
    for row in manifest.itertuples(index=False):
        start=(int(row.start_row),int(row.start_col)); goal=(int(row.goal_row),int(row.goal_col))
        opts=[]
        for mode in ["distance_nominal","confidence_priority"]:
            r=find_route(terrain,start,goal,mode=mode,max_slope_deg=15.0,rms_buffer_factor=1.0)
            r.update({"cargo_id":row.cargo_id,"destination":row.destination,
                      "start_row":start[0],"start_col":start[1],"goal_row":goal[0],"goal_col":goal[1]})
            route_to_pixel_csv(terrain,r,out/f"route_{row.cargo_id}_{mode}.csv")
            route_rows.append({k:v for k,v in r.items() if k!="path_rc"})
            opts.append(r)
        route_dict[row.cargo_id]=opts
    scenario=scenario or RouteScenario()
    enriched=enrich_routes(route_dict,manifest,scenario)
    pd.DataFrame(route_rows).to_csv(out/"terrain_route_metrics.csv",index=False)
    flat=[]
    for cid,options in enriched.items():
        for r in options:
            flat.append({"cargo_id":cid,**r})
    pd.DataFrame(flat).to_csv(out/"route_options.csv",index=False)
    manifest.to_csv(out/"synthetic_manifest_v03.csv",index=False)
    metadata={"terrain":"synthetic only; not NASA data","seed":23,"rows":terrain.shape[0],"cols":terrain.shape[1],
              "pixel_size_m":terrain.pixel_size_x_m,"route_modes":["distance_nominal (uncertainty-blind)","confidence_priority (uncertainty-aware)"],
              "max_slope_buffer_deg":15.0,"rms_buffer_factor":1.0,
              "note":"Synthetic surface used to test algorithms. Replace with NASA PGDA site layers before making site-specific claims."}
    (out/"terrain_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    return terrain,manifest,route_dict,enriched,metadata
