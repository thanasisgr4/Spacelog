from __future__ import annotations
import argparse, json
from pathlib import Path
from lcr_o.provenance import audit_raster_bundle

p=argparse.ArgumentParser(description="Audit downloaded NASA PGDA Site01 GeoTIFF layers")
p.add_argument("--dir", default="data/nasa_site01")
p.add_argument("--expected-pixel-size", type=float, default=5.0)
a=p.parse_args()
root=Path(a.dir)
paths={
    "dem": root/"Site01_final_adj_5mpp_surf.tif",
    "count": root/"Site01_final_adj_5mpp_ldec.tif",
    "slope": root/"Site01_final_adj_5mpp_slp.tif",
    "elevation_rms": root/"Site01_final_adj_5mpp_toterr.tif",
    "slope_rms": root/"Site01_final_adj_5mpp_slperr.tif",
}
result=audit_raster_bundle(paths, expected_pixel_size_m=a.expected_pixel_size)
(root/"raster_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps({"status":result["status"],"errors":result["errors"]},indent=2))
for key, layer in result["layers"].items():
    print(key, layer["width"], "x", layer["height"], layer["crs"], "pixel:", layer["pixel_size_x_m"], layer["pixel_size_y_m"], "valid:", layer["valid_fraction"])
raise SystemExit(0 if result["status"] == "PASS" else 2)
