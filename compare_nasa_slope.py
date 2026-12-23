"""Compare LCR-O's DEM-derived slope with NASA PGDA's official slope raster."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from lcr_o.clone_ensemble import compare_derived_slope_to_reference

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--dem", required=True)
p.add_argument("--slope-reference", required=True)
p.add_argument("--window", help="row_off,col_off,height,width in native source pixels")
p.add_argument("--out", default="slope_derivation_audit.json")
a = p.parse_args()
window = tuple(int(v) for v in a.window.split(",")) if a.window else None
result = compare_derived_slope_to_reference(a.dem, a.slope_reference, window=window)
Path(a.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
