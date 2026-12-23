"""Rebuild or replay the NASA PGDA Site01 centre-window experiment."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from .terrain import TerrainGrid, find_route

BASE = "https://pgda.gsfc.nasa.gov/data/LOLA_5mpp/Site01/"
PREFIX = "Site01_final_adj_5mpp_"
KEYS = ("surf", "slp", "slperr", "toterr", "ldec")
WINDOW = (1536, 1536, 128, 128)
SAMPLE = Path(__file__).resolve().parents[1] / "data" / "site_sample"


def native(ds):
    """Check numerical Site01 grid fingerprint. Reference frame is from README."""
    expected = dict(proj="stere", lat_0=-90, lat_ts=-90, lon_0=0,
                    x_0=0, y_0=0, R=1737400, units="m")
    proj = ds.crs.to_dict() if ds.crs else {}
    if (ds.shape != (3200, 3200) or ds.count != 1 or
            any(proj.get(k) != v for k, v in expected.items()) or
            tuple(ds.transform)[:6] != (5., 0., -19000., 0., -5., -4000.)):
        raise ValueError("Unexpected Site01 projection or grid")
    a = ds.read(1, window=((1536,1664), (1536,1664)), masked=True)
    if a.shape != (128,128) or np.ma.getmaskarray(a).any() or not np.isfinite(a).all():
        raise ValueError("Incomplete Site01 centre window")
    return np.asarray(a, dtype="<f4")


def extract(root, out):
    """From locally downloaded original files. Full clones need about 4 GB."""
    import rasterio
    out.mkdir(exist_ok=True, parents=True)
    a, records = {}, {}
    for key in (*KEYS, *(f"{i:04d}_err" for i in range(1,101))):
        folder = "" if key in KEYS else "Clones/"
        path = root / ("" if key in KEYS else "clones") / (PREFIX + key + ".tif")
        with rasterio.open(path) as ds:
            a[key] = native(ds)
            records[key] = dict(url=BASE + folder + path.name,
                                window_sha256=sha256(a[key].tobytes()).hexdigest(),
                                crs=ds.crs.to_dict(), affine=list(ds.transform)[:6])
            if key in KEYS:
                records[key]["file_sha256"] = sha256(path.read_bytes()).hexdigest()
    np.savez_compressed(out / "site01.npz", **a)
    (out / "source.json").write_text(json.dumps(dict(window_rc_hw=WINDOW, layers=records),
                                                indent=2), encoding="utf-8")


def slope(z):
    dy, dx = np.gradient(z.astype(float), 5.)
    return np.degrees(np.arctan(np.hypot(dy,dx)))


def check_clone(z, clone):
    # This quantitative guard is specific to the high-elevation central crop.
    if not np.all(np.isfinite(clone)) or np.median(np.abs(clone-z)) > 5:
        raise ValueError("Expected complete Site01 centre clone elevation, not residual")


def touched(path):
    cells = set(path)
    for (r,c),(i,j) in zip(path, path[1:]):
        if r != i and c != j:
            cells.update(((r,j), (i,c)))
    return sorted(cells)


def replay(folder=SAMPLE):
    records = json.loads((folder/"source.json").read_text())["layers"]
    with np.load(folder/"site01.npz", allow_pickle=False) as data:
        a = dict(data)
    for k,v in a.items():
        if sha256(v.tobytes()).hexdigest() != records[k]["window_sha256"]:
            raise ValueError("Window digest mismatch for " + k)
    z = a["surf"].astype(float)
    ref = a["slp"]
    if (ref.min()<0 or ref.max()>90 or min(a[k].min() for k in KEYS[2:]) < 0
            or np.any(a["ldec"] % 1)):
        raise ValueError("Unexpected slope, uncertainty or counts")
    delta = (slope(z)-ref)[1:-1,1:-1]
    result = dict(interior_pixels=delta.size, mae_deg=float(abs(delta).mean()),
                  p95_deg=float(np.quantile(abs(delta),.95)),
                  max_abs_deg=float(abs(delta).max()),
                  zero_returns_fraction=float((a["ldec"]==0).mean()),
                  medians={k:float(np.median(a[k])) for k in KEYS})
    if result["p95_deg"] > .01:
        raise ValueError("Slope consistency diagnostic failed")
    clones = np.stack([a[f"{i:04d}_err"] for i in range(1,101)]).astype(float)
    for clone in clones:
        check_clone(z,clone)
    slopes = np.stack([slope(x) for x in clones])
    rms = np.sqrt(np.mean((clones-z)**2,axis=0))
    srms = np.sqrt(np.mean((slopes-ref)**2,axis=0))
    result.update(median_clone1_m=float(np.median(clones[0])),
                  median_abs_difference_m=float(np.median(abs(clones-z))),
                  z_rms_mae_m=float(np.mean(abs(rms-a["toterr"]))),
                  slope_rms_mae_deg=float(np.mean(abs(srms-a["slperr"])[1:-1,1:-1])),
                  median_wrong_added_slope_deg=float(np.median(slope(z+clones[0]))),
                  routes=[])
    result["rms_screen_pass"] = bool(result["z_rms_mae_m"] < .05 and
                                       result["slope_rms_mae_deg"] < .2)
    result["interpretation"] = "Descriptive crop sensitivity only. RMS screening failed." if not result["rms_screen_pass"] else "Descriptive crop sensitivity only."
    # Keep one-cell halo. Routes and diagonal side cells stay inside it.
    grid = TerrainGrid(*(a[k][1:-1,1:-1] for k in KEYS),5,5,-11315,-11685,
                       "MOON_ME DE421 south polar stereographic",False,"PGDA Site01")
    for x in (16,48,80,112):
        for start,end in [((x,8),(x,117)),((8,x),(117,x))]:
            for mode in ("distance_nominal","rms_buffered_shortest"):
                row = dict(start=start, end=end, policy=mode)
                result["routes"].append(row)
                try:
                    path = find_route(grid,start,end,mode=mode,max_slope_deg=15,slope_weight=0)
                except RuntimeError as err:
                    row.update(feasible=False, reason=str(err))
                    continue
                rr,cc=np.array(touched(path["path_rc"])).T + 1
                hits=(slopes[:,rr,cc]>15).any(axis=1)
                row.update(feasible=True,length_m=path["path_length_m"],
                           count=int(hits.sum()), clone_ids=(np.flatnonzero(hits)+1).tolist(),
                           path_rc=path["path_rc"])
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract", type=Path, help="directory with original rasters and clones/")
    p.add_argument("--sample", type=Path, default=SAMPLE)
    args=p.parse_args()
    if args.extract:
        extract(args.extract,args.sample)
    print(json.dumps(replay(args.sample), indent=2, allow_nan=False))
