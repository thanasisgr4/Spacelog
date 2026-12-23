"""Download the official NASA PGDA Site01 LOLA GeoTIFF layers.

The script downloads five nominal geospatial layers and, optionally, selected
NASA PGDA DEM elevation rasters (clone ensemble). Clone downloads are
opt-in because the ensemble may be large. It records file sizes and SHA-256
hashes. Review the current NASA PGDA product documentation before use.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

BASE = "https://pgda.gsfc.nasa.gov/data/LOLA_5mpp/Site01/"
FILES = {
    "dem": "Site01_final_adj_5mpp_surf.tif",
    "count": "Site01_final_adj_5mpp_ldec.tif",
    "slope": "Site01_final_adj_5mpp_slp.tif",
    "elevation_rms": "Site01_final_adj_5mpp_toterr.tif",
    "slope_rms": "Site01_final_adj_5mpp_slperr.tif",
}
PRODUCT_PAGE = "https://pgda.gsfc.nasa.gov/products/78"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path, timeout: int = 120) -> None:
    request = Request(url, headers={"User-Agent": "LCR-O-research-prototype/0.6"})
    with urlopen(request, timeout=timeout) as response, destination.open("wb") as out:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official NASA PGDA Site01 LOLA layers")
    parser.add_argument("--out", default="data/nasa_site01", help="Output folder")
    parser.add_argument("--skip-existing", action="store_true", help="Keep existing files; still hash them")
    parser.add_argument("--include-clones", action="store_true", help="Also download selected DEM elevation rasters")
    parser.add_argument("--clone-ids", default="1-100", help="Clone IDs, e.g. 1-100 or 1,3,7,10; used with --include-clones")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for key, filename in FILES.items():
        path = out / filename
        url = BASE + filename
        if path.exists() and args.skip_existing:
            status = "existing"
        else:
            print(f"Downloading {filename} ...")
            download(url, path)
            status = "downloaded"
        records.append({
            "layer": key,
            "filename": filename,
            "url": url,
            "status": status,
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
        print(f"  {status}: {path.stat().st_size:,} bytes")

    clone_records = []
    if args.include_clones:
        clone_dir = out / "clones"
        clone_dir.mkdir(parents=True, exist_ok=True)
        ids = []
        for token in args.clone_ids.split(","):
            token = token.strip()
            if not token:
                continue
            if "-" in token:
                start, end = token.split("-", 1)
                ids.extend(range(int(start), int(end) + 1))
            else:
                ids.append(int(token))
        ids = sorted(set(ids))
        if not ids or any(i < 1 or i > 100 for i in ids):
            raise ValueError("Clone IDs must be selected from 1 through 100.")
        for clone_id in ids:
            filename = f"Site01_final_adj_5mpp_{clone_id:04d}_err.tif"
            path = clone_dir / filename
            url = BASE + "Clones/" + filename
            if path.exists() and args.skip_existing:
                status = "existing"
            else:
                print(f"Downloading clone elevation {filename} ...")
                download(url, path)
                status = "downloaded"
            clone_records.append({
                "clone_id": clone_id,
                "filename": str(Path("clones") / filename),
                "url": url,
                "status": status,
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
            print(f"  {status}: {path.stat().st_size:,} bytes")

    manifest = {
        "source": "NASA Goddard Planetary Geology, Geophysics and Geochemistry Laboratory - PGDA",
        "product_page": PRODUCT_PAGE,
        "site": "Site01 - Connecting ridge",
        "nominal_pixel_scale_m": 5,
        "coordinate_reference": "South polar stereographic; MOON_ME / DE421 (verify GeoTIFF CRS metadata)",
        "units_from_product_documentation": {
            "dem": "m",
            "slope": "degree",
            "elevation_rms": "m RMS error",
            "slope_rms": "degree RMS error",
            "count": "LOLA returns per pixel",
        },
        "layers": records,
        "clone_error_realizations": clone_records,
        "clone_interpretation": "Verify each file empirically. Do not add to nominal. Checked Site01 centre windows contain absolute clone elevation. Run python -m lcr_o.site_check. The ensemble fraction is descriptive and is not automatically a posterior probability or failure probability.",
        "caveat": "RMS error layers are not automatically calibrated Gaussian standard deviations. Do not interpret an RMS buffer as a confidence probability without validation.",
    }
    (out / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nWrote provenance manifest: {out / 'download_manifest.json'}")
    print("Next: inspect raster metadata, choose an ROI/window, and run load_nasa_site01.py.")


if __name__ == "__main__":
    main()
