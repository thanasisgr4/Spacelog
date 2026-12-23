# LCR-O 0.7.0 | Research Edition

Compare surface dispatch decisions on a synthetic fixture or a NASA PGDA Site01 crop. Only the terrain data in the second case come from an observed-data product. No flight, safety, thermal survival or financial decisions. Use local, releasable exercise data only. Source distribution for review. A commercial or open-source licence has not been granted here.

## Εκκίνηση σε Windows

Αποσυμπίεσε το αρχείο, άνοιξε PowerShell στον φάκελο όπου βρίσκεται το app.py και χρησιμοποίησε Python 3.12. Δεν χρειάζεται ενεργοποίηση του περιβάλλοντος.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Πάτησε **Compare four policies**. Κράτησε το αρχικό σενάριο και έπειτα άλλαξε μόνο το όριο ενέργειας σε 4,55 kWh. Αναζήτησε το φορτίο COMMS-ELECTRONICS στο πρόγραμμα buffered. Με το όριο αυτό η μικρή αλλαγή στην κατανάλωση αφαιρεί το φορτίο από το πλάνο. Η ενέργεια είναι μερική εκτίμηση. Τα κιλά εκφράζουν την τήρηση των υποθετικών απαιτήσεων. Για πραγματικό ανάγλυφο επίλεξε Site01 και επανάφερε το όριο στο 0 (χωρίς όριο στη διεπαφή).

## Linux / macOS and replay

From this source directory, Python 3.12. The pins target the recorded Linux x86-64 interpreter. On incompatible platforms allow the resolver to use requirements.txt in a fresh environment and record any differences. Source-tree execution only. Do not install as a wheel.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pytest -q
python -m streamlit run app.py --server.address 127.0.0.1
```

In that environment run the following separately. Use fresh output names. The main study is CPU-intensive and takes several minutes. Downloading additional rasters is unnecessary.

```bash
python experiment07.py fresh_study
python -m lcr_o.site_check > fresh_site.json
python ensemble.py fresh_split
python tie_check.py
python challenger.py
python check_results.py ../evidence
```

The last command expects the included evidence directory alongside release. Compare fresh_study/summary.csv excluding seconds, then fresh_split/all.csv. Solver version retrieval uses the tested SciPy bundled HiGHS interface. Presolve and alternative optima may vary across environments. Compare schedules and not just means. Site replay emits rms_screen_pass=false by design when observed disagreement exceeds the research tolerance. Full raster instructions and provenance are in data/site_sample. The independent archival v0.6.1 benchmark requires its own historical source in the academic archive. Never use its legacy clone loader for NASA.

## Input and output contract

Use data/manifest.csv. Comma-delimited UTF-8 header with all 13 fields. Use 1–24 rows. IDs are unique text, 1–61 characters, letters, digits or underscore first, then also space, dot or hyphen. Destination is the storage grouping key. Do not use __STAGING__. Each named node should have consistent coordinates. All trips assume one common depot. Each item takes one rover. Rejected items remain off-system. No residual inventory or split loads.

| Fields | Meaning and checks |
|---|---|
| mass_kg, priority | Positive kg and integer rank 1–5, 5 highest |
| release_h, use_h | Even hours, 0 ≤ release < use ≤ 120 |
| max_unpowered_h | Nonnegative cumulative exposure allowance, hours |
| conditioning_stage_kw, conditioning_destination_kw | Nonnegative kW required to obtain one powered slot. Zero disables powered credit there |
| start_row, start_col, goal_row, goal_col | Distinct start and goal. Zero-based integer cells, row increases downward. Synthetic 100 × 120, crop 128 × 128 |

The Python workflow uses lcr_o.study.compare(manifest, scenario, grid, n, seed, outage, fault) on a fresh dataframe. RouteScenario in route_scheduler.py is the configuration schema. Read data/example.json for the selected defaults. Use the dashboard for the controlled subset. Export ZIP contains the inputs, policy summaries, candidate paths, plans, raw stress outcomes, per-item statistics and solver records. CSV power slots list semicolon-separated start hours. NONE means unserved. Joint permits either path. Buffered is a heuristic screen. The separate ensemble CLI uses a different objective. A missing path is excluded. No feasible shipments gives zero service. Reject any input error, audit failure or non-optimal run for comparisons requiring proof.

## Architecture and limitations

terrain → study.paths → route_scheduler → study.audit + validation → robustness → CSV/JSON. site_check verifies window bytes, checks map agreement and runs independent corridor experiments. ensemble uses its slope routine. No remote API, login, telemetry service or database is required. The dashboard keeps one case per session in memory. Treat the ZIP as the durable record. Limit network access and audit all inputs before external deployment. Container example for local evaluation only. Build with docker build -t lcro . and run docker run --rm -p 127.0.0.1:8501:8501 lcro.

One-way loaded energy and uniform speed relations are assumptions. No battery state, charging history, terrain contact physics, hazard calibration, communications schedule, storage compatibility or thermal state. Replayed delays do not enforce updated storage capacities. See MODEL.md. The example alone is not evidence that optimization beats a competent planner.

## Supplemental verification

Run python smoke_ui.py for three automated interface cases, python rms_diagnostic.py for the alternate slope uncertainty estimators and python timing.py ../evidence/study for the alternative travel assumptions. See evidence/reproduction.txt. The SHA256SUMS.txt at archive root covers all payload files except START.txt and itself. From the extracted archive root run sha256sum -c SHA256SUMS.txt on Linux. CI assumes release is the project root.
