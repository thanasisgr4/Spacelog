# PGDA Site01 centre crop

NASA GSFC PGDA, M. K. Barker, LRO LOLA, Connecting Ridge. [Product](https://pgda.gsfc.nasa.gov/products/78) · [README](https://pgda.gsfc.nasa.gov/data/LOLA_5mpp/README) · [Barker et al. 2021](https://doi.org/10.1016/j.pss.2020.105119) · [NASA science data guidance](https://science.data.nasa.gov/about/license).

Acquired 23 December 2026 Athens time. Derived 128 × 128 crop at row and column 1536, 5 m pixels, upper left (−11320, −11680) m in south polar stereographic MOON_ME DE421 per source documentation. source.json includes URL and SHA-256 per uncompressed little-endian float32 C-order window. Only nominal layers have whole-file hashes. The 100 clone crops use complete elevations in m despite the err suffix. Do not add to surf. Keys surf, slp, slperr, toterr, ldec are elevation m, slope degrees, slope RMS degrees, height RMS m and return counts. Original data are cropped without interpolation.

Run `python -m lcr_o.site_check` from release root. To rebuild with original files run `python download_nasa_site01.py --out fresh --include-clones` then `python -m lcr_o.site_check --extract fresh --sample rebuilt`. Allow over 4 GB. Compare window hashes. Internal slope RMS agreement fails (0.290° mean absolute difference versus 0.2° exploratory tolerance). Use only for research sensitivity. No rover safety or probability interpretation.
