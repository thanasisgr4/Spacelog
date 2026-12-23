"""Entry point for the verified Site01 crop. Arbitrary legacy windows disabled."""
import json
import sys
from lcr_o.site_check import replay

if __name__ == "__main__":
    if len(sys.argv)>1:
        raise SystemExit("Legacy arguments disabled. _err.tif contains complete elevation "
                         "on the checked Site01 crop. Run python -m lcr_o.site_check --help")
    print(json.dumps(replay(), indent=2, allow_nan=False))
