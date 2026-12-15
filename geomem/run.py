"""Run GeoMem against the public split using an existing backbone adapter."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
from run import main

if __name__ == "__main__":
    if "--method-config" not in sys.argv:
        sys.argv.extend(["--method-config", str(ROOT / "geomem/configs/default.json")])
    if "--method" not in sys.argv:
        sys.argv.extend(["--method", "geomem_v4"])
    if "--max-api-calls" not in sys.argv:
        sys.argv.extend(["--max-api-calls", "6000"])
    main()
