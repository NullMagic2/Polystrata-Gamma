"""Export exact model fingerprints from the same Control registry used by local import."""
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "terminal"))
from strata_control.model_scan import build_sets

def pins():
    for build in build_sets():
        parts = [s for s in build["slots"] if not s["optional"] and s["role"] in ("model", "shard1", "shard2")]
        if not parts or any(len(s["pins"]) != 1 for s in parts):
            continue
        files = [s["pins"][0] for s in parts]
        if all(f["sha"] and f["size"] for f in files):
            yield dict(family=build["family"], model=build["model"],
                       parts=[[f["sha"], f["size"]] for f in files],
                       extra=sum(p["bytes"] for p in build.get("prepared", [])),
                       companion=any(not s["optional"] and s not in parts for s in build["slots"]))

if __name__ == "__main__":
    path = root / "app/host/server/hub-pins.json"
    path.write_text(json.dumps(list(pins()), indent=2) + "\n")
