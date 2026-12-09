"""Wait for a stopped Linux profile's processes and AMD compute queues to disappear."""
import json
from pathlib import Path
import sys
import time

from strata_control import procs, profiles
from strata_control.profiles import ProfileError

KFD = Path("/sys/class/kfd/kfd/proc")


def remember(profile, marker):
    if sys.platform != "linux":
        return
    records = [{"pid": r["pid"], "token": r["token"]} for r in procs.records(profile)]
    if records:
        profiles._atomic(marker, json.dumps(records).encode())


def wait(profile, marker, timeout=30):
    if sys.platform != "linux":
        return
    try:
        records = json.loads(marker.read_bytes())
    except FileNotFoundError:
        return
    deadline = time.monotonic() + timeout
    for record in records:
        pid = record["pid"]
        while True:
            token = procs.start_token(pid)
            if token is not None and token != record["token"]:
                break  # PID was reused.
            if token is None and not (KFD / str(pid)).exists():
                break
            if time.monotonic() >= deadline:
                raise ProfileError(f"{profile} is still releasing memory (PID {pid}). Wait before loading again.", 6)
            time.sleep(0.1)
    marker.unlink(missing_ok=True)
