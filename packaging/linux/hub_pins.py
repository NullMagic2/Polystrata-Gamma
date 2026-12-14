"""Export exact model fingerprints from the same Control registry used by local import."""
import json
from pathlib import Path
import re
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "terminal"))
from strata_control import download_files, model_scan, pictures


def projector(sha, size, name, urls):
    # The Hub may mirror only the quant. Allow a separate public source
    # only when both the digest and the repository commit are pinned.
    result = [sha, size, name]
    for url in urls:
        match = re.fullmatch(r"https://huggingface.co/([\w.-]+/[\w.-]+)/resolve/([a-f0-9]{40})/(.+)", url)
        if match:
            result.append(dict(zip(("repo", "revision", "path"), match.groups())))
            break
    return result


def pins():
    setup = model_scan._load_setup()
    if not setup:
        raise RuntimeError("Cannot read the Control installation catalog")
    for build in model_scan.build_sets(setup):
        parts = [s for s in build["slots"] if not s["optional"] and s["role"] in ("model", "shard1", "shard2")]
        if not parts or any(len(s["pins"]) != 1 for s in parts):
            continue
        files = [s["pins"][0] for s in parts]
        if all(f["sha"] and f["size"] for f in files):
            row = dict(family=build["family"], model=build["model"],
                       parts=[[f["sha"], f["size"]] for f in files],
                       extra=sum(p["bytes"] for p in build.get("prepared", [])),
                       companion=any(not s["optional"] and s not in parts for s in build["slots"]))
            readers = [projector(p["sha"], p["size"], p["name"], download_files.urls_for(setup, build, p))
                       for slot in build["slots"] if slot["role"] in ("mmproj", "vision")
                       for p in slot["pins"] if p["sha"] and p["size"]]
            if readers:
                row["projectors"] = readers
            yield row

    # Flash Next is registered shard by shard, outside Control's build_sets.
    for family, reader in pictures.PROJECTOR_BY_FAMILY.items():
        spec = setup.FAMILIES[family]
        for model, build in setup.MODELS.items():
            if family not in build.get("families", ("qwen", "swift", "coder")) or build.get("vision") is False:
                continue
            files = [setup.file_pin(setup.model_hf(spec, model) + setup.model_file(spec, model, i))
                     for i in range(1, setup.model_shards(spec, model) + 1)]
            if all(files):
                yield dict(family=family, model=model, parts=[[sha, size] for size, sha in files],
                           extra=0, companion=False,
                           projectors=[projector(reader.sha256, reader.size, reader.name, [reader.url("https://huggingface.co")])])


if __name__ == "__main__":
    path = root / "app/host/server/hub-pins.json"
    path.write_text(json.dumps(list(pins()), indent=2) + "\n")
