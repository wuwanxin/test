"""Each selected preset owns its rig and weights. Shared model outputs stay read-only."""
import copy
import os
import shutil
from pathlib import Path
from .storage import read, write


def contexts(root, task):
    catalog = {p["id"]: p for p in read(root / "references/preset-registry.json")["presets"]}
    matched = read(root / "reports/matching.json")
    if not matched.get("passed"):
        raise RuntimeError("Matching did not pass")
    groups = {}
    for subject in matched["subjects"]:
        groups.setdefault(subject["preset"], []).append(subject["id"])
    result = []
    for preset_id, ids in groups.items():
        folder = root / "bindings" / preset_id
        for name in ("inputs", "references", "contracts", "results", "reports", "logs"):
            (folder / name).mkdir(parents=True, exist_ok=True)
        for name in ("outputs", "exports"):
            link = folder / name
            if not link.exists():
                link.symlink_to(root / name, target_is_directory=True)
            if link.resolve() != (root / name).resolve():
                raise ValueError("Binding context has an invalid shared output link")
        preset = copy.deepcopy(catalog[preset_id])
        source = root / preset["reference_glb"]
        shutil.copyfile(source, folder / "references/reference.glb")
        cfg = copy.deepcopy(task["config"])
        cfg["binding_preset"] = preset
        context = {**task, "job_dir": str(folder), "artifact_root": str(root), "config": cfg,
                   "spec": {**task["spec"], "subjects": [s for s in task["spec"]["subjects"] if s["id"] in ids]}}
        write(folder / "task.json", context)
        result.append((folder, cfg, ids))
    return result
