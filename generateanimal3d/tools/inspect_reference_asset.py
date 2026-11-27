"""Inventory a donor rig without changing it or claiming retarget compatibility."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/generateanimal3d/workers"))
from gltf_io import read_glb, accessor
import numpy as np


def inspect(path, source_url, source_page):
    path = Path(path).resolve()
    doc, binary = read_glb(path)
    if len(doc.get("skins", [])) != 1:
        raise ValueError("Expected one skin in this reference asset")
    skin = doc["skins"][0]
    parents = {child: i for i, node in enumerate(doc["nodes"]) for child in node.get("children", [])}
    joints = skin["joints"]
    bones = []
    for index, node_id in enumerate(joints):
        node = doc["nodes"][node_id]
        bones.append({"joint_index": index, "node_index": node_id, "name": node.get("name"),
            "parent_node": parents.get(node_id),
            "parent_joint_index": joints.index(parents[node_id]) if parents.get(node_id) in joints else None,
            "rest_node": {k: node[k] for k in ("matrix", "translation", "rotation", "scale") if k in node}})
    ibm = accessor(doc, binary, skin["inverseBindMatrices"])
    assert ibm.shape == (len(joints), 16) and np.isfinite(ibm).all()
    clips = []
    for animation in doc.get("animations", []):
        tracks = []
        for channel in animation["channels"]:
            sampler = animation["samplers"][channel["sampler"]]
            times = accessor(doc, binary, sampler["input"]).ravel()
            values = accessor(doc, binary, sampler["output"])
            assert np.isfinite(times).all() and np.isfinite(values).all() and np.all(np.diff(times) > 0)
            tracks.append({"node": channel["target"].get("node"), "path": channel["target"]["path"],
                "interpolation": sampler.get("interpolation", "LINEAR"), "keys": len(times),
                "start": float(times.min()), "end": float(times.max()),
                "nonconstant": bool(np.any(np.ptp(values, axis=0) > 1e-7))})
        clips.append({"name": animation.get("name"), "tracks": tracks,
                      "duration": max(t["end"] for t in tracks)})
    primitives = []
    for mesh in doc.get("meshes", []):
        for primitive in mesh["primitives"]:
            attributes = primitive["attributes"]
            positions = accessor(doc, binary, attributes["POSITION"])
            item = {"vertices": len(positions), "position_bounds": [positions.min(0).tolist(), positions.max(0).tolist()],
                    "attributes": list(attributes), "mode": primitive.get("mode", 4)}
            if "WEIGHTS_0" in attributes:
                weights = accessor(doc, binary, attributes["WEIGHTS_0"])
                ids = accessor(doc, binary, attributes["JOINTS_0"])
                assert np.isfinite(weights).all() and np.all(weights >= 0) and ids.max() < len(joints)
                item["weight_sum_error_max"] = float(np.abs(weights.sum(1) - 1).max())
            primitives.append(item)
    result = {"schema_version": 1, "kind": "source_reference_inventory", "source_file": path.name,
        "source_url": source_url, "source_page": source_page, "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size, "asset": doc["asset"], "joint_count": len(joints), "bones": bones,
        "inverse_bind_matrices_column_major": ibm.tolist(), "nodes": doc["nodes"], "scenes": doc.get("scenes"),
        "animations": clips, "primitives": primitives, "integrated_with_agent": False,
        "visual_animation_quality_verified": False,
        "note": "Source rig and animation inventory only. Donor skin weights are not transferable by vertex index to AnimalLift."}
    (path.parent / "source.inventory.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"asset": path.parent.name, "joints": len(joints), "clips": [{"name": c["name"], "duration": c["duration"]} for c in clips],
                      "source_sha256": result["source_sha256"]}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("glb")
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--source-page", required=True)
    args = parser.parse_args()
    inspect(args.glb, args.source_url, args.source_page)
