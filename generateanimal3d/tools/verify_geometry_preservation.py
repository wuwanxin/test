"""Compare model OBJ against both GLBs, including their serialized rest skinning."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/generateanimal3d/workers"))
from gltf_io import read_glb, accessor, trs_matrix


def inspect(job):
    job = Path(job).resolve()
    subjects = json.loads((job / "task.json").read_text())["spec"]["subjects"]
    result = {"passed": False, "scope": "Mesh geometry and serialized binding rest pose; excludes animated poses and fur silhouette", "subjects": []}
    for subject in subjects:
        name = subject["id"]
        vertices = np.array([[float(v) for v in line.split()[1:4]]
            for line in (job / "outputs/meshes" / (name + "_mesh.obj")).read_text().splitlines() if line.startswith("v ")])
        mapping = np.load(job / "exports" / name / "binding.npz")["source_vertex"]
        checks = []
        for filename in ("character_static.glb", "character.glb"):
            doc, binary = read_glb(job / "exports" / name / filename)
            mesh_node = next(i for i, n in enumerate(doc["nodes"]) if "mesh" in n and "skin" in n)
            node = doc["nodes"][mesh_node]
            primitive = doc["meshes"][node["mesh"]]["primitives"][0]
            attributes = primitive["attributes"]
            exported = accessor(doc, binary, attributes["POSITION"])
            assert np.array_equal(exported, vertices[mapping].astype(np.float32))
            parents = {child: i for i, n in enumerate(doc["nodes"]) for child in n.get("children", [])}
            cache = {}
            def world(index):
                if index not in cache:
                    n = doc["nodes"][index]
                    local = np.array(n["matrix"]).reshape(4, 4, order="F") if "matrix" in n else trs_matrix(n)
                    cache[index] = world(parents[index]) @ local if index in parents else local
                return cache[index]
            skin = doc["skins"][node["skin"]]
            inverse_bind = np.array([m.reshape(4, 4, order="F") for m in accessor(doc, binary, skin["inverseBindMatrices"])])
            matrices = np.linalg.inv(world(mesh_node)) @ np.array([world(i) for i in skin["joints"]]) @ inverse_bind
            weights = accessor(doc, binary, attributes["WEIGHTS_0"])
            ids = accessor(doc, binary, attributes["JOINTS_0"]).astype(int)
            combined = np.einsum("nk,nkij->nij", weights, matrices[ids])
            rest = np.einsum("nij,nj->ni", combined, np.c_[exported, np.ones(len(exported))])[:, :3]
            drift = float(np.abs(rest - exported).max())
            assert drift < 1e-6, f"Rest skin deformation detected: {name} {filename} {drift}"
            checks.append({"file": filename, "position_arrays_equal_to_model_float32": True,
                "rest_skin_max_coordinate_drift_m": drift, "animations_in_file": len(doc.get("animations", []))})
        result["subjects"].append({"subject": name, "model_vertices": len(vertices), "uv_seam_split_vertices": len(mapping),
            "model_bounds": [vertices.min(0).tolist(), vertices.max(0).tolist()], "checks": checks})
    result["passed"] = True
    path = job / "reports/geometry-preservation-audit.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    inspect(parser.parse_args().job)
