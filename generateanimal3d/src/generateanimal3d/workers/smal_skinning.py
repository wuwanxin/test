"""M07. Produce skin weights on the current mesh and the fitted SMAL joints."""
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from _context import ANIMALS, B, CONFIG, TASK
from generateanimal3d import adapters
from generateanimal3d.storage import digest, read, write
from smal_assets import final_mesh, joint_names, model_parameters, normals


def predict(mesh, binding, animal, config):
    weights_path = Path(config["weights"])
    if digest(weights_path) != config["sha256"]:
        raise ValueError("UniRig weights do not match the pinned checkpoint")
    import yaml
    task_config = yaml.safe_load(Path(config["config"]).read_text(encoding="utf-8"))
    if Path(task_config["resume_from_checkpoint"]).resolve() != weights_path.resolve():
        raise ValueError("UniRig task points to a different checkpoint")
    root = Path(tempfile.mkdtemp(prefix=f"unirig-{animal}-", dir=B / "outputs/skin"))
    inputs, staging, output = (root / part for part in ("meshes", "staging", "result"))
    inputs.mkdir()
    (staging / animal).mkdir(parents=True)
    (inputs / f"{animal}.obj").symlink_to(mesh.path)
    joints, parents, offsets = (binding[name] for name in ("joints", "parents", "translation"))
    names = joint_names(len(joints))
    tails = joints.copy()
    for index, parent in enumerate(parents):
        children = np.flatnonzero((parents == index) & (np.linalg.norm(joints - joints[index], axis=1) > 1e-6))
        if index == 0:
            children = [25]
        if len(children):
            tails[index] = joints[children[0]]
        else:
            ray = joints[index] - joints[parent]
            tails[index] += .015 * ray / max(np.linalg.norm(ray), 1e-8)
    matrices = np.repeat(np.eye(4, dtype=np.float32)[None], len(joints), axis=0)
    matrices[:, :3, 3] = offsets
    nodes = parents.tolist()
    nodes[0] = None
    vertex_normals, face_normals = normals(mesh)
    np.savez(staging / animal / "raw_data.npz", vertices=mesh.vertices.astype("float32"), faces=mesh.faces,
             vertex_normals=vertex_normals.astype("float32"), face_normals=face_normals.astype("float32"),
             joints=joints.astype("float32"), tails=tails.astype("float32"), parents=nodes, names=names,
             matrix_local=matrices, skin=None, cls="inference")
    environment = os.environ.copy()
    environment.update(PYTHONPATH=os.pathsep.join(str(Path(config["dependency_root"]) / f"deps-{name}")
                                                 for name in ("open3d", "fixes", "common", "unirig", "puppeteer", "extra")),
                       TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", PYOPENGL_PLATFORM="egl")
    source = Path(config["source"])
    with adapters.gpu_lease(CONFIG) as gpu:
        environment["CUDA_VISIBLE_DEVICES"] = gpu
        with (B / "logs" / f"unirig-{animal}.log").open("w", encoding="utf-8") as log:
            subprocess.run([config["python"], source / "run.py", "--task", config["config"], "--seed=12345",
                            "--input_dir", inputs, "--npz_dir", staging, "--output_dir", output],
                           cwd=source, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    with np.load(output / f"{animal}.npz", allow_pickle=False) as predicted:
        order = predicted["names"].tolist()
        if len(order) != len(names) or set(order) != set(names):
            raise ValueError("UniRig did not return the supplied SMAL joint names")
        return predicted["weights"][:, [order.index(name) for name in names]]


def validated(weights):
    if (weights.shape != (3889, 35) or not np.isfinite(weights).all() or (weights < 0).any()
            or (weights.sum(axis=1) <= 0).any()):
        raise ValueError("Invalid input weights on the SMAL vertex and joint domains")
    return weights / weights.sum(axis=1, keepdims=True)


settings = CONFIG["model_build"].get("skinning", {})
subjects = {item["id"]: item for item in TASK["spec"]["subjects"]}
compatible = {item["id"]: item for item in read(B / "reports/compatibility.json")["subjects"]}
template = validated(np.asarray(model_parameters()["weights"]))
output = B / "outputs/skin"
output.mkdir(parents=True, exist_ok=True)
entries = []
for animal in ANIMALS:
    mesh = final_mesh(animal)
    mesh_hash = digest(mesh.path)
    method = settings.get("method", "smal")
    breed = subjects[animal].get("breed")
    profile = CONFIG["model_build"].get("breeds", {}).get(breed)
    if profile and profile["species"] == compatible[animal]["species"]:
        method = profile.get("skin_method", method)
    if method not in ("smal", "unirig", "unirig_smal"):
        raise ValueError(f"Unknown skinning method: {method}")
    with np.load(B / f"outputs/rig/{animal}.npz", allow_pickle=False) as binding:
        if binding["mesh_sha256"].item() != mesh_hash:
            raise ValueError("The skeleton was not located on this mesh version")
        weights = template if method == "smal" else validated(predict(mesh, binding, animal, settings["unirig"]))
    if method == "unirig_smal":
        blend = settings["regional_mix"]
        if not 0 <= blend <= 1:
            raise ValueError("Regional skin mix must be between zero and one")
        influence = np.maximum(template[:, 17:25].sum(axis=1), template[:, 2:6].sum(axis=1))
        fade = np.clip((influence - .08) / .75, 0, 1)[:, None]
        fade = blend * fade * fade * (3 - 2 * fade)
        weights = weights * (1 - fade) + template * fade
    selected = np.argsort(-weights, axis=1, kind="stable")[:, :4]
    top = np.take_along_axis(weights, selected, axis=1)
    retained = top.sum(axis=1, keepdims=True)
    top /= retained
    np.savez_compressed(output / f"{animal}.npz", joints=np.where(top > 0, selected, 0),
                        weights=top, mesh_sha256=mesh_hash)
    entries.append({"id": animal, "method": method, "vertices": len(top), "max_influences": 4,
                    "mesh_sha256": mesh_hash, "minimum_retained_weight": float(retained.min()),
                    "unirig_sha256": settings["unirig"]["sha256"] if method != "smal" else None,
                    "regional_smal_mix_limit": settings["regional_mix"] if method == "unirig_smal" else None})
write(B / "reports/skinning.json", {"module": "M07", "subjects": entries})
