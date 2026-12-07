"""Bake the accepted cat/dog rotation tracks into Godot preview GLBs and check the posed mesh."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.spatial.transform import Rotation


job, study, motion, work = map(Path, sys.argv[1:])
sys.path.insert(0, str(study))
import attach_run
from attach_run import export_glb, mesh_uv
from compare import apply_skin
from inspect_case import read_obj


for animal, release, case in (
    ("cat", "cat-run-v2", motion / "cat-run-v2/candidates/.62/cat"),
    ("corgi", "dog-run-v4", motion / "dog-trunk-final/5/corgi"),
):
    out = work / "assets" / animal
    out.mkdir(parents=True, exist_ok=True)
    mesh_path = job / f"outputs/refinement/{animal}/final.obj"
    vertices, triangles = read_obj(mesh_path)
    with np.load(job / f"outputs/rig/{animal}.npz", allow_pickle=False) as rig:
        joints, parents = rig["joints"], rig["parents"]
    with np.load(job / f"outputs/skin/{animal}.npz", allow_pickle=False) as skin:
        dense = np.zeros((len(vertices), 35))
        np.add.at(dense, (np.arange(len(vertices))[:, None], skin["joints"]), skin["weights"])
    with np.load(case / (release + ".npz"), allow_pickle=False) as action:
        offsets, roots, rotations, times = [action[key] for key in
            ("rest_offsets", "root_translation", "rotation_xyzw", "time_seconds")]
    actual = Rotation.from_quat(rotations.reshape(-1, 4)).as_matrix().reshape(len(times), 35, 3, 3)
    positions = np.empty((len(times), 35, 3))
    positions[:, 0] = roots
    for index, parent in enumerate(parents[1:], 1):
        positions[:, index] = positions[:, parent] + actual[:, parent] @ offsets[index]
        actual[:, index] = actual[:, parent] @ actual[:, index]
    deformed = apply_skin(vertices, joints, dense, positions, actual)
    np.testing.assert_allclose(deformed, np.load(case / "poses.npy", allow_pickle=False), rtol=0, atol=1e-7)
    texture = job / f"outputs/textures/{animal}_uv.png"
    attach_run.RUN = release
    export_glb(out / "character.glb", vertices, triangles, mesh_uv(mesh_path, triangles),
               joints, parents, dense, offsets, rotations, roots, times, texture)
    shutil.copyfile(texture, out / "albedo.png")
    metadata = json.loads((case / "motion.json").read_text())
    metadata["times"] = times.tolist()
    metadata["root_x"] = roots[:, 0].tolist()
    (out / "motion.json").write_text(json.dumps(metadata, indent=2))
    out_diagnostics = work / "raw" / animal
    out_diagnostics.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_diagnostics / "pose-data.npz", mesh=deformed, joints=positions, parents=parents,
                        faces=triangles, root_x=roots[:, 0], rest=joints)
