"""Prepare a forward-running Corgi preview using the existing dog motion."""
import json
import os
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from adapt_dog_run import adjust_dog_run
from dog_body_flow import body_flow
from plant_dog_feet import LEGS, plant_feet


study, job, output = map(Path, sys.argv[1:])
sys.path.insert(0, str(study))
from attach_run import MOTION_TO_MESH
from compare import apply_skin
from inspect_case import read_obj
from run_controls import smooth_spine, spine_only_poses


clip = "doggieMN5_runforwardRM"
with ZipFile(study / "inputs/motion.zip") as archive:
    with archive.open(f"animals_smal_joints/{clip}.npy") as handle:
        source = (np.load(handle, allow_pickle=False) @ MOTION_TO_MESH.T)[:-1]
joints, parents = (lambda d: (d["joints"], d["parents"]))(np.load(job / "outputs/rig/corgi.npz"))
verts, _ = read_obj(job / "outputs/refinement/corgi/final.obj")
weights = np.zeros((len(verts), len(joints)))
with np.load(job / "outputs/skin/corgi.npz") as skin:
    np.add.at(weights, (np.arange(len(verts))[:, None], skin["joints"]), skin["weights"])

offsets, _, placement, world = spine_only_poses(joints, parents, source, smooth_spine(source, joints))
placement, world = adjust_dog_run(placement, world, parents, offsets)
trunk_flex = float(os.environ.get("PET_DOG_TRUNK_FLEX_DEG", "0"))
clip_version = "dog-run-v4" if trunk_flex else "dog-run-v3"
if trunk_flex:
    placement, world = body_flow(placement, world, parents, offsets, source, trunk_flex)
placement[:, :, 0] -= (placement[:, :1, 0] - placement[0, 0, 0]) * .22
raw_mesh = apply_skin(verts, joints, weights, placement, world)
corrected, world, contacts, floor = plant_feet(placement, world, parents, offsets, source, raw_mesh, weights)
poses = apply_skin(verts, joints, weights, corrected, world)


def stance_motion(points):
    toes = points[:, [chain[-1] for chain in LEGS]][:, :, [0, 2]]
    return [float(np.linalg.norm(np.diff(toes[:, leg], axis=0), axis=-1)[active[:-1] & active[1:]].sum())
            for leg, active in enumerate(contacts.T)]


assert np.isfinite(poses).all() and contacts.sum(axis=0).min() >= 2
local = world.copy()
local[:, 1:] = world[:, parents[1:]].swapaxes(-1, -2) @ world[:, 1:]
quats = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_quat().reshape(len(source), len(joints), 4)
for frame in range(1, len(quats)):
    quats[frame, (quats[frame] * quats[frame - 1]).sum(axis=1) < 0] *= -1
output.mkdir(parents=True, exist_ok=True)
np.save(output / "poses.npy", poses.astype(np.float32))
follow = corrected[:, 0] - corrected[0, 0]
np.save(output / "camera-track.npy", follow[:, 0])
np.savez_compressed(output / f"{clip_version}.npz", rest_offsets=offsets, root_translation=corrected[:, 0],
                    rotation_xyzw=quats, time_seconds=np.arange(len(source)) / 25, contacts=contacts,
                    profile="animal_smal_barc_35_v1", clip=clip)
report = {"clip": clip, "version": clip_version, "preview_frames": len(poses), "delay_ms": 40,
          "extra_trunk_flex_degrees": trunk_flex,
          "forward_travel": float(follow[-1, 0]), "floor_y": floor, "stance_frames": contacts.sum(axis=0).tolist(),
          "stance_slide_before": stance_motion(placement), "stance_slide_after": stance_motion(corrected)}
(output / "motion.json").write_text(json.dumps(report, indent=2))
shutil.copyfile(next((job / "inputs").glob("corgi_original.*")), output / "original.jpg")
print(json.dumps(report, indent=2), flush=True)
