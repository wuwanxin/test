"""Retarget the existing AnimalML3D clips onto the two exported characters."""
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from adapt_dog_run import SPINE_RETENTION, adjust_dog_run

study, artifacts = map(Path, sys.argv[1:])
sys.path.insert(0, str(study))
from attach_run import MOTION_TO_MESH, solve_poses
from compare import apply_skin
from run_controls import smooth_spine, spine_only_poses
from inspect_case import read_obj

for animal, clip in (("cat", "catBG_run"), ("corgi", "doggieMN5_runforwardRM")):
    case = Path("motion") / animal
    case.mkdir(parents=True, exist_ok=True)
    mesh = artifacts / f"outputs/refinement/{animal}/final.obj"
    vertices, _ = read_obj(mesh)
    with ZipFile(study / "inputs/motion.zip") as assets:
        with assets.open(f"animals_smal_joints/{clip}.npy") as entry:
            source = np.load(entry, allow_pickle=False) @ MOTION_TO_MESH.T
    with np.load(artifacts / f"outputs/rig/{animal}.npz", allow_pickle=False) as rig:
        joints, parents = rig["joints"], rig["parents"]
    with np.load(artifacts / f"outputs/skin/{animal}.npz", allow_pickle=False) as skin:
        dense = np.zeros((len(vertices), len(joints)))
        np.add.at(dense, (np.arange(len(vertices))[:, None], skin["joints"]), skin["weights"])

    if animal == "cat":
        _, _, positions, rotations = solve_poses(joints, parents, source)
    else:
        offsets, _, positions, rotations = spine_only_poses(joints, parents, source, smooth_spine(source, joints))
        positions, rotations = adjust_dog_run(positions, rotations, parents, offsets)
        rotations_local = rotations.copy()
        rotations_local[:, 1:] = rotations[:, parents[1:]].swapaxes(-1, -2) @ rotations[:, 1:]
        quaternions = Rotation.from_matrix(rotations_local.reshape(-1, 3, 3)).as_quat().reshape(len(source), 35, 4)
        for frame in range(1, len(source)):
            quaternions[frame, (quaternions[frame - 1] * quaternions[frame]).sum(axis=1) < 0] *= -1
        np.savez_compressed(case / "dog-run-v2.npz", rest_offsets=offsets, rotation_xyzw=quaternions,
                            root_translation=positions[:, 0], time_seconds=np.arange(len(source)) / 30,
                            profile="animal_smal_barc_35_v1", clip=clip)
    # In-place preview preserves the limb poses and vertical body movement.
    positions[:, :, 0] -= positions[:, :1, 0] - positions[0, 0, 0]
    positions[:, :, 2] -= positions[:, :1, 2] - positions[0, 0, 2]
    # Choose a repeatable two-contact sequence for the cat and the full short dog clip.
    if animal == "cat":
        distance = np.square(rotations[17:42, 7:25] - rotations[0, 7:25]).sum(axis=(1, 2, 3))
        limit = 17 + int(distance.argmin())
        indices = np.arange(0, limit, 2)
    else:
        indices = np.arange(len(source))
    poses = apply_skin(vertices, joints, dense, positions[indices], rotations[indices])
    if not np.isfinite(poses).all() or np.ptp(poses[:, :, 1], axis=0).max() < .01:
        raise ValueError(f"Invalid or static preview for {animal}")
    np.save(case / "poses.npy", poses.astype(np.float32))
    shutil.copyfile(next((artifacts / "inputs").glob(f"{animal}_original.*")), case / "original.jpg")
    report = {"clip": clip, "source_frames": len(source), "preview_frames": len(poses),
              "delay_ms": 78 if animal == "cat" else 63, "source_job": artifacts.name,
              "joint_count": len(joints), "spine_adjustment": animal == "corgi"}
    if animal == "corgi":
        report.update(adaptation="dog-run-v2", sagittal_spine_retention=SPINE_RETENTION,
                      paw_pitch_limit=True, coordinate_system="AnimalLift canonical, Y up and +X forward",
                      asset_job=artifacts.name)
    (case / "motion.json").write_text(json.dumps(report, indent=2))
    print(animal, report, flush=True)
