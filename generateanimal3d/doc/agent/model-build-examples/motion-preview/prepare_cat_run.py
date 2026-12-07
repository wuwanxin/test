"""Retarget one complete cat gallop and ground its support phases."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from adapt_dog_run import follow_hierarchy, restrain_spine
from plant_dog_feet import LEGS, plant_feet, swing


def fit_cat_paws(world, offsets, contacts):
    revised = world.copy()
    for leg, chain in enumerate(LEGS):
        ankle, toe = chain[-2:]
        rest = offsets[toe]
        stance = gaussian_filter1d(contacts[:, leg].astype(float), sigma=.55, mode="wrap")
        for frame, blend in enumerate(stance):
            base = world[frame, ankle] @ rest
            pitch = np.arctan2(base[1], base[0])
            yaw = np.arctan2(base[2], max(abs(base[0]), .25 * np.linalg.norm(rest)))
            # Keep a cat's tucked swing; the short contact window settles the paw.
            lo, hi = np.deg2rad([-121, -15] if leg < 2 else [-125, -33])
            held = np.arctan2(rest[1], rest[0]) + np.deg2rad(6)
            pitch = np.clip(pitch, lo, hi) * (1 - blend) + held * blend
            yaw = np.clip(yaw, *np.deg2rad([-22, 22])) * (1 - blend)
            factor = np.cos(pitch)
            target = np.array([factor * np.cos(yaw), np.sin(pitch), abs(factor) * np.sin(yaw)])
            revised[frame, ankle] = swing(world[frame, ankle], rest, target)
            revised[frame, toe] = revised[frame, ankle]
    return revised


def contact_slide(position, contacts, traversal):
    endpoints = position[:, [chain[-1] for chain in LEGS]][:, :, [0, 2]]
    next_endpoints = np.roll(endpoints, -1, axis=0)
    next_endpoints[-1, :, 0] += traversal
    support = contacts & np.roll(contacts, -1, axis=0)
    return float(np.linalg.norm(next_endpoints - endpoints, axis=-1)[support].sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("job", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--spine", default=.62, type=float)
    args = parser.parse_args()
    sys.path.insert(0, str(args.study))
    from attach_run import MOTION_TO_MESH, solve_poses
    from compare import apply_skin
    from inspect_case import read_obj
    from run_controls import smooth_spine, spine_only_poses

    clip = "catBG_run"
    with ZipFile(args.study / "inputs/motion.zip") as archive:
        with archive.open(f"animals_smal_joints/{clip}.npy") as handle:
            original = np.load(handle, allow_pickle=False) @ MOTION_TO_MESH.T
    with np.load(args.job / "outputs/rig/cat.npz", allow_pickle=False) as rig:
        joints, parents = rig["joints"], rig["parents"]
    vertices, _ = read_obj(args.job / "outputs/refinement/cat/final.obj")
    weights = np.zeros((len(vertices), len(joints)))
    with np.load(args.job / "outputs/skin/cat.npz", allow_pickle=False) as skin:
        np.add.at(weights, (np.arange(len(vertices))[:, None], skin["joints"]), skin["weights"])

    # The source repeats this 13-frame gait four times, plus the closing frame.
    source = original[:13]
    paws = [chain[-1] for chain in LEGS]
    paw_height = source[:, paws, 1]
    paw_x = source[:, paws, 0]
    travel = (np.roll(paw_x, -1, axis=0) - np.roll(paw_x, 1, axis=0)) / 2
    contacts = (paw_height <= paw_height.min(axis=0) + .029) & (travel < -.052)
    if contacts.sum(axis=0).min() < 2:
        raise ValueError("Incomplete cat gait support")

    offsets, _, raw_placement, raw_rotations = solve_poses(joints, parents, source)
    _, _, placement, world = spine_only_poses(joints, parents, source, smooth_spine(source, joints))
    restrain_spine(world, parents, args.spine)
    world = fit_cat_paws(world, offsets, contacts)
    placement = follow_hierarchy(placement, world, parents, offsets)
    in_place_x = placement[:, paws, 0]
    forward_stride = (in_place_x - np.roll(in_place_x, -1, axis=0))[contacts & np.roll(contacts, -1, axis=0)]
    step = float(np.median(forward_stride[forward_stride > 0]))
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Could not estimate forward travel from the contact phases")
    traversal = step * len(source)
    progression = np.arange(len(source)) * step
    placement[:, :, 0] += progression[:, None]
    before = apply_skin(vertices, joints, weights, placement, world)
    corrected, world, _, floor = plant_feet(
        placement, world, parents, offsets, source, before, weights, contacts=contacts, loop_travel=traversal)
    after = apply_skin(vertices, joints, weights, corrected, world)
    if not np.isfinite(after).all():
        raise ValueError("Cat motion contains nonfinite vertices")
    np.testing.assert_allclose(np.linalg.norm(corrected[:, 1:] - corrected[:, parents[1:]], axis=-1),
                               np.broadcast_to(np.linalg.norm(offsets[1:], axis=-1), (len(source), len(parents) - 1)),
                               atol=1e-7, rtol=0)
    local = world.copy()
    local[:, 1:] = world[:, parents[1:]].swapaxes(-2, -1) @ world[:, 1:]
    quats = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_quat().reshape(len(source), len(joints), 4)
    for frame in range(1, len(quats)):
        quats[frame, (quats[frame] * quats[frame - 1]).sum(axis=1) < 0] *= -1
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "poses.npy", after.astype(np.float32))
    np.save(out / "previous-cycle.npy", apply_skin(vertices, joints, weights, raw_placement, raw_rotations))
    np.save(out / "camera-track.npy", progression)
    np.savez_compressed(out / "cat-run-v2.npz", rest_offsets=offsets, root_translation=corrected[:, 0],
                        rotation_xyzw=quats, time_seconds=np.arange(len(source)) / 25, contacts=contacts,
                        profile="animal_smal_barc_35_v1", clip=clip)
    report = {"clip": clip, "source_frames": len(original), "preview_frames": len(source),
              "version": "cat-run-v2", "spine_retention": args.spine, "delay_ms": 40, "floor_y": floor,
              "travel_per_cycle": traversal, "stance_frames": contacts.sum(axis=0).tolist(),
              "stance_slide_before": contact_slide(placement, contacts, traversal),
              "stance_slide_after": contact_slide(corrected, contacts, traversal)}
    (out / "motion.json").write_text(json.dumps(report, indent=2))
    shutil.copyfile(next((args.job / "inputs").glob("cat_original.*")), out / "original.jpg")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
