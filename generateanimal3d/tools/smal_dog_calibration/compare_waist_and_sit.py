"""Compare paw-only and waist-calibrated bindings on running and a captured seated paw lift."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

import attach_run
from attach_run import MOTION_TO_MESH, export_glb, mesh_uv, solve_poses
from compare import MOTION, apply_skin, load_weights, measure
from draw import draw_view
from inspect_case import read_obj
from mocap_pose import load_bvh
from waist_calibration import WAIST, apply_and_measure, segments


SIT_TAKE = "D1_086_KAN02_001.bvh"
SIT_SOURCE_FRAMES = np.arange(16, 61, 2)
SUPPORT_FORELEG = (7, 8, 9, 10)
LIFTING_FORELEG = (11, 12, 13, 14)
DOGS = ("reference", "holdout")
CELLS = (540, 315)


def load_seated_motion(chest_pitch):
    with ZipFile("ai4animation-bvh.zip") as archive:
        source, interval = load_bvh(archive.read(SIT_TAKE))
    source = {name: arr[SIT_SOURCE_FRAMES] for name, arr in source.items()}
    midshoulder = (source["LeftArm"] + source["RightArm"]) / 2
    forward = np.mean(midshoulder - source["Hips"], axis=0)
    forward[1] = 0
    forward /= np.linalg.norm(forward)
    up = np.array([0., 1., 0.])
    sideways = np.cross(forward, up)
    heading = np.stack([forward, up, sideways])
    motion = np.empty((len(SIT_SOURCE_FRAMES), 35, 3))
    hips = source["Hips"]
    head = source["Head"]
    spine1 = source["Spine1"]
    chest = .65 * source["Neck"] + .35 * midshoulder
    motion[:, 0] = motion[:, 1] = hips
    motion[:, 2] = .35 * hips + .65 * spine1
    motion[:, 3] = spine1
    motion[:, 4] = .58 * spine1 + .42 * chest
    motion[:, 5] = .27 * spine1 + .73 * chest
    motion[:, 6] = chest
    motion[:, 15] = .5 * source["Neck"] + .5 * head
    motion[:, 16] = head
    motion[:, 32] = source["HeadEnd"]
    motion[:, 33] = head - 5 * sideways + 6 * up
    motion[:, 34] = head + 5 * sideways + 6 * up
    for source_side, fore, hind in (("Right", 7, 17), ("Left", 11, 21)):
        for i, key in enumerate(("Arm", "ForeArm", "Hand", "HandEnd")):
            motion[:, fore + i] = source[source_side + key]
        for i, key in enumerate(("UpLeg", "Leg", "Foot", "FootEnd")):
            motion[:, hind + i] = source[source_side + key]
    for i, ratio in enumerate(np.linspace(0, 1, 7)):
        if ratio <= .5:
            motion[:, 25 + i] = (1 - 2 * ratio) * source["Tail"] + 2 * ratio * source["Tail1"]
        else:
            motion[:, 25 + i] = (2 - 2 * ratio) * source["Tail1"] + (2 * ratio - 1) * source["Tail1End"]
    motion = (motion - hips[0]) @ heading.T
    # The source dog has longer legs. Lower the chest relative to the lumbar
    # pivot before solving the shorter foreleg's ground contact.
    around_chest = [4, 5, 6, *range(7, 17), 32, 33, 34]
    pivot = motion[:, 3:4]
    lower_chest = Rotation.from_euler("z", chest_pitch, degrees=True).as_matrix()
    motion[:, around_chest] = (motion[:, around_chest] - pivot) @ lower_chest.T + pivot
    return motion, 2 * interval


def combine(frames, path, duration=None):
    panels = []
    for i in range(len(frames[DOGS[0]][0])):
        panel = Image.new("RGB", (2 * CELLS[0], 2 * CELLS[1]))
        for row, dog in enumerate(DOGS):
            for col, series in enumerate(frames[dog]):
                panel.paste(series[i], (col * CELLS[0], row * CELLS[1]))
        panels.append(panel)
    if duration:
        panels[0].save(path, save_all=True, append_images=panels[1:], loop=0, duration=duration)
    return panels


def two_link_directions(start, tip, bend, upper, lower):
    ray = tip - start
    distance = np.clip(np.linalg.norm(ray), abs(upper - lower) + 1e-5, .995 * (upper + lower))
    axis = ray / np.linalg.norm(ray)
    normal = bend - axis * np.dot(bend, axis)
    normal /= np.linalg.norm(normal)
    along = (upper * upper + distance * distance - lower * lower) / (2 * distance)
    elbow = along * axis + np.sqrt(max(upper * upper - along * along, 0)) * normal
    return elbow, distance * axis - elbow


def fit_seated_forelegs(joints, parents, source):
    """Apply contact and reach constraints to the captured pose on a short-legged dog."""
    target = source.copy()
    _, _, points, _ = solve_poses(joints, parents, source)
    lift = np.maximum(source[:, 14, 1] - source[:, 10, 1], 0)
    lift /= lift.max()
    for origin, elbow, wrist, paw in (SUPPORT_FORELEG, LIFTING_FORELEG):
        a, b, c = np.linalg.norm(np.diff(joints[[origin, elbow, wrist, paw]], axis=0), axis=1)
        for i, pose in enumerate(points):
            support_y = min(pose[20, 1], pose[24, 1])
            start = pose[origin]
            tip = pose[wrist].copy()
            raise_amount = lift[i] if origin == LIFTING_FORELEG[0] else 0
            tip[1] = support_y + (.9 * c) + .52 * (a + b) * raise_amount
            bend = pose[elbow] - start
            if origin == LIFTING_FORELEG[0]:
                tip[0] = start[0] + (.10 + .42 * raise_amount) * (a + b)
                tip[2] = start[2] + .12 * (a + b) * raise_amount
                bend = np.array([-0.7, -1, .15])
            vertical = tip[1] - start[1]
            horizontal = tip[[0, 2]] - start[[0, 2]]
            reach = np.sqrt(max((.985 * (a + b)) ** 2 - vertical**2, 0))
            if np.linalg.norm(horizontal) > reach:
                tip[[0, 2]] = start[[0, 2]] + horizontal * reach / np.linalg.norm(horizontal)
            upper, lower = two_link_directions(start, tip, bend, a, b)
            target[i, elbow] = target[i, origin] + upper
            target[i, wrist] = target[i, elbow] + lower
            foot = np.array([.43589 + .46 * raise_amount, -.9 + .46 * raise_amount, 0])
            target[i, paw] = target[i, wrist] + c * foot / np.linalg.norm(foot)
    return target


def test(dog, motions):
    mesh = Path(f"inputs/{dog}.obj")
    vertices, faces = read_obj(mesh)
    uv = mesh_uv(mesh, faces)
    with np.load(f"results/{dog}-calibrated.npz", allow_pickle=False) as prior:
        base, parents, template_weights = prior["joints"], prior["parents"], prior["weights"]
    with np.load(f"results/{dog}-waist.npz", allow_pickle=False) as result:
        changed = result["joints"]
    control = load_weights(f"predictions/{dog}-calibrated.npz", len(vertices))
    adjusted = load_weights(f"predictions/{dog}-waist.npz", len(vertices))
    regions = segments(vertices, faces, template_weights)
    record = {"waist_lowering_mm": ((base - changed)[list(WAIST), 1] * 1000).tolist(), "motion": {}}
    previews = {}
    for label, (source, step) in motions.items():
        attach_run.RUN = MOTION if label == "run" else "AI4Animation_seated_paw"
        record["motion"][label] = {}
        views = []
        for variant, joints, weights in (("paw-only", base, control),
                                         ("waist-only-change", changed, control),
                                         ("waist-rebound", changed, adjusted)):
            driven = fit_seated_forelegs(joints, parents, source) if label == "sit" else source
            results, angles = apply_and_measure(vertices, joints, parents, weights, driven, regions)
            details = {"areas": results, "min_hind_angles": angles}
            record["motion"][label][variant] = details
            if variant == "waist-only-change":
                continue
            offsets, rotations, positions, world = solve_poses(joints, parents, driven)
            out = Path(f"results/{dog}-{variant}-{label}.glb")
            times = np.arange(len(source)) * step
            dense, _ = export_glb(out, vertices, faces, uv, joints, parents, weights, offsets, rotations,
                                  positions[:, 0], times, Path(f"inputs/{dog}.png"))
            deformed = apply_skin(vertices, joints, dense, positions, world)
            if not np.isfinite(deformed).all():
                raise ValueError(f"Invalid posed mesh for {out}")
            if label == "sit":
                i = int(np.argmax(positions[:, 14, 1] - positions[:, 10, 1]))
                details["strongest_lift"] = {
                    "source_frame": int(SIT_SOURCE_FRAMES[i]),
                    "target_forepaw_height_gap_mm": float(1000 * (positions[i, 14, 1] - positions[i, 10, 1])),
                    "target_front_support_vs_lowest_hind_paw_mm":
                        float(1000 * (positions[i, 10, 1] - min(positions[i, 20, 1], positions[i, 24, 1]))),
                }
            translation = positions[:, :1] - positions[0, :1]
            if label == "sit":
                translation[..., 1] = 0
            stable = deformed - translation
            views.append((variant, stable))
        view = "sit_oblique" if label == "sit" else "left"
        framing = np.concatenate([vertices, *(frames.reshape(-1, 3) for _, frames in views)])
        previews[label] = [
            [draw_view(frame, faces, framing, view, CELLS, title=f"{dog} / {variant} / {label}")
             for frame in frames]
            for variant, frames in views
        ]
    overlay = draw_view(vertices, faces, vertices, "left", CELLS, changed, parents, baseline=base,
                        title=f"{dog} / waist rest pivots / orange: prior, blue: adjusted", labels=True)
    return record, previews, overlay


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--chest-pitch", type=float, default=-27)
    args = cli.parse_args()
    with ZipFile("inputs/motion.zip") as archive:
        with archive.open(f"animals_smal_joints/{MOTION}.npy") as f:
            run = np.load(f, allow_pickle=False) @ MOTION_TO_MESH.T
    sit, step = load_seated_motion(args.chest_pitch)
    motions = {"run": (run, 1 / 30), "sit": (sit, step)}
    records, views = {}, {"run": {}, "sit": {}}
    overlays = Image.new("RGB", (2 * CELLS[0], CELLS[1]))
    for i, dog in enumerate(DOGS):
        records[dog], preview, overlay = test(dog, motions)
        overlays.paste(overlay, (i * CELLS[0], 0))
        for label in motions:
            views[label][dog] = preview[label]
    overlays.save("results/waist-rest.png")
    combine(views["run"], "results/run-waist-comparison.gif", duration=95)
    sit_frames = combine(views["sit"], "results/sit-paw-comparison.gif", duration=75)
    sit_frames[10].save("results/sit-paw-comparison.png")
    Path("results/followup.json").write_text(json.dumps({
        "run_clip": MOTION, "sit_take": SIT_TAKE, "sit_source_frames_zero_based": SIT_SOURCE_FRAMES.tolist(),
        "seated_chest_pitch_correction_deg": args.chest_pitch,
        "dogs": records,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
