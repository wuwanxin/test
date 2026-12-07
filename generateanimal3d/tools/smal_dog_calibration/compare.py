"""Bind two AnimalLift dogs and compare changes on the same AnimalML3D clip."""

import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw

import attach_run
from attach_run import MOTION_TO_MESH, export_glb, mesh_uv, solve_poses
from calibrate import paw_section
from draw import draw_view
from inspect_case import read_obj


MOTION = "doggieMN5_runforwardRM"
DOGS = ("reference", "holdout")
PAW_JOINTS = (20, 24)
CELLS = (450, 290)


def load_weights(path, count):
    with np.load(path, allow_pickle=False) as prediction:
        names = prediction["names"].tolist()
        weights = prediction["weights"][:, [names.index(f"SMAL_{i:02d}") for i in range(35)]]
    if weights.shape != (count, 35) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError(f"Invalid UniRig skin prediction: {path}")
    if np.any(weights.sum(axis=1) <= 0):
        raise ValueError(f"Missing UniRig weights: {path}")
    return weights / weights.sum(axis=1, keepdims=True)


def face_area(vertices, faces):
    a = vertices[..., faces[:, 1], :] - vertices[..., faces[:, 0], :]
    b = vertices[..., faces[:, 2], :] - vertices[..., faces[:, 0], :]
    return np.linalg.norm(np.cross(a, b), axis=-1) / 2


def apply_skin(vertices, joints, weights, positions, rotations):
    shift = positions - np.einsum("fjxy,jy->fjx", rotations, joints)
    return (np.einsum("vj,fjxy,vy->fvx", weights, rotations, vertices, optimize=True)
            + np.einsum("vj,fjx->fvx", weights, shift, optimize=True))


def measure(vertices, deformed, faces):
    area = face_area(vertices, faces)
    eligible = area > 1e-8
    ratio = face_area(deformed, faces[eligible]) / area[eligible]
    collapse = (ratio < .5).mean(axis=1)
    stretch = (ratio > 2).mean(axis=1)
    return {
        "faces": int(eligible.sum()),
        "peak_less_than_half_area_pct": float(100 * collapse.max()),
        "peak_more_than_double_area_pct": float(100 * stretch.max()),
        "mean_absolute_log_area_change": float(abs(np.log(np.maximum(ratio, 1e-6))).mean()),
    }


def comparison(dog, source_motion):
    mesh = Path(f"inputs/{dog}.obj")
    vertices, faces = read_obj(mesh)
    with np.load(f"results/{dog}-baseline.npz", allow_pickle=False) as baseline:
        rest, parents, template_weights = baseline["joints"], baseline["parents"], baseline["weights"]
    with np.load(f"results/{dog}-calibrated.npz", allow_pickle=False) as calibrated:
        adjusted = calibrated["joints"]
    placements = {
        str(j): {
            "displacement_mm": 1000 * float(np.linalg.norm(adjusted[j] - rest[j])),
            "original_section_offset_mm": 1000 * paw_section(vertices, faces, rest[j])[0],
            "calibrated_section_offset_mm": 1000 * paw_section(vertices, faces, adjusted[j])[0],
        }
        for j in PAW_JOINTS
    }
    regions = {
        "hind_paws": faces[template_weights[faces][..., [19, 20, 23, 24]].sum(axis=-1).mean(axis=1) > .55],
        "hind_legs_and_paws": faces[template_weights[faces][..., 17:25].sum(axis=-1).mean(axis=1) > .55],
    }
    uv = mesh_uv(mesh, faces)
    times = np.arange(len(source_motion)) / 30
    original_weights = load_weights(f"predictions/{dog}-baseline.npz", len(vertices))
    new_weights = load_weights(f"predictions/{dog}-calibrated.npz", len(vertices))
    variants = [
        ("baseline", rest, original_weights),
        ("joints-only", adjusted, original_weights),
        ("calibrated", adjusted, new_weights),
    ]
    measurements, previews = {}, {}
    for label, joints, weights in variants:
        offsets, rotations, positions, world = solve_poses(joints, parents, source_motion)
        path = Path(f"results/{dog}-{label}.glb")
        dense, kept = export_glb(
            path, vertices, faces, uv, joints, parents, weights, offsets, rotations,
            positions[:, 0], times, Path(f"inputs/{dog}.png"),
        )
        deformed = apply_skin(vertices, joints, dense, positions, world)
        np.testing.assert_allclose(
            apply_skin(vertices, joints, dense, joints[None], np.broadcast_to(np.eye(3), (1, 35, 3, 3)))[0],
            vertices, atol=1e-7,
        )
        if not np.isfinite(deformed).all():
            raise ValueError(f"Nonfinite deformed mesh for {path}")
        # Cancel locomotion for side-by-side inspection. The GLB retains root motion.
        stabilized = deformed - (positions[:, :1] - positions[:1, :1])
        measurements[label] = {group: measure(vertices, deformed, parts) for group, parts in regions.items()}
        measurements[label]["minimum_top_four_weight_mass"] = float(kept.min())
        if label != "joints-only":
            previews[label] = [
                draw_view(frame, faces, vertices, "left", CELLS, title=f"{dog} / {label} / frame {i + 1}")
                for i, frame in enumerate(stabilized)
            ]
    return {"paw_placement": placements, "motion": measurements}, previews


def draw_sections(records):
    cell = (400, 310)
    canvas = Image.new("RGB", (cell[0] * 2, cell[1] * 2), "#fafaf8")
    for row, dog in enumerate(DOGS):
        vertices, faces = read_obj(Path(f"inputs/{dog}.obj"))
        with np.load(f"results/{dog}-baseline.npz", allow_pickle=False) as baseline:
            rest = baseline["joints"]
        with np.load(f"results/{dog}-calibrated.npz", allow_pickle=False) as calibrated:
            adjusted = calibrated["joints"]
        for column, joint in enumerate(PAW_JOINTS):
            _, edges, alpha, _, center = paw_section(vertices, faces, rest[joint])
            boundary = vertices[edges[:, 0]] * (1 - alpha[:, None]) + vertices[edges[:, 1]] * alpha[:, None]
            x, y = column * cell[0], row * cell[1]

            def project(points):
                return (points[:, [0, 2]] - center[[0, 2]]) * 4200 + [x + 200, y + 148]

            pen = ImageDraw.Draw(canvas)
            pen.polygon([tuple(p) for p in project(boundary)], fill="#e5efef", outline="#3f6c73", width=2)
            pt1, pt2 = project(np.stack([rest[joint], adjusted[joint]]))
            pen.line((tuple(pt1), tuple(pt2)), width=3, fill="#899798")
            for (px, py), color in ((pt1, "#ba542a"), (pt2, "#087b92")):
                pen.ellipse((px - 6, py - 6, px + 6, py + 6), fill=color, outline="white", width=1)
            result = records[dog]["paw_placement"][str(joint)]
            before = result["original_section_offset_mm"]
            after = result["calibrated_section_offset_mm"]
            pen.text((x + 16, y + 12), f"{dog} / rear paw / SMAL_{joint:02d}", fill="#223b43")
            pen.text((x + 16, y + 283), f"Baseline  {before:.2f} mm", fill="#ba542a")
            pen.text((x + 200, y + 283), f"Calibrated  {after:.2f} mm", fill="#087b92")
    canvas.save("results/paw-sections.png")


def main():
    attach_run.RUN = MOTION
    with zipfile.ZipFile("inputs/motion.zip") as archive:
        with archive.open(f"animals_smal_joints/{MOTION}.npy") as file:
            source_motion = np.load(file, allow_pickle=False) @ MOTION_TO_MESH.T
    if source_motion.shape[1:] != (35, 3) or not np.isfinite(source_motion).all():
        raise ValueError("Expected a finite 35-joint AnimalML3D sequence")
    records, renders = {}, {}
    for dog in DOGS:
        records[dog], renders[dog] = comparison(dog, source_motion)
    Path("results/comparison.json").write_text(json.dumps({
        "motion": MOTION, "frames": len(source_motion), "glb_preview_fps": 30, "dogs": records,
    }, indent=2), encoding="utf-8")
    draw_sections(records)
    frames = []
    for frame in range(len(source_motion)):
        canvas = Image.new("RGB", (2 * CELLS[0], 2 * CELLS[1]))
        for y, dog in enumerate(DOGS):
            for x, variant in enumerate(("baseline", "calibrated")):
                canvas.paste(renders[dog][variant][frame], (x * CELLS[0], y * CELLS[1]))
        frames.append(canvas)
    frames[0].save("results/run-comparison.gif", save_all=True, append_images=frames[1:], duration=95, loop=0)


if __name__ == "__main__":
    main()
