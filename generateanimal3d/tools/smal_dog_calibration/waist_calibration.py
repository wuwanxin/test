"""Prepare waist pivot trials on one reference dog and transfer to another dog."""

import argparse
import json
from pathlib import Path
import zipfile

import numpy as np

from attach_run import MOTION_TO_MESH, solve_poses
from calibrate import apply, paw_section
from compare import MOTION, apply_skin, load_weights, measure
from inspect_case import read_obj


WAIST = (2, 3, 4)
HIND_CHAINS = ((17, 18, 19, 20), (21, 22, 23, 24))


def segments(vertices, faces, template_weights):
    influence = template_weights[faces].mean(axis=1)
    groups = {
        "waist": [2, 3, 4],
        "hip_and_thigh": [17, 21],
        "knee_and_shin": [18, 22],
        "hock_and_paw": [19, 20, 23, 24],
    }
    return {label: faces[influence[:, columns].sum(axis=1) > .5] for label, columns in groups.items()}


def apply_and_measure(vertices, joints, parents, weights, motion, regions):
    _, _, positions, rotations = solve_poses(joints, parents, motion)
    selected = np.argsort(-weights, axis=1, kind="stable")[:, :4]
    mass = np.take_along_axis(weights, selected, axis=1)
    dense = np.zeros_like(weights)
    np.put_along_axis(dense, selected, mass / mass.sum(axis=1, keepdims=True), axis=1)
    deformed = apply_skin(vertices, joints, dense, positions, rotations)
    for label, group in regions.items():
        if not len(group):
            raise ValueError(f"Empty region: {label}")
    report = {label: measure(vertices, deformed, group) for label, group in regions.items()}
    angles = {}
    for chain in HIND_CHAINS:
        for upper, joint, lower in zip(chain, chain[1:], chain[2:]):
            a = positions[:, upper] - positions[:, joint]
            b = positions[:, lower] - positions[:, joint]
            similarity = np.einsum("fx,fx->f", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            degrees = np.degrees(np.arccos(np.clip(similarity, -1, 1)))
            angles[str(joint)] = {
                "min_inside_angle_deg": float(degrees.min()),
                "min_angle_frame_zero_based": int(degrees.argmin()),
            }
    return report, angles


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--blend", type=float)
    args = cli.parse_args()
    if args.blend is not None and not 0 < args.blend <= .35:
        cli.error("Expected a small blend toward the trunk section center")
    ref = Path("inputs/reference.obj")
    vertices, faces = read_obj(ref)
    with np.load("results/reference-calibrated.npz", allow_pickle=False) as bound:
        rest, parents, template_weights = bound["joints"], bound["parents"], bound["weights"]
    original = load_weights("predictions/reference-calibrated.npz", len(vertices))
    regions = segments(vertices, faces, template_weights)
    with zipfile.ZipFile("inputs/motion.zip") as z:
        with z.open(f"animals_smal_joints/{MOTION}.npy") as f:
            run = np.load(f, allow_pickle=False) @ MOTION_TO_MESH.T
    # Treat the two-paw calibration as the control for this experiment.
    rule = json.loads(Path("paw-anchors.json").read_text(encoding="utf-8"))
    for joint in WAIST:
        _, edges, fractions, coefficients, _ = paw_section(vertices, faces, rest[joint], axis=0)
        rule["overrides"][str(joint)] = {
            "edges": edges.tolist(), "fractions": fractions.tolist(), "coefficients": coefficients.tolist(), "blend": 0,
        }
    trial_blends = [args.blend] if args.blend is not None else [0, .08, .15, .22, .30]
    for blend in trial_blends:
        for joint in WAIST:
            rule["overrides"][str(joint)]["blend"] = blend
        with np.load("results/reference-baseline.npz", allow_pickle=False) as baseline:
            joints = apply(ref, baseline, rule)["joints"]
        changes = {str(i): ((joints[i] - rest[i]) * 1000).round(2).tolist() for i in WAIST}
        stats, minimum_angles = apply_and_measure(vertices, joints, parents, original, run, regions)
        print(json.dumps({"waist_blend": blend, "coordinates_delta_mm": changes,
                          "areas": stats, "min_angles": minimum_angles}))
    if args.blend is not None:
        Path("waist-and-paw-anchors.json").write_text(json.dumps(rule, indent=2), encoding="utf-8")
        for name in ("reference", "holdout"):
            with np.load(f"results/{name}-baseline.npz", allow_pickle=False) as baseline:
                data = apply(Path(f"inputs/{name}.obj"), baseline, rule)
            np.savez_compressed(f"results/{name}-waist.npz", **data)


if __name__ == "__main__":
    main()
