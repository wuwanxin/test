"""Capture and transfer local paw-center anchors on corresponding AnimalLift meshes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from inspect_case import read_obj


DISTAL_JOINTS = (9, 10, 13, 14, 19, 20, 23, 24)


def paw_section(vertices, faces, joint, axis=1):
    """Return the closed contour closest to a rest joint on the given axis."""
    heights = vertices[:, axis] - joint[axis]
    if np.any(abs(heights) <= 1e-10):
        heights = vertices[:, axis] - (joint[axis] + 1e-8)
    contours = {}
    for face in faces:
        edges = tuple(
            tuple(sorted((a, b))) for a, b in zip(face, np.roll(face, -1))
            if heights[a] * heights[b] < 0
        )
        if len(edges) == 2:
            a, b = edges
            contours.setdefault(a, []).append(b)
            contours.setdefault(b, []).append(a)
    remaining = set(contours)
    candidates = []
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        ring = [start]
        neighbors = contours[start]
        if len(neighbors) != 2:
            continue
        previous, current = start, neighbors[0]
        while current in remaining and len(contours[current]) == 2:
            remaining.remove(current)
            ring.append(current)
            previous, current = current, next(p for p in contours[current] if p != previous)
        if current == start and len(ring) >= 3:
            indices = np.asarray(ring)
            ratios = heights[indices[:, 0]] / (heights[indices[:, 0]] - heights[indices[:, 1]])
            ratios = ratios[:, None]
            points = vertices[indices[:, 0]] * (1 - ratios) + vertices[indices[:, 1]] * ratios
            polygon = points[:, [dimension for dimension in range(3) if dimension != axis]]
            polygon = polygon - polygon.mean(axis=0)
            following = np.roll(polygon, -1, axis=0)
            cross = polygon[:, 0] * following[:, 1] - polygon[:, 1] * following[:, 0]
            if abs(cross.sum()) <= 1e-9:
                continue
            # Include the mean as the third vertex of each signed triangle.
            coefficients = (cross + np.roll(cross, 1)) / (3 * cross.sum()) + 1 / (3 * len(points))
            center = coefficients @ points
            candidates.append((np.linalg.norm(center - joint), indices, ratios[:, 0], coefficients, center))
    if not candidates:
        raise ValueError(f"No closed mesh section for position {joint}")
    return min(candidates, key=lambda candidate: candidate[0])


def topology_sha256(faces):
    return hashlib.sha256(faces.astype("<i8").tobytes()).hexdigest()


def capture(mesh, baseline, selected):
    vertices, faces = read_obj(mesh)
    joints = baseline["joints"]
    overrides = {}
    for i in DISTAL_JOINTS:
        distance, edges, alpha, coeff, center = paw_section(vertices, faces, joints[i])
        print(f"{i:2d} initial={joints[i].round(4)} center={center.round(4)} "
              f"distance_mm={1000 * distance:.2f}")
        if i in selected:
            overrides[str(i)] = {
                "edges": edges.tolist(), "fractions": alpha.tolist(), "coefficients": coeff.tolist(),
            }
    return {"topology_sha256": topology_sha256(faces),
            "source_mesh_sha256": baseline["mesh_sha256"].item(), "overrides": overrides}


def apply(mesh, baseline, rules):
    vertices, faces = read_obj(mesh)
    if topology_sha256(faces) != rules["topology_sha256"]:
        raise ValueError("Ordered face indices differ from the calibration mesh")
    result = dict(baseline)
    joints = result["joints"].copy()
    for i, anchor in rules["overrides"].items():
        left, right = np.asarray(anchor["edges"]).T
        t = np.asarray(anchor["fractions"])[:, None]
        joint_id = int(i)
        blend = anchor.get("blend", 1.0)
        center = np.asarray(anchor["coefficients"]) @ ((1 - t) * vertices[left] + t * vertices[right])
        joints[joint_id] += blend * (center - joints[joint_id])
    if not np.isfinite(joints).all():
        raise ValueError("Computed nonfinite rest positions")
    result["joints"] = joints
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mesh", type=Path, required=True)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--rule", type=Path, required=True)
    cli.add_argument("--capture-joints", nargs="*", choices=DISTAL_JOINTS, type=int)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    with np.load(args.baseline, allow_pickle=False) as baseline:
        if hashlib.sha256(args.mesh.read_bytes()).hexdigest() != baseline["mesh_sha256"].item():
            cli.error("baseline must be generated from this exact mesh")
        if args.capture_joints is not None:
            rule = capture(args.mesh, baseline, args.capture_joints)
            args.rule.write_text(json.dumps(rule, indent=2), encoding="utf-8")
        else:
            rule = json.loads(args.rule.read_text(encoding="utf-8"))
        if args.output:
            np.savez_compressed(args.output, **apply(args.mesh, baseline, rule))


if __name__ == "__main__":
    main()
