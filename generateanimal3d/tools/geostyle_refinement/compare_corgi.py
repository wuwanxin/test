"""Measure before/after geometry using the same mesh topology and joint regressor."""
import argparse
from pathlib import Path

import numpy as np
import trimesh

from strict_mesh import Mesh, audit, write_json


def trunk_sections(surface, hip, chest):
    sections = {}
    for label, proportion in (("rear_mid", .4), ("middle", .5), ("front_mid", .6)):
        x = hip + proportion * (chest - hip)
        section = surface.section(plane_origin=[x, 0., 0.], plane_normal=[1., 0., 0.])
        loops = []
        if section is not None:
            for line in section.discrete:
                if len(line) >= 4 and np.allclose(line[0], line[-1]):
                    y, z = line[:, 1], line[:, 2]
                    area = .5 * abs(float(y[:-1] @ z[1:] - y[1:] @ z[:-1]))
                    loops.append((area, float(np.ptp(z)), float(np.ptp(y))))
        if loops:
            area, width, depth = max(loops)
            sections[label] = {"width_m": width, "depth_m": depth, "area_m2": area,
                               "hips_to_chest_fraction": proportion}
        else:
            sections[label] = None
    return sections


def evaluate(mesh, rig):
    vertices = mesh.vertices
    extent = np.ptp(vertices, axis=0)
    joint_positions = rig["regressor"] @ vertices
    joints = dict(zip(rig["names"], joint_positions))
    surface = trimesh.Trimesh(vertices=vertices, faces=mesh.faces, process=False)
    names = ["Hips", "Chest"]
    legs = {}
    for region in ("Front", "Hind"):
        for side in ("L", "R"):
            chain = [f"{region}_{link}_{side}" for link in ("Upper", "Lower", "Pastern", "Paw")]
            points = np.array([joints[name] for name in chain])
            legs[f"{region}_{side}"] = {
                "joint_chain_length_m": float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
                "vertical_drop_m": float(points[0, 1] - points[-1, 1]),
            }
            names.extend(chain)
    clearance_center = (joints["Chest"][0] + joints["Hips"][0]) / 2
    center_z = np.median(vertices[:, 2])
    intersections, _, _ = surface.ray.intersects_location(
        [[clearance_center, vertices[:, 1].min() - extent[1], center_z]], [[0., 1., 0.]]
    )
    spans = np.sort(intersections[:, 1]).reshape(-1, 2)
    if not len(spans):
        raise ValueError("Centerline ray missed the body mesh")
    belly_y = spans[np.diff(spans, axis=1).argmax(), 0]
    signed = trimesh.proximity.signed_distance(surface, np.array([joints[name] for name in names]))
    torso_length = abs(joints["Chest"][0] - joints["Hips"][0])
    floor = float(vertices[:, 1].min())
    return {
        "bounds_m": extent.tolist(),
        "chest_to_hips_horizontal_m": float(torso_length),
        "chest_to_hips_over_chest_height": float(torso_length / (joints["Chest"][1] - floor)),
        "mid_belly_clearance_over_height_estimate": float((belly_y - floor) / extent[1]),
        "trunk_cross_sections": trunk_sections(surface, joints["Hips"][0], joints["Chest"][0]),
        "leg_lengths": legs,
        "joint_surface_distance_m_positive_inside": dict(zip(names, signed.tolist())),
        "joint_positions_m": {name: joints[name].tolist() for name in names},
        "watertight": bool(surface.is_watertight),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--refined", type=Path, required=True)
    parser.add_argument("--rig", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    before, after = Mesh.read(args.source), Mesh.read(args.refined)
    topology = audit(before, after)
    edges = np.unique(np.sort(before.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    b0, b1 = before.vertices[edges].transpose(1, 0, 2)
    a0, a1 = after.vertices[edges].transpose(1, 0, 2)
    ratios = np.linalg.norm(a1 - a0, axis=1) / np.linalg.norm(b1 - b0, axis=1)
    displacement = np.linalg.norm(after.vertices - before.vertices, axis=1)
    with np.load(args.rig, allow_pickle=False) as rig:
        np.testing.assert_array_equal(rig["faces"], before.faces)
        head = (rig["regressor"] @ before.vertices)[rig["names"].tolist().index("Head")]
        front_of_head = before.vertices[:, 0] >= head[0]
        metrics = {
            "before": evaluate(before, rig),
            "after": evaluate(after, rig),
            "edge_length_ratio_min_p01_median_p99_max": np.percentile(ratios, [0, 1, 50, 99, 100]).tolist(),
            "vertex_displacement_m_mean_p95_max": [float(displacement.mean()),
                                                   float(np.percentile(displacement, 95)),
                                                   float(displacement.max())],
            "vertices_ahead_of_source_head_joint": int(front_of_head.sum()),
            "mean_head_region_displacement_m": float(displacement[front_of_head].mean())
            if front_of_head.any() else None,
            "topology": topology,
        }
    write_json(args.output, metrics)


if __name__ == "__main__":
    main()
