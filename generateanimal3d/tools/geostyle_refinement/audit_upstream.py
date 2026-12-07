"""Audit the upstream GeoStyle mesh without rewriting its native OBJ."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from compare_corgi import evaluate
from strict_mesh import Mesh, write_json


def same_triangles(source_faces, restored_faces):
    if source_faces.shape != restored_faces.shape:
        return False
    first = np.sort(source_faces, axis=1)
    second = np.sort(restored_faces, axis=1)
    return np.array_equal(first[np.lexsort(first.T)], second[np.lexsort(second.T)])


def exported_structure(path):
    vertices, uv, faces, face_uv = [], [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields[:1] == ["v"]:
            vertices.append([float(value) for value in fields[1:4]])
        elif fields[:1] == ["vt"]:
            uv.append([float(value) for value in fields[1:3]])
        elif fields[:1] == ["f"]:
            corners = [field.split("/") for field in fields[1:]]
            if len(corners) != 3:
                raise ValueError(f"Non-triangle in {path}")
            faces.append([int(corner[0]) - 1 for corner in corners])
            face_uv.append([int(corner[1]) - 1 for corner in corners])
    return tuple(np.asarray(field) for field in (vertices, uv, faces, face_uv))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--exported", type=Path, required=True)
    parser.add_argument("--rig", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = Mesh.read(args.source)
    with np.load(args.upstream, allow_pickle=False) as data:
        before = data["vertices_before"]
        after = data["vertices_after"]
        faces = data["faces"]
        uv = data["uv"].copy()
        uv[:, 1] = 1 - uv[:, 1]
        face_uv = data["face_uv"]

    distances, mapping = cKDTree(source.vertices).query(before)
    tolerance = 2e-6 * np.linalg.norm(np.ptp(source.vertices, axis=0))
    bijective = len(before) == len(source.vertices) and len(np.unique(mapping)) == len(source.vertices)
    coordinate_match = bijective and distances.max() <= tolerance
    topology_match = coordinate_match and same_triangles(source.faces, mapping[faces])
    order_match = coordinate_match and np.array_equal(mapping, np.arange(len(before)))
    faces_match = order_match and np.array_equal(faces, source.faces)
    face_uv_index_match = bool(np.array_equal(face_uv, source.face_uv))
    corner_uv_match = faces_match and np.allclose(uv[face_uv], source.uv[source.face_uv], rtol=0, atol=2e-6)
    out_v, out_uv, out_faces, out_face_uv = exported_structure(args.exported)
    output_faces_match = faces_match and np.array_equal(out_faces, faces)
    output_corner_uv_match = output_faces_match and np.allclose(
        out_uv[out_face_uv], source.uv[source.face_uv], rtol=0, atol=2e-6
    )
    result = {
        "native_vertex_count": len(before),
        "native_triangle_count": len(faces),
        "native_uv_count": len(uv),
        "prepared_max_nearest_source_error_m": float(distances.max()),
        "prepared_geometry_bijection": bool(coordinate_match),
        "same_triangles_ignoring_order_and_winding": bool(topology_match),
        "same_vertex_order": bool(order_match),
        "same_face_order_and_winding": bool(faces_match),
        "same_face_corner_uv_indices": face_uv_index_match,
        "same_face_corner_uv_values_within_obj_precision": bool(corner_uv_match),
        "float64_uv_values_exact": bool(np.array_equal(uv.astype(np.float64), source.uv)),
        "native_export": {
            "vertex_count": len(out_v), "triangle_count": len(out_faces), "uv_count": len(out_uv),
            "same_face_order_and_winding": bool(output_faces_match),
            "same_face_corner_uv_indices": bool(np.array_equal(out_face_uv, source.face_uv)),
            "same_face_corner_uv_values_within_obj_precision": bool(output_corner_uv_match),
        },
        "native_output_bounds_m": np.ptp(after, axis=0).tolist(),
    }
    if topology_match:
        # Use verified correspondence for measurement only, with the original rig and face IDs.
        reordered = after[np.argsort(mapping)]
        delta = np.linalg.norm(reordered - source.vertices, axis=1)
        result["vertex_displacement_m_mean_p95_max"] = [
            float(delta.mean()), float(np.percentile(delta, 95)), float(delta.max())
        ]
        with np.load(args.rig, allow_pickle=False) as rig:
            result["after_mapped_for_measurement"] = evaluate(replace(source, vertices=reordered), rig)
        np.save(args.output.with_name("measured-source-order-vertices.npy"), reordered)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
