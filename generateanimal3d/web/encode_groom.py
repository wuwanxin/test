"""Convert an Alembic groom and its anchors to the Three.js preview format."""
import json
import struct
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/generateanimal3d/workers"))
from gltf_io import accessor, read_glb


LIMIT = 16000
SAMPLES = 10


def normalized(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if (lengths < 1e-9).any():
        raise ValueError("Degenerate groom anchor faces")
    return vectors / lengths


def encode(package, glb, destination):
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    result = bpy.ops.wm.alembic_import(filepath=str(package / "hair.abc"), as_background_job=False, set_frame_range=False)
    if result != {"FINISHED"}:
        raise ValueError("Could not read Alembic groom")
    with np.load(package / "hair-anchors.npz", allow_pickle=False) as archive:
        groups = archive["groups"].tolist()
        ends = archive["group_offsets"]
        triangle = archive["triangle"]
        barycentric = archive["barycentric"]

    doc, blob = read_glb(glb)
    primitive, = doc["meshes"][0]["primitives"]
    vertices = accessor(doc, blob, primitive["attributes"]["POSITION"])
    indices = accessor(doc, blob, primitive["indices"]).reshape(-1, 3)
    if triangle.min() < 0 or triangle.max() >= len(indices):
        raise ValueError("Groom triangles do not belong to the GLB")
    if len(ends) != len(groups) + 1 or ends[-1] != len(triangle):
        raise ValueError("Groom group offsets do not match its anchors")
    np.testing.assert_allclose(barycentric.sum(axis=1), 1, atol=1e-5)

    faces = []
    weights = []
    offsets = []
    max_error = 0.0
    for group, start, end in zip(groups, ends[:-1], ends[1:]):
        obj = bpy.context.scene.objects[group]
        count = end - start
        if obj.type != "CURVES" or count != len(obj.data.curves) or not count:
            raise ValueError(f"Unexpected grooming curves: {group}")
        point_count = len(obj.data.points)
        ranges = np.empty(count + 1, dtype=np.int32)
        obj.data.curve_offset_data.foreach_get("value", ranges)
        samples = np.unique(np.diff(ranges))
        if len(samples) != 1 or samples[0] < SAMPLES:
            raise ValueError(f"Inconsistent grooming curve samples: {group}")
        raw = np.empty(point_count * 3, dtype=np.float32)
        obj.data.attributes["position"].data.foreach_get("vector", raw)
        points = raw.reshape(count, samples[0], 3)
        matrix = np.asarray(obj.matrix_world, dtype=np.float32)
        points = points @ matrix[:3, :3].T + matrix[:3, 3]
        points = points[..., [0, 2, 1]] * np.array([1, 1, -1], dtype=np.float32)

        group_faces = triangle[start:end]
        group_weights = barycentric[start:end]
        corners = vertices[indices[group_faces]]
        roots = (corners * group_weights[..., None]).sum(axis=1)
        error = np.linalg.norm(points[:, 0] - roots, axis=-1)
        max_error = max(max_error, float(error.max()))
        if not np.isfinite(points).all() or max_error > 3e-6:
            raise ValueError(f"Alembic groom and GLB bind positions differ: {group}, max error {max_error}")

        budget = min(count, max(1, int(LIMIT * count / len(triangle))))
        rows = ((np.arange(budget) + .5) * count / budget).astype(int)
        columns = np.rint(np.linspace(0, samples[0] - 1, SAMPLES)).astype(int)
        selected = corners[rows]
        edge = selected[:, 1] - selected[:, 0]
        tangent = normalized(edge)
        normal = normalized(np.cross(edge, selected[:, 2] - selected[:, 0]))
        bitangent = np.cross(normal, tangent)
        basis = np.stack((tangent, bitangent, normal), axis=-1)
        delta = points[rows[:, None], columns] - roots[rows, None]
        delta[:, 0] = 0
        offsets.append(delta @ basis)
        faces.append(group_faces[rows])
        weights.append(group_weights[rows])

    strands = sum(len(face) for face in faces)
    pending = destination.with_suffix(".tmp")
    with pending.open("wb") as stream:
        stream.write(struct.pack("<4sIII", b"GHR1", strands, SAMPLES, len(indices)))
        stream.write(np.concatenate(faces).astype("<u4").tobytes())
        stream.write(np.concatenate(weights).astype("<f4").tobytes())
        stream.write(np.concatenate(offsets).astype("<f4").tobytes())
    pending.replace(destination)
    print(json.dumps({"source_curves": len(triangle), "preview_curves": strands,
                      "points_per_curve": SAMPLES, "max_root_error": max_error}), flush=True)


if __name__ == "__main__":
    encode(*(Path(arg) for arg in sys.argv[sys.argv.index("--") + 1:]))
