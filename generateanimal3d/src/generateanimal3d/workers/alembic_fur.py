"""M08. Decode the AnimalLift groom against final geometry, then verify Alembic."""
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _context import ANIMALS, B, CONFIG
from generateanimal3d.storage import digest, write
from smal_assets import array_hash, final_mesh

source = Path(CONFIG["animallift"]["source"])
sys.path.insert(0, str(source))
import load_blender as animal_lift


Y_UP_TO_BLENDER = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))


def delete_objects():
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def build_body(mesh):
    body_data = bpy.data.meshes.new("AnchorSurface")
    body_data.from_pydata(mesh.vertices.tolist(), [], mesh.faces.tolist())
    uv = body_data.uv_layers.new(name="AnimalLiftUV")
    uv.data.foreach_set("uv", mesh.uv[mesh.face_uv].astype("float32").reshape(-1))
    body = bpy.data.objects.new("AnchorSurface", body_data)
    bpy.context.collection.objects.link(body)
    body.matrix_world = Y_UP_TO_BLENDER
    return body


def verify_archive(path, expected):
    delete_objects()
    status = bpy.ops.wm.alembic_import(filepath=str(path), as_background_job=False, set_frame_range=False)
    if status != {"FINISHED"}:
        raise ValueError(f"Alembic import did not complete: {status}")
    objects = {obj.name: obj for obj in bpy.context.scene.objects}
    if set(objects) != set(expected) or any(obj.type != "CURVES" for obj in objects.values()):
        raise ValueError(f"Unexpected objects in Alembic round trip: {list(objects)}")
    max_error = 0.0
    for name, points in expected.items():
        obj = objects[name]
        count, length, _ = points.shape
        if len(obj.data.curves) != count or len(obj.data.points) != count * length:
            raise ValueError(f"Curve topology changed in Alembic: {name}")
        offsets = np.empty(count + 1, dtype=np.int32)
        obj.data.curve_offset_data.foreach_get("value", offsets)
        np.testing.assert_array_equal(np.diff(offsets), length)
        received = np.empty(count * length * 3, dtype=np.float32)
        obj.data.attributes["position"].data.foreach_get("vector", received)
        transform = np.asarray(obj.matrix_world)
        actual = received.reshape(-1, 3) @ transform[:3, :3].T + transform[:3, 3]
        world = points.reshape(-1, 3) @ np.asarray(Y_UP_TO_BLENDER)[:3, :3].T
        max_error = max(max_error, float(np.abs(actual - world).max()))
        np.testing.assert_allclose(actual, world, atol=2e-6, rtol=0)
    return max_error


def export_subject(animal):
    delete_objects()
    mesh = final_mesh(animal)
    body = build_body(mesh)
    meta_path = B / "references/hair-map-meta.npz"
    groups, guides, samples = animal_lift.decode_hair_map_npz(
        str(B / f"outputs/hair/{animal}_hair.npz"), str(meta_path), body)
    _, group_ids, face_ids, weights = animal_lift.load_global_hair_meta(meta_path)
    out = B / "outputs/groom" / animal
    out.mkdir(parents=True, exist_ok=True)
    face_groups, bary_groups, counts = [], [], []
    expected, objects, names = {}, [], []
    for index, group in enumerate(groups):
        strands = guides[group]
        rows, cols = np.where(group_ids == index)
        if strands.shape != (len(rows), samples, 3) or not np.isfinite(strands).all():
            raise ValueError(f"Invalid AnimalLift curve group: {group}")
        valid = np.ptp(strands, axis=1).any(axis=1)
        faces, bary = face_ids[rows[valid], cols[valid]], weights[rows[valid], cols[valid]]
        if not len(faces) or faces.min() < 0 or faces.max() >= len(mesh.faces):
            raise ValueError(f"Invalid groom face indices for {group}")
        np.testing.assert_allclose(bary.sum(axis=1), 1, atol=1e-5)
        if (bary < -1e-5).any():
            raise ValueError(f"Groom anchors are outside the selected faces: {group}")
        points = strands[valid]
        roots = (mesh.vertices[mesh.faces[faces]] * bary[..., None]).sum(axis=1)
        np.testing.assert_allclose(points[:, 0], roots, rtol=0, atol=2e-6)
        uv = (mesh.uv[mesh.face_uv[faces]] * bary[..., None]).sum(axis=1)
        obj = animal_lift.build_curve_object_from_strands(group, points, uv, body)
        obj.parent = None
        obj.matrix_world = Y_UP_TO_BLENDER
        objects.append(obj)
        names.append(obj.name)
        expected[obj.name] = points
        face_groups.append(faces)
        bary_groups.append(bary)
        counts.append(len(points))
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    pending = out / "pending.abc"
    status = bpy.ops.wm.alembic_export(filepath=str(pending), start=1, end=1, selected=True, flatten=True,
                                       curves_as_mesh=False, export_hair=True, export_particles=False,
                                       as_background_job=False)
    if status != {"FINISHED"} or not pending.is_file():
        raise ValueError(f"Alembic export did not complete: {status}")
    error = verify_archive(pending, expected)
    pending.replace(out / "hair.abc")
    mesh_hash = digest(mesh.path)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    np.savez_compressed(out / "hair-anchors.npz", groups=names, group_offsets=offsets,
                        triangle=np.concatenate(face_groups), barycentric=np.concatenate(bary_groups),
                        mesh_sha256=mesh_hash)
    result = {"id": animal, "format": "Alembic curves", "mesh_sha256": mesh_hash,
              "mesh_face_sha256": array_hash(mesh.faces), "curves": int(offsets[-1]), "points_per_curve": samples,
              "axes": {"forward": "+X", "up": "+Y"},
              "anchor_index_domain": "final OBJ, zero-based triangle and its ordered corners",
              "groups": [{"name": name, "start": int(start), "count": count}
                         for name, start, count in zip(names, offsets[:-1], counts)],
              "blender_import_verified": True, "max_roundtrip_coordinate_error": error}
    write(out / "hair.json", result)
    return result


write(B / "reports/fur.json", {"module": "M08", "subjects": [export_subject(animal) for animal in ANIMALS]})
