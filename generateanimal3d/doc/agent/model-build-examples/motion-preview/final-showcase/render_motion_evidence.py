"""Render moving clay meshes, and convert the same groom for the Godot proof."""
import json
from pathlib import Path
import struct
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
import numpy as np


def write_tfx(path, points, uv):
    count, samples, _ = points.shape
    data = np.ones((count, samples, 4), dtype="<f4")
    data[:, :, :3] = points
    data[:, :2, 3] = 0
    header = struct.pack("<fIIIIIII", 4., count, samples, 160, 160 + data.nbytes, 0, 0, 0) + bytes(128)
    path.write_bytes(header + data.tobytes() + uv.astype("<f4").tobytes())


def write_bindings(path, dense):
    indices = np.argsort(-dense, axis=1)[:, :4]
    values = np.take_along_axis(dense, indices, axis=1)
    values /= values.sum(axis=1, keepdims=True)
    packed = np.empty(len(dense), dtype=[("index", "<u4"), ("weights", [("id", "<u4"), ("value", "<f4")], 4)])
    packed["index"] = np.arange(len(dense))
    packed["weights"]["id"] = indices
    packed["weights"]["value"] = values
    with path.open("wb") as handle:
        handle.write(struct.pack("<I", 35))
        for index in range(35):
            label = f"SMAL_{index:02d}".encode() + b"\0"
            handle.write(struct.pack("<II", index, len(label)) + label)
        handle.write(struct.pack("<I", len(dense)) + packed.tobytes())


def convert_hair(scene, package, mesh, weights, output):
    previous = set(scene.objects)
    assert bpy.ops.wm.alembic_import(filepath=str(package / "hair.abc"), as_background_job=False,
                                     set_frame_range=False) == {"FINISHED"}
    objects = {obj.name: obj for obj in set(scene.objects) - previous}
    with np.load(package / "hair-anchors.npz", allow_pickle=False) as anchors:
        for name, start, end in zip(anchors["groups"], anchors["group_offsets"][:-1], anchors["group_offsets"][1:]):
            obj = objects[str(name)]
            raw = np.empty(len(obj.data.points) * 3, dtype=np.float32)
            obj.data.attributes["position"].data.foreach_get("vector", raw)
            points = raw.reshape(end - start, 32, 3)
            transform = np.asarray(obj.matrix_world)
            points = points @ transform[:3, :3].T + transform[:3, 3]
            points = points[..., [0, 2, 1]] * [1, 1, -1]
            triangles = anchors["triangle"][start:end]
            bary = anchors["barycentric"][start:end]
            roots = (mesh.vertices[mesh.faces[triangles]] * bary[..., None]).sum(axis=1)
            np.testing.assert_allclose(points[:, 0], roots, atol=3e-6, rtol=0)
            uv = (mesh.uv[mesh.face_uv[triangles]] * bary[..., None]).sum(axis=1)
            uv[:, 1] = 1 - uv[:, 1]
            write_tfx(output / f"{name}.tfx", points, uv)
            write_bindings(output / f"{name}.tfxbone",
                           (weights[mesh.faces[triangles]] * bary[..., None]).sum(axis=1))
            bpy.data.objects.remove(obj, do_unlink=True)


def main():
    job, helpers, mesh_tools, work, animal_path = sys.argv[sys.argv.index("--") + 1:]
    job, work = Path(job), Path(work)
    animal = animal_path
    sys.path.insert(0, helpers)
    sys.path.insert(0, mesh_tools)
    from render_stages import blender_coords, body, material, render, set_view, setup
    from strict_mesh import Mesh

    out = work / "raw" / animal
    scene, camera, floor = setup()
    scene.cycles.samples = 12
    scene.render.threads = 12
    mesh = Mesh.read(job / f"outputs/refinement/{animal}/final.obj")
    with np.load(job / f"outputs/skin/{animal}.npz", allow_pickle=False) as skin:
        weights = np.zeros((len(mesh.vertices), 35))
        np.add.at(weights, (np.arange(len(weights))[:, None], skin["joints"]), skin["weights"])
    convert_hair(scene, job / "exports" / animal, mesh, weights, work / "assets" / animal)
    with np.load(out / "pose-data.npz", allow_pickle=False) as data:
        poses, joints, parents, track, rest = [data[x].copy() for x in ("mesh", "joints", "parents", "root_x", "rest")]
    poses[:, :, 0] -= (track - track[0])[:, None]
    joints[:, :, 0] -= (track - track[0])[:, None]
    set_view(camera, floor, list(poses), is_diagnostic=True)
    floor.location.z = json.loads((work / "assets" / animal / "motion.json").read_text())["floor_y"]
    fore = max((list(range(7, 11)), list(range(11, 15))), key=lambda chain: rest[chain, 2].mean())
    hind = max((list(range(17, 21)), list(range(21, 25))), key=lambda chain: rest[chain, 2].mean())
    near_fore = weights[:, fore].sum(axis=1, keepdims=True)
    near_hind = weights[:, hind].sum(axis=1, keepdims=True)
    base = np.array([.54, .57, .61])
    colors = base * (1 - near_fore - near_hind) + np.array([.09, .51, .47]) * near_fore + np.array([.88, .39, .11]) * near_hind
    mat = material("Clay and weight zones", (.55, .58, .61))
    node = mat.node_tree.nodes.new("ShaderNodeVertexColor")
    node.layer_name = "Skin Weight"
    mat.node_tree.links.new(node.outputs["Color"], mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    obj = body(scene, poses[0], mesh.faces, mat)
    attribute = obj.data.color_attributes.new(name="Skin Weight", type="FLOAT_COLOR", domain="POINT")
    attribute.data.foreach_set("color", np.column_stack((colors, np.ones(len(colors)))).astype(np.float32).ravel())
    projected = []
    for frame, points in enumerate(blender_coords(poses).astype(np.float32)):
        obj.data.vertices.foreach_set("co", points.ravel())
        obj.data.update()
        bpy.context.view_layer.update()
        coordinates = [world_to_camera_view(scene, camera, Vector(point)) for point in blender_coords(joints[frame])]
        projected.append([[point.x, 1 - point.y] for point in coordinates])
        render(scene, out / f"frame-{frame:03}.png")
    (out / "rig.json").write_text(json.dumps({"points": projected, "parents": parents.tolist(), "front": fore, "rear": hind}))


if __name__ == "__main__":
    main()
