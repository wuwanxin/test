"""Render posed skin and surface-following samples of the exported groom in Cycles."""
from pathlib import Path
import sys

import bpy
import numpy as np

root, helpers, case = map(Path, sys.argv[sys.argv.index("--") + 1:])
animal = case.name
sys.path.insert(0, str(helpers))
from render_stages import blender_coords, body, material, render, set_view, setup


def face_frames(triangles):
    u = triangles[:, 1] - triangles[:, 0]
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    normal = np.cross(u, triangles[:, 2] - triangles[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    v = np.cross(normal, u)
    return np.stack((u, v, normal), axis=2)


def load_body(path):
    vertices, faces, uv, face_uv = [], [], [], []
    for line in path.read_text().splitlines():
        key, *values = line.split() if line.strip() else [""]
        if key == "v":
            vertices.append(list(map(float, values)))
        elif key == "vt":
            uv.append(list(map(float, values)))
        elif key == "f":
            v, t = zip(*(part.split("/") for part in values))
            faces.append([int(index) - 1 for index in v])
            face_uv.append([int(index) - 1 for index in t])
    return np.asarray(vertices), np.asarray(faces), np.asarray(uv)[np.asarray(face_uv)]


def sample_guides(scene, package, vertices, faces, corner_uv):
    before = set(scene.objects)
    assert bpy.ops.wm.alembic_import(filepath=str(package / "hair.abc"), as_background_job=False,
                                    set_frame_range=False) == {"FINISHED"}
    curves = {obj.name: obj for obj in set(scene.objects) - before}
    collected = []
    with np.load(package / "hair-anchors.npz", allow_pickle=False) as anchors:
        for group, start, end in zip(anchors["groups"], anchors["group_offsets"][:-1], anchors["group_offsets"][1:]):
            obj = curves[str(group)]
            data = obj.data
            count = end - start
            assert len(data.curves) == count
            values = np.empty(len(data.points) * 3, dtype=np.float32)
            data.attributes["position"].data.foreach_get("vector", values)
            ids = np.arange(0, count, 11)
            points = values.reshape(count, -1, 3)[ids][:, [0, 2, 5, 8, 12, 16, 21, 26, 31]]
            xform = np.asarray(obj.matrix_world)
            points = points @ xform[:3, :3].T + xform[:3, 3]
            picked = start + ids
            collected.append((points, anchors["triangle"][picked], anchors["barycentric"][picked]))
            bpy.data.objects.remove(obj, do_unlink=True)
    points, ids, bary = [np.concatenate(values) for values in zip(*collected)]
    triangles = vertices[faces[ids]]
    roots = (triangles * bary[..., None]).sum(axis=1)
    np.testing.assert_allclose(roots, points[:, 0], atol=3e-6, rtol=0)
    offsets = (points - roots[:, None]) @ face_frames(triangles)
    root_uv = (corner_uv[ids] * bary[..., None]).sum(axis=1)
    return faces[ids], bary, offsets, root_uv


def fur_geometry(scene, image, uv):
    size_x, size_y = image.size
    pixels = np.empty(size_x * size_y * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    x = np.clip((uv[:, 0] * size_x).astype(int), 0, size_x - 1)
    y = np.clip((uv[:, 1] * size_y).astype(int), 0, size_y - 1)
    rgb = pixels.reshape(size_y, size_x, 4)[y, x, :3]
    if image.colorspace_settings.name == "sRGB":
        rgb = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    shade_ids = np.clip((rgb * 8).round(), 0, 8).astype(int)
    palette, inverse = np.unique(shade_ids, axis=0, return_inverse=True)
    data = bpy.data.curves.new("Surface following guides", "CURVE")
    data.dimensions = "3D"
    data.bevel_resolution = 0
    data.resolution_u = 1
    data.bevel_depth = .00034 if animal == "cat" else .00031
    for i, color in enumerate(palette):
        data.materials.append(material(f"Guide colour {i}", np.clip(color / 8 * .86 + .013, 0, 1), .95))
    dye = bpy.data.objects.new("Surface following guides", data)
    scene.collection.objects.link(dye)
    for index in inverse:
        spline = data.splines.new("POLY")
        spline.points.add(8)
        spline.material_index = int(index)
    return data


scene, camera, floor = setup()
scene.render.threads = 14
scene.cycles.samples = 10
scene.render.resolution_x, scene.render.resolution_y = 640, 390
scene.view_settings.exposure = -.19
rest, faces, corner_uv = load_body(root / f"outputs/refinement/{animal}/final.obj")
rest = blender_coords(rest)
poses = np.load(case / "poses.npy", allow_pickle=False)
set_view(camera, floor, list(poses), is_diagnostic=True)
pkg = root / "exports" / animal
surface = material("Pet color", (.6, .6, .6), .89)
image = bpy.data.images.load(str(root / f"outputs/textures/{animal}_uv.png"))
texture = surface.node_tree.nodes.new("ShaderNodeTexImage")
texture.image = image
surface.node_tree.links.new(texture.outputs["Color"], surface.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
pet = body(scene, poses[0], faces, surface)
pet.data.uv_layers.new(name="AnimalLift UV").data.foreach_set("uv", corner_uv.astype("float32").ravel())
face_ids, bary, offsets, uvs = sample_guides(scene, pkg, rest, faces, corner_uv)
fur_data = fur_geometry(scene, image, uvs)
for frame, points in enumerate(blender_coords(poses)):
    pet.data.vertices.foreach_set("co", points.astype(np.float32).ravel())
    pet.data.update()
    triangles = points[face_ids]
    roots = (triangles * bary[..., None]).sum(axis=1)
    guides = offsets @ face_frames(triangles).transpose(0, 2, 1) + roots[:, None]
    padded = np.concatenate((guides, np.ones((*guides.shape[:2], 1))), axis=2).astype(np.float32)
    for spline, strand in zip(fur_data.splines, padded):
        spline.points.foreach_set("co", strand.ravel())
    fur_data.update_tag()
    bpy.context.view_layer.update()
    render(scene, case / f"frame-{frame:03}.png")
