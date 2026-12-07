"""Render the real workflow artifacts with one reproducible camera per case."""
import json
from pathlib import Path
import shutil
import sys

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector


def mesh_data(path):
    vertices, faces = [], []
    for row in path.read_text(encoding="utf-8").splitlines():
        key, *data = row.split() if row.strip() else [""]
        if key == "v":
            vertices.append(list(map(float, data)))
        if key == "f":
            faces.append([int(corner.split("/")[0]) - 1 for corner in data])
    return np.asarray(vertices), np.asarray(faces)


def blender_coords(array):
    return np.asarray(array)[..., [0, 2, 1]] * [1, -1, 1]


def material(name, color, roughness=.85):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def aim(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def area(scene, name, location, power, size):
    light = bpy.data.lights.new(name, "AREA")
    light.energy = power
    light.shape = "DISK"
    light.size = size
    obj = bpy.data.objects.new(name, light)
    scene.collection.objects.link(obj)
    obj.location = location
    aim(obj, (0, 0, 0))


def setup():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 10
    scene.render.resolution_x, scene.render.resolution_y = 640, 390
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = -.38
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (.79, .83, .89, 1)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = .50
    area(scene, "Key", (1.1, -1.7, 2.6), 92, 1.65)
    area(scene, "Fill", (-1.2, -0.25, 1.30), 38, 2.0)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(camera)
    camera.data.type = "ORTHO"
    scene.camera = camera
    bpy.ops.mesh.primitive_plane_add(size=200)
    floor = bpy.context.object
    floor.is_shadow_catcher = True
    floor.data.materials.append(material("White backdrop", (.93, .945, .96)))
    return scene, camera, floor


def set_view(camera, floor, meshes, is_diagnostic=False):
    points = blender_coords(np.concatenate(meshes))
    direction = Vector((.43, -1.35, .28))
    center = Vector((np.max(points, axis=0) + np.min(points, axis=0)) / 2)
    camera.location = center + direction * 2
    aim(camera, center)
    basis = np.asarray(camera.rotation_euler.to_matrix())
    projected = (points - np.asarray(center)) @ basis
    low, high = projected.min(axis=0), projected.max(axis=0)
    span = high - low
    camera.data.ortho_scale = max(span[0], span[1] * 640 / 390) * (1.22 if is_diagnostic else 1.16)
    center += Vector(basis @ np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, 0]))
    camera.location = center + direction * 2
    floor.location.z = points[:, 2].min() - .002
    bpy.context.view_layer.update()


def body(scene, points, faces, mat, heat=None):
    data = bpy.data.meshes.new("Body")
    data.from_pydata(blender_coords(points).tolist(), [], faces.tolist())
    for polygon in data.polygons:
        polygon.use_smooth = True
    data.materials.append(mat)
    if heat is not None:
        values = np.column_stack((np.array([.31, .41, .49])[None] * (1 - heat[:, None])
                                  + np.array([.79, .175, .036])[None] * heat[:, None], np.ones(len(heat))))
        attr = data.color_attributes.new(name="Skin Weight", type="FLOAT_COLOR", domain="POINT")
        attr.data.foreach_set("color", values.astype(np.float32).ravel())
    obj = bpy.data.objects.new("Body", data)
    scene.collection.objects.link(obj)
    return obj


def strands_from_archive(scene, path):
    before = set(scene.objects)
    assert bpy.ops.wm.alembic_import(filepath=str(path), as_background_job=False,
                                     set_frame_range=False) == {"FINISHED"}
    objects = sorted(set(scene.objects) - before, key=lambda obj: obj.name)
    count = 0
    sampled = []
    for obj in objects:
        obj.data.attributes["position"].data.foreach_get("vector", buffer := np.empty(len(obj.data.points) * 3, dtype=np.float32))
        strands = buffer.reshape(len(obj.data.curves), -1, 3)
        count += len(strands)
        # Fixed stride preserves coverage over the whole body, including small guides groups.
        ids = np.arange(0, len(strands), 29)
        world = np.asarray(obj.matrix_world)
        sampled.extend(strands[ids] @ world[:3, :3].T + world[:3, 3])
        bpy.data.objects.remove(obj, do_unlink=True)
    return sampled, count


def guide_overlay(scene, strands, mat, radius):
    data = bpy.data.curves.new("Sampled guides", "CURVE")
    data.dimensions = "3D"
    data.bevel_resolution = 0
    data.bevel_depth = radius
    data.materials.append(mat)
    for strand in strands:
        spline = data.splines.new("POLY")
        spline.points.add(len(strand) - 1)
        spline.points.foreach_set("co", np.column_stack((strand, np.ones(len(strand)))).ravel())
    obj = bpy.data.objects.new("Sampled guides", data)
    scene.collection.objects.link(obj)
    return obj


def render(scene, path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def main():
    manifest, out = map(Path, sys.argv[sys.argv.index("--") + 1:])
    out.mkdir(parents=True, exist_ok=True)
    scene, camera, floor = setup()
    clay = material("Matte blue-gray", (.24, .35, .42))
    pale = material("Pale anchor surface", (.53, .61, .64))
    teal = material("Hair guides", (.005, .095, .105))
    weight = material("Hind leg region", (.45, .55, .62))
    nodes = weight.node_tree.nodes
    colors = nodes.new("ShaderNodeVertexColor")
    colors.layer_name = "Skin Weight"
    weight.node_tree.links.new(colors.outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"])
    summary = {}
    for case in json.loads(manifest.read_text(encoding="utf-8")):
        key, animal, root = case["key"], case["animal"], Path(case["job"])
        folder = out / key
        folder.mkdir(exist_ok=True)
        initial, faces = mesh_data(root / f"outputs/meshes/{animal}_mesh.obj")
        final, final_faces = mesh_data(root / f"outputs/refinement/{animal}/final.obj")
        np.testing.assert_array_equal(faces, final_faces)
        asset_directories = [("final", root, final)]
        if "control" in case:
            baseline = Path(case["control"])
            raw, raw_faces = mesh_data(baseline / f"outputs/refinement/{animal}/final.obj")
            np.testing.assert_array_equal(faces, raw_faces)
            np.testing.assert_array_equal(initial, raw)
            asset_directories.insert(0, ("baseline", baseline, raw))
        shutil.copyfile(next((root / "inputs").glob(f"{animal}_original.*")), folder / "original.jpg")
        shutil.copyfile(root / f"prepared/{animal}.png", folder / "prepared.png")
        set_view(camera, floor, [initial, final])
        for name, points in (("generated", initial), ("refined", final)):
            if name == "refined" and "control" not in case:
                continue
            obj = body(scene, points, faces, clay)
            render(scene, folder / f"{name}.png")
            bpy.data.objects.remove(obj, do_unlink=True)

        set_view(camera, floor, [initial, final], is_diagnostic=True)
        for variant, variant_root, points in asset_directories:
            with np.load(variant_root / f"outputs/rig/{animal}.npz", allow_pickle=False) as rig:
                joints, parents = rig["joints"], rig["parents"]
            with np.load(variant_root / f"outputs/skin/{animal}.npz", allow_pickle=False) as skin:
                chains = [list(range(17, 21)), list(range(21, 25))]
                near = max(chains, key=lambda chain: joints[chain, 2].mean())
                influence = (np.isin(skin["joints"], near) * skin["weights"]).sum(axis=1)
            obj = body(scene, points, faces, weight, influence)
            render(scene, folder / f"rig-{variant}.png")
            uv = [world_to_camera_view(scene, camera, Vector(point)) for point in blender_coords(joints)]
            (folder / f"rig-{variant}.json").write_text(json.dumps(
                {"points": [[point.x, 1 - point.y] for point in uv], "parents": parents.tolist(), "near": near}))
            bpy.data.objects.remove(obj, do_unlink=True)
            hair_path = variant_root / f"exports/{animal}/hair.abc"
            strands, total = strands_from_archive(scene, hair_path)
            hair_metadata = json.loads(hair_path.with_name("hair.json").read_text(encoding="utf-8"))
            assert total == hair_metadata["curves"]
            surface = body(scene, points, faces, pale)
            guides = guide_overlay(scene, strands, teal, camera.data.ortho_scale * .00080)
            render(scene, folder / f"fur-{variant}.png")
            for obj in (surface, guides):
                bpy.data.objects.remove(obj, do_unlink=True)
            summary[f"{key}/{variant}"] = {"curves": total, "drawn_guides": len(strands), "joints": len(joints)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
