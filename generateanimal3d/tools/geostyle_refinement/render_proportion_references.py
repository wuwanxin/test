"""Render neutral orthographic reference images from an existing posed GLB."""
import argparse
import hashlib
import json
from math import cos, radians, sin
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def aim_at(obj, target):
    obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=1536)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    args.output.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.model))
    scene = bpy.context.scene
    bodies = [obj for obj in scene.objects if obj.type == "MESH"]
    for obj in scene.objects:
        obj.animation_data_clear()
        if obj.type == "ARMATURE":
            obj.data.pose_position = "REST"
    scene.frame_set(0)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    points = []
    for source in bodies:
        evaluated = source.evaluated_get(depsgraph)
        evaluated_mesh = evaluated.to_mesh()
        points.extend(evaluated.matrix_world @ vertex.co for vertex in evaluated_mesh.vertices)
        evaluated.to_mesh_clear()
    low = Vector([min(point[axis] for point in points) for axis in range(3)])
    high = Vector([max(point[axis] for point in points) for axis in range(3)])
    center = (low + high) / 2
    size = max(high - low)

    clay = bpy.data.materials.new("Uniform light clay")
    clay.diffuse_color = (0.52, 0.49, 0.45, 1)
    clay.use_nodes = True
    shader = clay.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = clay.diffuse_color
    shader.inputs["Roughness"].default_value = 0.82
    scene.view_layers[0].material_override = clay

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 20
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 8
    scene.render.resolution_x = scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("Soft ambient light")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.45

    scene.use_nodes = True
    compositor = scene.node_tree
    compositor.nodes.clear()
    layers = compositor.nodes.new("CompositorNodeRLayers")
    over_white = compositor.nodes.new("CompositorNodeAlphaOver")
    over_white.inputs[1].default_value = (1, 1, 1, 1)
    composite = compositor.nodes.new("CompositorNodeComposite")
    compositor.links.new(layers.outputs["Image"], over_white.inputs[2])
    compositor.links.new(over_white.outputs["Image"], composite.inputs["Image"])

    for name, direction, power in (
        ("Key", (2, -2, 4), 500), ("Fill", (1, 3, 2), 240), ("Rim", (-3, 1, 4), 220)
    ):
        light = bpy.data.lights.new(name, "AREA")
        light.energy = power * size**2
        light.size = size * 2
        obj = bpy.data.objects.new(name, light)
        scene.collection.objects.link(obj)
        obj.location = center + Vector(direction) * size
        aim_at(obj, center)
    camera = bpy.data.objects.new("Orthographic proportions camera", bpy.data.cameras.new("Orthographic"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 1.22 * size
    views = [("side", 0, 0), ("side-high", 0, 11), ("front-quarter", -23, 6),
             ("rear-quarter", 23, 6), ("opposite-side", 180, 0), ("opposite-quarter", 202, 8)]
    records = []
    for label, azimuth, elevation in views:
        azimuth_rad, elevation_rad = radians(azimuth), radians(elevation)
        vector = Vector((cos(azimuth_rad) * cos(elevation_rad),
                         sin(azimuth_rad) * cos(elevation_rad), sin(elevation_rad)))
        camera.location = center + 4 * size * vector
        aim_at(camera, center)
        path = args.output / f"{label}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        records.append({"file": path.name, "azimuth_deg": azimuth, "elevation_deg": elevation,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = {"asset": args.model.name, "credit": "Corgi by vinish.dev, CC BY 4.0",
                "asset_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
                "bounds_blender_xyz": list(high - low), "images": records}
    (args.output.parent / "reference-manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
