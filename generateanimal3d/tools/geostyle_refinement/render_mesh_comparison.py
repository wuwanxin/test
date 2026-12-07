"""Render OBJ or measured upstream geometry from the same orthographic camera."""
import argparse
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_proportion_references import aim_at


def load_mesh(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return data["vertices_after"], data["faces"]
    vertices, faces = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields[:1] == ["v"]:
            vertices.append([float(value) for value in fields[1:4]])
        elif fields[:1] == ["f"]:
            faces.append([int(value.split("/")[0]) - 1 for value in fields[1:4]])
    return vertices, faces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("meshes", nargs="+", help="Pairs label=/path/to/mesh.obj or measured.npz")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    args.output.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 20
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 8
    scene.render.resolution_x, scene.render.resolution_y = 720, 468
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("Neutral")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (.75, .79, .83, 1)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = .7
    material = bpy.data.materials.new("Gray")
    material.use_nodes = True
    material.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.45, .46, .47, 1)
    material.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = .82
    target = Vector((0, .10, .03))
    for name, location, power in (("Key", (2, -1.3, 3), 380), ("Fill", (-2, -.3, 1.6), 240)):
        light = bpy.data.lights.new(name, "AREA")
        light.energy = power
        light.size = 3
        obj = bpy.data.objects.new(name, light)
        scene.collection.objects.link(obj)
        obj.location = location
        aim_at(obj, target)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.location = target + Vector((3.2, -.25, .34))
    aim_at(camera, target)
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 1.02
    for item in args.meshes:
        label, path = item.split("=", 1)
        vertices, faces = load_mesh(Path(path))
        body = bpy.data.meshes.new(label)
        body.from_pydata([(-z, -x, y) for x, y, z in vertices], [], faces)
        body.materials.append(material)
        for polygon in body.polygons:
            polygon.use_smooth = True
        obj = bpy.data.objects.new(label, body)
        scene.collection.objects.link(obj)
        scene.render.filepath = str(args.output / (label + ".png"))
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(body)


if __name__ == "__main__":
    main()
