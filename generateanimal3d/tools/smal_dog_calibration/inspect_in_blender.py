"""Save the four imported GLB variants as an inspectable Blender scene."""

import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np


def centered_points(mesh):
    evaluated = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
    points = [v.co.copy() for v in evaluated.data.vertices]
    center = sum(points, Vector()) / len(points)
    return [point - center for point in points]


def vertices_array(data):
    xyz = np.empty(len(data.vertices) * 3, dtype=np.float32)
    data.vertices.foreach_get("co", xyz)
    return xyz.reshape(-1, 3)


def skinning_check(scene, mesh, armature):
    """Compare Blender's linear and volume-preserving bind for the same mesh and clip."""
    modifier = next(m for m in mesh.modifiers if m.type == "ARMATURE" and m.object == armature)
    mesh.data.calc_loop_triangles()
    all_triangles = np.array([tuple(t.vertices) for t in mesh.data.loop_triangles], dtype=int)
    selected_joints = {"SMAL_17", "SMAL_18", "SMAL_21", "SMAL_22"}
    groups = {group.index for group in mesh.vertex_groups if group.name in selected_joints}
    strength = np.array([sum(item.weight for item in vertex.groups if item.group in groups)
                         for vertex in mesh.data.vertices])
    triangles = all_triangles[strength[all_triangles].mean(axis=1) > .5]

    def area(points, triangles):
        a, b, c = points[triangles].transpose(1, 0, 2)
        return np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2

    rest = area(vertices_array(mesh.data), triangles)
    valid = rest > 1e-8
    rest, triangles = rest[valid], triangles[valid]
    if not len(triangles):
        raise ValueError("No hip and upper-leg triangles to check")
    initial = modifier.use_deform_preserve_volume
    report = {"hip_upper_leg_faces": len(triangles)}
    for keep_volume in (False, True):
        modifier.use_deform_preserve_volume = keep_volume
        collapse, stretch, change = [], [], []
        for frame in range(scene.frame_start, scene.frame_end + 1):
            scene.frame_set(frame)
            data = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            ratios = area(vertices_array(data), triangles) / rest
            collapse.append(100 * float(np.mean(ratios < .5)))
            stretch.append(100 * float(np.mean(ratios > 2)))
            change.append(float(abs(np.log(np.maximum(ratios, 1e-6))).mean()))
        report["preserve_volume" if keep_volume else "linear"] = {
            "peak_faces_below_half_area_pct": max(collapse),
            "peak_faces_above_double_area_pct": max(stretch),
            "mean_absolute_log_area_change": float(np.mean(change)),
        }
    modifier.use_deform_preserve_volume = initial
    return report


def main():
    arguments = sys.argv[sys.argv.index("--") + 1:]
    folder = Path(arguments[0]).resolve()
    motion = arguments[1] if len(arguments) > 1 else None
    variants = {
        "run-controls": ("unirig_original", "run_adjusted"),
        "run": ("paw-only", "waist-rebound"),
        "sit": ("paw-only", "waist-rebound"),
        None: ("baseline", "calibrated"),
    }[motion]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 30
    scene.frame_start = 0
    scene.frame_end = 22 if motion == "sit" else 16
    results = {}
    for row, dog in enumerate(("reference", "holdout")):
        for column, variant in enumerate(variants):
            name = f"{dog}-{variant}"
            if motion in {"run", "sit"}:
                name += f"-{motion}"
            collection = bpy.data.collections.new(name)
            scene.collection.children.link(collection)
            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=str(folder / f"{name}.glb"))
            imported = set(bpy.data.objects) - before
            armature, = (obj for obj in imported if obj.type == "ARMATURE")
            mesh, = (obj for obj in imported if obj.type == "MESH"
                     and any(m.type == "ARMATURE" and m.object == armature for m in obj.modifiers))
            if len(armature.data.bones) != 35 or len(mesh.vertex_groups) != 35:
                raise ValueError(f"{name} did not import all 35 joints and weight groups")
            if not armature.animation_data or not armature.animation_data.action:
                raise ValueError(f"{name} is missing the imported motion")
            action = armature.animation_data.action
            armature.show_in_front = True
            armature.data.display_type = "STICK"
            parent = bpy.data.objects.new(name, None)
            collection.objects.link(parent)
            parent.location = Vector((1.5 * column, 0, -.75 * row))
            for obj in imported:
                for previous in list(obj.users_collection):
                    previous.objects.unlink(obj)
                collection.objects.link(obj)
                if obj.parent is None:
                    obj.parent = parent
            scene.frame_set(0)
            start = centered_points(mesh)
            scene.frame_set(4)
            movement = max((a - b).length for a, b in zip(start, centered_points(mesh), strict=True))
            if movement < .001:
                raise ValueError(f"No evaluated mesh deformation for {name}")
            results[name] = {"bone_count": len(armature.data.bones), "action": action.name,
                             "action_frame_range": list(action.frame_range),
                             "max_centered_vertex_displacement_frame_0_to_4_m": movement}
            if motion:
                results[name]["skinning_check"] = skinning_check(scene, mesh, armature)
    scene.frame_set(10 if motion == "sit" else 4)
    bpy.ops.object.select_all(action="DESELECT")
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                view = area.spaces.active.region_3d
                view.view_rotation = Vector((.65 if motion == "sit" else 0, -1, 0)).to_track_quat("Z", "Y")
                view.view_perspective = "ORTHO"
                view.view_location = Vector((.8, 0, -.28))
                view.view_distance = 3.0
    bpy.ops.file.pack_all()
    suffix = f"-{motion}" if motion else ""
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / f"rig-comparison{suffix}.blend"))
    (folder / f"blender-verification{suffix}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
