"""Apply the AnimalLift Blender look to the existing skeletal animation preview."""
import json
import os
from pathlib import Path
import sys

import bpy
from mathutils import Matrix
import numpy as np


def face_frames(triangles):
    edge = triangles[:, 1] - triangles[:, 0]
    tangent = edge / np.maximum(np.linalg.norm(edge, axis=1, keepdims=True), 1e-9)
    normal = np.cross(tangent, triangles[:, 2] - triangles[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    return np.stack((tangent, np.cross(normal, tangent), normal), axis=2)


def read_positions(curves):
    result = np.empty(len(curves.points) * 3, dtype=np.float32)
    curves.attributes["position"].data.foreach_get("vector", result)
    return result.reshape(-1, 3)


def write_positions(curves, points):
    points = np.asarray(points, dtype=np.float32)
    curves.attributes["position"].data.foreach_set("vector", points.ravel())
    curves.update_tag()


def weights_for_underhair(surface, group):
    return np.array([
        next((entry.weight for entry in vert.groups if entry.group == group.index), 0)
        for vert in surface.data.vertices
    ])


def fix_interpolate_surface(underhair, surface):
    # Adapt Blender 4.2's Essentials sockets as in the static Cycles reference.
    modifier = underhair.modifiers["UnderHair Interpolate"]
    for item in modifier.node_group.interface.items_tree:
        if item.item_type != "SOCKET" or item.in_out != "INPUT":
            continue
        if item.socket_type == "NodeSocketGeometry" and isinstance(modifier.get(item.identifier), bpy.types.Object):
            del modifier[item.identifier]
        if item.name == "Surface Object" and item.socket_type == "NodeSocketObject":
            modifier[item.identifier] = surface


def guide_groups(scene, package, surface, mesh, rest, upstream, shader):
    before = set(scene.objects)
    result = bpy.ops.wm.alembic_import(filepath=str(package / "hair.abc"), as_background_job=False,
                                       set_frame_range=False)
    if result != {"FINISHED"}:
        raise ValueError("Alembic guide import failed")
    objects = {obj.name: obj for obj in set(scene.objects) - before}
    groups = []
    with np.load(package / "hair-anchors.npz", allow_pickle=False) as anchors:
        for name, start, end in zip(anchors["groups"], anchors["group_offsets"][:-1], anchors["group_offsets"][1:]):
            obj = objects[str(name)]
            count = end - start
            if len(obj.data.curves) != count:
                raise ValueError(f"Curve count changed for {name}")
            face_ids = anchors["triangle"][start:end]
            bary = anchors["barycentric"][start:end]
            corners = mesh.faces[face_ids]
            triangles = rest[corners]
            roots = (triangles * bary[..., None]).sum(axis=1)
            points = read_positions(obj.data).reshape(count, -1, 3)
            transform = np.asarray(obj.matrix_world)
            points = points @ transform[:3, :3].T + transform[:3, 3]
            np.testing.assert_allclose(roots, points[:, 0], atol=3e-6, rtol=0)
            offsets = ((points - roots[:, None]) @ face_frames(triangles)).astype(np.float32)
            for modifier in list(obj.modifiers):
                obj.modifiers.remove(modifier)
            obj.parent = surface
            obj.matrix_world = Matrix.Identity(4)
            write_positions(obj.data, points)
            obj.data.surface = surface
            obj.data.surface_uv_map = surface.data.uv_layers.active.name
            uv = obj.data.attributes.get("surface_uv_coordinate")
            if uv is None:
                uv = obj.data.attributes.new(name="surface_uv_coordinate", type="FLOAT2", domain="CURVE")
            root_uv = (mesh.uv[mesh.face_uv[face_ids]] * bary[..., None]).sum(axis=1)
            uv.data.foreach_set("vector", np.asarray(root_uv, dtype=np.float32).ravel())
            upstream.assign_material(obj, shader)
            upstream.setup_modifiers(obj, str(name), surface)
            groups.append((obj, corners, bary, offsets))
    return groups


def main():
    root, helpers, case, source, mesh_tools, output = map(Path, sys.argv[sys.argv.index("--") + 1:])
    output.mkdir(parents=True, exist_ok=True)
    animal = case.name
    sys.path.insert(0, str(helpers))
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(mesh_tools))
    import load_blender as upstream
    from render_stages import blender_coords, body, material, render, set_view, setup
    from strict_mesh import Mesh

    scene, camera, floor = setup()
    scene.render.threads = 16
    scene.cycles.samples = 10
    scene.view_settings.exposure = -.19
    mesh = Mesh.read(root / f"outputs/refinement/{animal}/final.obj")
    rest = blender_coords(mesh.vertices).astype(np.float32)
    poses = np.load(case / "poses.npy", allow_pickle=False)
    track_path = case / "camera-track.npy"
    camera_track = np.load(track_path, allow_pickle=False) if track_path.is_file() else np.zeros(len(poses))
    framing = poses.copy()
    framing[:, :, 0] -= camera_track[:, None]
    set_view(camera, floor, list(framing), is_diagnostic=True)
    start_camera_x = camera.location.x
    if track_path.is_file():
        settings = json.loads((case / "motion.json").read_text())
        floor.location.z = settings["floor_y"]
        stripe = material("Ground marker", (.56, .61, .65))
        travel = settings.get("travel_per_cycle")
        markers = travel / max(1, round(travel / .17)) if travel else .17
        for x in np.arange(-.9, 2.5, markers):
            bpy.ops.mesh.primitive_plane_add(size=1, location=(x, -.22, floor.location.z + .0005))
            marker = bpy.context.object
            marker.scale = (.021, .008, 1)
            marker.data.materials.append(stripe)
    upstream.BLENDER_CONFIG = vars(upstream.parse_args(
        ["--results_dir", str(root / "outputs"), "--sample", animal, "--no-save_blend"]))
    config = upstream.BLENDER_CONFIG
    texture = root / f"outputs/textures/{animal}_uv.png"
    surface = body(scene, mesh.vertices, mesh.faces, material("Preview base", (.5, .5, .5)))
    surface.data.uv_layers.new(name="AnimalLift UV").data.foreach_set(
        "uv", mesh.uv[mesh.face_uv].astype(np.float32).ravel())
    skin = upstream.create_mesh_material(surface, str(texture), config["normal_path"], config["roughness_path"])
    groom = upstream.create_hair_material(str(texture))
    underhair = upstream.create_underhair_on_mesh(surface, skin, config["underhair_mask_path"])
    if underhair is None:
        raise ValueError("No undercoat generated")
    fix_interpolate_surface(underhair, surface)
    mask = surface.vertex_groups[upstream.UNDERHAIR_MASK_GROUP]
    under_ids = np.flatnonzero(weights_for_underhair(surface, mask) > .05)
    if len(under_ids) != len(underhair.data.curves):
        raise ValueError("Undercoat vertex correspondence failed")
    np.testing.assert_allclose(read_positions(underhair.data)[::2], rest[under_ids], atol=3e-6, rtol=0)
    groups = guide_groups(scene, root / "exports" / animal, surface, mesh, rest, upstream, groom)

    author_settings = {
        "guide_groups": {obj.name: len(obj.data.curves) for obj, *_ in groups},
        "duplicates": {obj.name: [mod.name for mod in obj.modifiers if "Duplicate" in mod.name] for obj, *_ in groups},
        "undercoat_guides": len(under_ids),
        "undercoat_modifiers": [mod.name for mod in underhair.modifiers],
        "hair_shader": [node.bl_idname for node in groom.node_tree.nodes],
    }
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    author_settings["evaluated_guides"] = {obj.name: len(obj.evaluated_get(graph).data.curves) for obj, *_ in groups}
    author_settings["evaluated_undercoat"] = len(underhair.evaluated_get(graph).data.curves)
    if author_settings["evaluated_undercoat"] <= len(under_ids) or sum(author_settings["evaluated_guides"].values()) <= sum(
        author_settings["guide_groups"].values()
    ):
        raise ValueError("Author duplication or undercoat interpolation did not produce additional curves")
    (output / "author-groom.json").write_text(json.dumps(author_settings, indent=2))
    if os.environ.get("GANIMAL_GROOM_VERIFY_ONLY") == "1":
        return

    for frame, points in enumerate(blender_coords(poses).astype(np.float32)):
        camera.location.x = start_camera_x + camera_track[frame]
        surface.data.vertices.foreach_set("co", points.ravel())
        surface.data.update()
        for obj, corners, bary, offsets in groups:
            triangles = points[corners]
            roots = (triangles * bary[..., None]).sum(axis=1)
            write_positions(obj.data, offsets @ face_frames(triangles).transpose(0, 2, 1) + roots[:, None])
        normals = np.empty(points.size, dtype=np.float32)
        surface.data.vertices.foreach_get("normal", normals)
        roots = points[under_ids]
        tips = roots + normals.reshape(-1, 3)[under_ids] * upstream.UNDERHAIR_LENGTH
        write_positions(underhair.data, np.stack((roots, tips), axis=1))
        bpy.context.view_layer.update()
        render(scene, output / f"frame-{frame:03}.png")


if __name__ == "__main__":
    main()
