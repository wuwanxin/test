"""M10. Join the checked geometry, rig, skin, base colour and independent groom."""
import shutil
import subprocess

import numpy as np

from _context import ANIMALS, B, CONFIG
from generateanimal3d.storage import digest, inventory, read, write
from gltf_io import accessor, read_glb, write_glb
from smal_assets import PROFILE, PROJECT, array_hash, final_mesh, joint_names, normals


def export_glb(path, mesh, rig, skin, png):
    doc = {"asset": {"version": "2.0", "generator": "GenerateAnimal3D"},
           "scene": 0, "scenes": [{"nodes": [0, len(rig["parents"])]}],
           "bufferViews": [], "accessors": [], "nodes": [],
           "extras": {"skeletonProfile": PROFILE, "forwardAxis": "+X",
                      "sourceMeshSha256": digest(mesh.path)}}
    binary = bytearray()

    def buffer_view(data, target=None):
        binary.extend(b"\0" * (-len(binary) % 4))
        view = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        binary.extend(data)
        doc["bufferViews"].append(view)
        return len(doc["bufferViews"]) - 1

    def pack(data, shape, dtype="<f4", target=None, bounds=False):
        values = np.asarray(data, dtype=dtype)
        item = {"bufferView": buffer_view(values.tobytes(), target), "componentType": {"<f4": 5126, "<u2": 5123}[dtype],
                "count": len(values), "type": shape}
        if bounds:
            item.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        doc["accessors"].append(item)
        return len(doc["accessors"]) - 1

    parents = rig["parents"]
    for index, (name, offset) in enumerate(zip(joint_names(len(parents)), rig["translation"])):
        node = {"name": name, "translation": offset.tolist()}
        children = np.flatnonzero(parents == index)
        if len(children):
            node["children"] = children.tolist()
        doc["nodes"].append(node)
    doc["nodes"].append({"name": "AnimalLift_Body", "mesh": 0, "skin": 0})
    inverse = rig["inverse_bind"].transpose(0, 2, 1).reshape(-1, 16)
    doc["skins"] = [{"joints": list(range(len(parents))), "skeleton": 0,
                     "inverseBindMatrices": pack(inverse, "MAT4")}]
    pairs, indices = np.unique(np.stack((mesh.faces.ravel(), mesh.face_uv.ravel()), axis=1),
                               axis=0, return_inverse=True)
    source, uv_ids = pairs.T
    uv = mesh.uv[uv_ids].copy()
    uv[:, 1] = 1 - uv[:, 1]
    vertex_normals, _ = normals(mesh)
    joint_indices = skin["joints"][source]
    weights = skin["weights"][source]
    inputs = {
        "POSITION": (mesh.vertices[source], "VEC3", "<f4", True),
        "NORMAL": (vertex_normals[source], "VEC3", "<f4", False),
        "TEXCOORD_0": (uv, "VEC2", "<f4", False),
        "JOINTS_0": (joint_indices, "VEC4", "<u2", False),
        "WEIGHTS_0": (weights, "VEC4", "<f4", False),
    }
    attributes = {name: pack(values, shape, dtype, 34962, bounds)
                  for name, (values, shape, dtype, bounds) in inputs.items()}
    doc["meshes"] = [{"primitives": [{"attributes": attributes,
                                     "indices": pack(indices, "SCALAR", "<u2", 34963), "material": 0}]}]
    doc["images"] = [{"bufferView": buffer_view(png), "mimeType": "image/png"}]
    doc["textures"] = [{"source": 0}]
    doc["materials"] = [{"name": "AnimalLift Base Color", "doubleSided": True,
                        "pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
                                                 "metallicFactor": 0, "roughnessFactor": 0.9}}]
    pending = path.with_suffix(".pending.glb")
    write_glb(pending, doc, bytes(binary))
    check, blob = read_glb(pending)
    for name, (values, _, dtype, _) in inputs.items():
        np.testing.assert_array_equal(accessor(check, blob, attributes[name]), values.astype(dtype))
    triangles = accessor(check, blob, doc["meshes"][0]["primitives"][0]["indices"]).reshape(-1, 3)
    np.testing.assert_array_equal(pairs[triangles, 0], mesh.faces)
    np.testing.assert_array_equal(pairs[triangles, 1], mesh.face_uv)
    np.testing.assert_allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-6)
    if joint_indices.min() < 0 or joint_indices.max() >= len(parents) or (weights < 0).any():
        raise ValueError("Invalid exported skin influences")
    exported_skin = check["skins"][0]
    matrices = accessor(check, blob, exported_skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    rest = np.repeat(np.eye(4)[None], len(parents), axis=0)
    for index, parent in enumerate(parents):
        rest[index, :3, 3] = np.asarray(check["nodes"][index]["translation"]) + (rest[parent, :3, 3] if parent >= 0 else 0)
    np.testing.assert_allclose(rest @ matrices, np.broadcast_to(np.eye(4), rest.shape), rtol=0, atol=1e-6)
    image_view = check["bufferViews"][check["images"][0]["bufferView"]]
    start = image_view["byteOffset"]
    material = check["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    if check["textures"][material]["source"] != 0 or blob[start:start + image_view["byteLength"]] != png:
        raise ValueError("The exported material does not reference the original AnimalLift PNG")
    pending.replace(path)
    return {"body_vertices": len(mesh.vertices), "glb_vertices": len(source), "triangles": len(mesh.faces),
            "joints": len(parents), "uv_and_weight_mapping_verified": True, "inverse_bind_verified": True}


entries = []
for animal in ANIMALS:
    mesh = final_mesh(animal)
    mesh_hash = digest(mesh.path)
    package = B / "exports" / animal
    package.mkdir(parents=True, exist_ok=True)
    (package / "manifest.json").unlink(missing_ok=True)
    groom = B / "outputs/groom" / animal
    hair = read(groom / "hair.json")
    contract = B / "contracts/subjects" / animal / "skeleton.profile.json"
    with (np.load(B / f"outputs/rig/{animal}.npz", allow_pickle=False) as rig,
          np.load(B / f"outputs/skin/{animal}.npz", allow_pickle=False) as skin,
          np.load(groom / "hair-anchors.npz", allow_pickle=False) as anchors):
        if any(item != mesh_hash for item in (rig["mesh_sha256"].item(), skin["mesh_sha256"].item(),
                                              anchors["mesh_sha256"].item(), hair["mesh_sha256"],
                                              read(contract)["mesh_sha256"])):
            raise ValueError("Geometry versions differ in the assembled asset")
        triangle, bary = anchors["triangle"], anchors["barycentric"]
        if (hair["mesh_face_sha256"] != array_hash(mesh.faces) or len(triangle) != hair["curves"]
                or bary.shape != (len(triangle), 3) or triangle.min() < 0 or triangle.max() >= len(mesh.faces)):
            raise ValueError("Hair anchor layout does not match the exported triangle domain")
        np.testing.assert_allclose(bary.sum(axis=1), 1, rtol=0, atol=1e-5)
        png = (B / f"outputs/textures/{animal}_uv.png").read_bytes()
        result = export_glb(package / "character.glb", mesh, rig, skin, png)
    sidecars = ("hair.abc", "hair-anchors.npz", "hair.json")
    for name in sidecars:
        shutil.copyfile(groom / name, package / name)
    shutil.copyfile(contract, package / contract.name)
    entries.append({"id": animal, "mesh_sha256": mesh_hash, "skeleton_profile": PROFILE, **result})

subprocess.run(["node", PROJECT / "tools/validate_gltf.cjs", B, CONFIG["gltf_validator_module"],
                "--character-only", *ANIMALS], check=True)
for entry in entries:
    package = B / "exports" / entry["id"]
    files = [package / name for name in ("character.glb", "skeleton.profile.json", "hair.abc", "hair-anchors.npz", "hair.json")]
    write(package / "manifest.json", {**entry, "assets": inventory(package, files),
                                      "hair_triangle_order": "identical in the final OBJ and character.glb",
                                      "animation_embedded": False})
write(B / "reports/model-build.json", {"module": "M10", "passed": True, "subjects": entries})
