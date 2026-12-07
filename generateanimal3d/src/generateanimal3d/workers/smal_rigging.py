"""M06. Fit corresponding SMAL rest joints to the chosen geometry."""
import numpy as np

from _context import ANIMALS, B, CONFIG, TASK
from generateanimal3d.storage import digest, read, write
from smal_assets import BARC_SHA256, PROFILE, array_hash, final_mesh, joint_names, model_parameters

model = model_parameters()
parents = model["kintree_table"][0].astype(np.int64)
parents[0] = -1
if len(parents) != 35 or any(parent < 0 or parent >= i for i, parent in enumerate(parents[1:], 1)):
    raise ValueError("Unsupported SMAL joint hierarchy")
names = joint_names(len(parents))
out = B / "outputs/rig"
out.mkdir(parents=True, exist_ok=True)
subjects = {item["id"]: item for item in TASK["spec"]["subjects"]}
validated = {item["id"]: item for item in read(B / "reports/compatibility.json")["subjects"]}
entries = []
for animal in ANIMALS:
    mesh = final_mesh(animal)
    joints = np.asarray(model["J_regressor"] @ mesh.vertices)
    breed = subjects[animal].get("breed")
    profile = CONFIG["model_build"].get("breeds", {}).get(breed)
    calibration = None
    if profile and profile["species"] == validated[animal]["species"] and "joint_calibration" in profile:
        path = B / "references" / f"{breed}-joint-calibration.json"
        rules = read(path)
        if rules["topology_sha256"] != array_hash(mesh.faces):
            raise ValueError("The joint calibration does not match the final mesh topology")
        for key, anchor in rules["overrides"].items():
            index = int(key)
            left, right = np.asarray(anchor["edges"]).T
            fraction = np.asarray(anchor["fractions"])[:, None]
            center = np.asarray(anchor["coefficients"]) @ ((1 - fraction) * mesh.vertices[left] +
                                                           fraction * mesh.vertices[right])
            joints[index] += anchor.get("blend", 1.0) * (center - joints[index])
        calibration = {"file_sha256": digest(path), "joint_ids": [int(key) for key in rules["overrides"]]}
    if joints.shape != (len(parents), 3) or not np.isfinite(joints).all():
        raise ValueError("SMAL regressor produced invalid joint centers")
    local = joints.copy()
    local[1:] -= joints[parents[1:]]
    inverse_bind = np.repeat(np.eye(4)[None], len(joints), axis=0)
    inverse_bind[:, :3, 3] = -joints
    mesh_hash = digest(mesh.path)
    np.savez_compressed(out / f"{animal}.npz", joints=joints, parents=parents, translation=local,
                        inverse_bind=inverse_bind, mesh_sha256=mesh_hash)
    contract = B / "contracts/subjects" / animal / "skeleton.profile.json"
    write(contract, {"profile": PROFILE, "model_sha256": BARC_SHA256, "mesh_sha256": mesh_hash,
                     "coordinate_system": {"forward": "+X", "up": "+Y", "scale": "AnimalLift canonical units"},
                     "bones": [{"name": name, "parent": names[parent] if parent >= 0 else None,
                                "rest": {"translation": translation.tolist(), "rotation": [0, 0, 0, 1],
                                         "scale": [1, 1, 1]}}
                               for name, parent, translation in zip(names, parents, local)]})
    entries.append({"id": animal, "joints": len(joints), "mesh_sha256": mesh_hash, "calibration": calibration,
                    "contract": contract.relative_to(B).as_posix()})
write(B / "reports/rigging.json", {"module": "M06", "profile": PROFILE, "subjects": entries})
