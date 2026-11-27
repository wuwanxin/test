"""Check AnimalLift mesh topology and calculate SMAL rest joints."""

import argparse
import hashlib
from io import BytesIO
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np
from scipy import sparse

try:
    from numpy._core.multiarray import _reconstruct
except ImportError:
    from numpy.core.multiarray import _reconstruct


BARC_SHA256 = "bf01081234c09445ede7079083727705e6c13a21a77bf97f305e4ad6527f06df"


class ModelParameters(pickle.Unpickler):
    allowed = {
        ("numpy.core.multiarray", "_reconstruct"): _reconstruct,
        ("numpy", "ndarray"): np.ndarray,
        ("numpy", "dtype"): np.dtype,
        ("scipy.sparse.csr", "csr_matrix"): sparse.csr_matrix,
        ("scipy.sparse.csc", "csc_matrix"): sparse.csc_matrix,
    }

    def find_class(self, module, name):
        if (module, name) not in self.allowed:
            raise pickle.UnpicklingError(f"Unexpected parameter type: {module}.{name}")
        return self.allowed[module, name]


def read_obj(mesh):
    vertices, faces = [], []
    with mesh.open(encoding="utf-8") as source:
        for line in source:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "v":
                vertices.append([float(value) for value in parts[1:4]])
            if parts[0] == "f":
                face = [int(value.split("/")[0]) for value in parts[1:]]
                if len(face) != 3 or min(face) <= 0:
                    raise ValueError("Expected triangle faces with positive OBJ indices")
                faces.append([index - 1 for index in face])
    return np.asarray(vertices), np.asarray(faces)


def face_keys(faces):
    triangles = np.sort(faces, axis=1)
    return triangles[np.lexsort(triangles.T)]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mesh", required=True, type=Path)
    cli.add_argument("--barc-model", required=True, type=Path)
    cli.add_argument("--motion-archive", type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()

    payload = args.barc_model.read_bytes()
    if hashlib.sha256(payload).hexdigest() != BARC_SHA256:
        raise ValueError("Expected the verified BARC SMAL parameter release")
    model = ModelParameters(BytesIO(payload)).load()

    vertices, faces = read_obj(args.mesh)
    if vertices.shape != (3889, 3) or not np.isfinite(vertices).all():
        raise ValueError("Expected 3,889 finite AnimalLift vertices")
    if faces.shape != (7774, 3) or not np.array_equal(face_keys(faces), face_keys(model["f"])):
        raise ValueError("Indexed faces do not match the SMAL template")

    joints = np.asarray(model["J_regressor"] @ vertices)
    parents = model["kintree_table"][0].astype(np.int64)
    parents[0] = -1
    weights = np.asarray(model["weights"])
    if joints.shape != (35, 3) or not np.isfinite(joints).all():
        raise ValueError("Invalid SMAL joint output")
    if (weights.shape != (3889, 35) or not np.isfinite(weights).all()
            or (weights < 0).any() or not np.allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-5)):
        raise ValueError("Invalid SMAL skinning weights")

    report = {
        "mesh": str(args.mesh),
        "vertices": len(vertices),
        "matched_triangles": len(faces),
        "rest_joints": len(joints),
        "template_weight_shape": list(weights.shape),
    }
    if args.motion_archive:
        with zipfile.ZipFile(args.motion_archive) as archive:
            with archive.open("animals_smal_joints/catBG_run.npy") as clip:
                motion = np.load(clip, allow_pickle=False)
        if motion.shape != (53, 35, 3) or not np.isfinite(motion).all():
            raise ValueError("Unexpected catBG_run source data")
        report["catBG_run_source_shape"] = list(motion.shape)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, joints=joints, parents=parents, weights=weights)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
