"""Shared geometry and correspondence for the SMAL character contract."""
import pickle
import sys
from io import BytesIO
from pathlib import Path

import numpy as np

from _context import B
from generateanimal3d.storage import digest

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "tools/geostyle_refinement"))
from strict_mesh import Mesh, audit, array_hash


PROFILE = "animal_smal_barc_35_v1"
BARC_SHA256 = "bf01081234c09445ede7079083727705e6c13a21a77bf97f305e4ad6527f06df"


def source_mesh(animal):
    return Mesh.read(B / f"outputs/meshes/{animal}_mesh.obj")


def final_mesh(animal):
    return Mesh.read(B / f"outputs/refinement/{animal}/final.obj")


def model_parameters():
    from scipy import sparse
    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError:
        from numpy.core.multiarray import _reconstruct

    class ModelParameters(pickle.Unpickler):
        allowed = {
            ("numpy.core.multiarray", "_reconstruct"): _reconstruct,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("scipy.sparse.csr", "csr_matrix"): sparse.csr_matrix,
            ("scipy.sparse.csc", "csc_matrix"): sparse.csc_matrix,
        }

        def find_class(self, module, name):
            return self.allowed[module, name]

    path = B / "references/barc.pkl"
    if digest(path) != BARC_SHA256:
        raise ValueError("SMAL parameters do not match the pinned BARC release")
    return ModelParameters(BytesIO(path.read_bytes()), encoding="latin1").load()


def topology_keys(faces):
    corners = np.sort(faces, axis=1)
    return corners[np.lexsort(corners.T)]


def joint_names(count):
    return [f"SMAL_{index:02d}" for index in range(count)]


def normals(mesh):
    triangles = mesh.vertices[mesh.faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    vertex_normals = np.zeros_like(mesh.vertices)
    for corner in range(3):
        np.add.at(vertex_normals, mesh.faces[:, corner], face_normals)
    return normalized(vertex_normals), normalized(face_normals)


def normalized(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
