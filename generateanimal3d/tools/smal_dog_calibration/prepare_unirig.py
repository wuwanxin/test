"""Stage baseline and calibrated SMAL bindings for UniRig skin-only inference."""

from pathlib import Path

import numpy as np

from inspect_case import read_obj


def normalized(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def main():
    for mesh in sorted(Path("inputs").glob("*.obj")):
        points, faces = read_obj(mesh)
        triangles = points[faces]
        cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals = np.zeros_like(points)
        for corner in range(3):
            np.add.at(normals, faces[:, corner], cross)
        for binding in sorted(Path("results").glob(f"{mesh.stem}-*.npz")):
            if binding.stem.endswith("-unirig"):
                continue
            with np.load(binding, allow_pickle=False) as data:
                joints, parents = data["joints"], data["parents"]
            names = np.array([f"SMAL_{index:02d}" for index in range(len(joints))])
            tails = joints.copy()
            for i, parent in enumerate(parents):
                children = np.flatnonzero(
                    (parents == i) & (np.linalg.norm(joints - joints[i], axis=1) > 1e-6)
                )
                if i == 0:
                    children = [25]
                if len(children):
                    tails[i] = joints[children[0]]
                else:
                    ray = joints[i] - joints[parent]
                    tails[i] += .015 * ray / max(np.linalg.norm(ray), 1e-8)
            matrices = np.repeat(np.eye(4, dtype=np.float32)[None], len(joints), axis=0)
            matrices[:, :3, 3] = joints
            matrices[1:, :3, 3] -= joints[parents[1:]]
            nodes = parents.tolist()
            nodes[0] = None
            staging = Path("staging") / binding.stem
            staging.mkdir(parents=True, exist_ok=True)
            np.savez(staging / "raw_data.npz",
                     vertices=points.astype("float32"), faces=faces.astype("int64"),
                     vertex_normals=normalized(normals).astype("float32"),
                     face_normals=normalized(cross).astype("float32"),
                     joints=joints.astype("float32"), tails=tails.astype("float32"),
                     parents=nodes, names=names, matrix_local=matrices, skin=None, cls="inference")


if __name__ == "__main__":
    main()
