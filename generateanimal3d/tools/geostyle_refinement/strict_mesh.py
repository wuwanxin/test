"""Preserve AnimalLift vertex IDs, face order and per-corner UVs across GeoStyle."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class Mesh:
    path: Path
    lines: tuple
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    face_uv: np.ndarray

    @classmethod
    def read(cls, path, *, triangulate_reference=False):
        path = Path(path)
        lines = tuple(path.read_text(encoding="utf-8").splitlines(keepends=True))
        vertices, faces, uv, face_uv = [], [], [], []
        for line in lines:
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            key, *values = fields
            if key == "v" and len(values) == 3:
                vertices.append([float(value) for value in values])
            elif key == "vt" and len(values) == 2:
                uv.append([float(value) for value in values])
            elif key == "f" and (len(values) == 3 or (triangulate_reference and len(values) == 4)):
                # The AnimalLift output stores both indices independently at each corner.
                corners = [value.split("/") for value in values]
                if any(len(corner) != 2 for corner in corners):
                    raise ValueError("Strict mode requires v/vt triangle corners")
                indexed = [(int(i) - 1, int(j) - 1) for i, j in corners]
                for j in range(1, len(indexed) - 1):
                    face, texture = zip(indexed[0], indexed[j], indexed[j + 1])
                    faces.append(face)
                    face_uv.append(texture)
            elif key in {"v", "vt", "vn", "f"}:
                raise ValueError(f"Unsupported {key} record in the strict AnimalLift OBJ")
        v, f, uv, face_uv = (np.asarray(vertices, dtype="<f8"), np.asarray(faces, dtype="<i8"),
                             np.asarray(uv, dtype="<f8"), np.asarray(face_uv, dtype="<i8"))
        if any(len(a) == 0 for a in (v, f, uv, face_uv)) or not np.isfinite(v).all() or not np.isfinite(uv).all():
            raise ValueError("Invalid vertex, face or UV data")
        if f.min() < 0 or f.max() >= len(v) or face_uv.min() < 0 or face_uv.max() >= len(uv):
            raise ValueError("Vertex or face-corner UV index is out of bounds")
        if len(np.unique(f)) != len(v):
            raise ValueError("Unreferenced vertices make the strict Poisson solve ambiguous")
        return cls(path, lines, v, f, uv, face_uv)

    def write_vertices(self, path, vertices):
        path = Path(path)
        if path.resolve() == self.path.resolve():
            raise ValueError("The source OBJ must be kept separate")
        if vertices.shape != self.vertices.shape or not np.isfinite(vertices).all():
            raise ValueError("Invalid optimized vertex array")
        rows = iter(vertices)
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for line in self.lines:
                if line.partition("#")[0].split(maxsplit=1)[:1] == ["v"]:
                    stream.write("v " + " ".join(format(value, ".17g") for value in next(rows)) + "\n")
                else:
                    stream.write(line)


def audit(source, exported):
    structure = {}
    for field in ("faces", "uv", "face_uv"):
        first, second = getattr(source, field), getattr(exported, field)
        if not np.array_equal(first, second):
            raise ValueError(f"The optimizer changed source {field}")
        structure[field + "_sha256"] = array_hash(first)
    if source.vertices.shape != exported.vertices.shape:
        raise ValueError("The optimizer changed the vertex count")
    triangles = exported.vertices[exported.faces]
    area2 = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    diag = float(np.linalg.norm(np.ptp(source.vertices, axis=0)))
    if not np.isfinite(diag) or diag <= 0 or (area2 <= diag**2 * 1e-12).any():
        raise ValueError("Degenerate triangles in exported mesh")
    return {**structure, "vertices": len(exported.vertices), "triangles": len(exported.faces),
            "uv_vertices": len(exported.uv), "bounding_box_diagonal": diag,
            "min_triangle_area": float(area2.min() / 2), "degenerate_triangles": 0}


def normalized_vertices(vertices):
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    center = (low + high) / 2
    scale = 2 / float((high - low).max())
    normalized = (vertices - center) * scale
    return normalized, {"axis_transform": np.eye(3).tolist(), "center_original": center.tolist(),
                        "scale": scale, "mean_normalized_source": normalized.mean(axis=0).tolist()}


def restore_vertices(vertices, transform):
    return ((vertices + np.asarray(transform["mean_normalized_source"])) / transform["scale"]
            + np.asarray(transform["center_original"]))


def finalize(source, optimized, transform, out, *, roundtrip=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    restored = restore_vertices(optimized, transform)
    filename = "roundtrip_mesh" if roundtrip else "refined_mesh"
    path = out / f"{filename}.obj"
    temporary = out / f"{filename}.pending.obj"
    if path.resolve() == source.path.resolve():
        raise ValueError("The source OBJ must be kept separate")
    source.write_vertices(temporary, restored)
    metrics = audit(source, Mesh.read(temporary))
    delta = restored - source.vertices
    metrics.update(source_sha256=file_hash(source.path), vertex_count_preserved=True,
                   max_abs_coordinate_change=float(np.abs(delta).max()),
                   mean_vertex_displacement=float(np.linalg.norm(delta, axis=1).mean()))
    if roundtrip:
        tolerance = 1e-6 * metrics["bounding_box_diagonal"]
        if metrics["max_abs_coordinate_change"] > tolerance:
            temporary.unlink()
            raise ValueError(f"Coordinate roundtrip exceeded {tolerance}: {metrics}")
        metrics.update(roundtrip_passed=True, tolerance=tolerance, geometry_optimization_steps=0)
    np.save(out / "source_vertex.npy", np.arange(len(restored), dtype=np.int64))
    np.save(out / "vertex_delta.npy", delta)
    write_json(out / "transform.json", transform)
    write_json(out / "metrics.json", metrics)
    temporary.replace(path)
    return metrics
