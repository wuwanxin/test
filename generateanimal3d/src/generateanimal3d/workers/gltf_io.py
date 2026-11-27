"""Small, strict glTF 2 / GLB utilities for the internal pet asset pipeline."""
from __future__ import annotations

import base64
import copy
import json
import math
import struct
from pathlib import Path

import numpy as np

WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
DTYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}


def read_glb(path):
    raw = Path(path).read_bytes()
    if len(raw) < 20 or struct.unpack_from("<III", raw) != (0x46546C67, 2, len(raw)):
        raise ValueError(f"Invalid GLB header: {path}")
    offset, doc, binary = 12, None, b""
    while offset < len(raw):
        length, kind = struct.unpack_from("<II", raw, offset)
        offset += 8
        chunk = raw[offset:offset + length]
        if len(chunk) != length or length % 4:
            raise ValueError("Invalid GLB chunk")
        if kind == 0x4E4F534A:
            doc = json.loads(chunk)
        elif kind == 0x004E4942:
            binary = chunk
        offset += length
    if doc is None:
        raise ValueError("GLB JSON missing")
    return doc, binary


def write_glb(path, doc, binary):
    doc = copy.deepcopy(doc)
    doc["buffers"] = [{"byteLength": len(binary)}]
    text = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 4)
    binary += b"\0" * (-len(binary) % 4)
    raw = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(text) + 8 + len(binary))
    raw += struct.pack("<II", len(text), 0x4E4F534A) + text
    raw += struct.pack("<II", len(binary), 0x004E4942) + binary
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(raw)


def from_archive(archive, entry):
    doc = json.loads(archive.read(entry))
    if len(doc.get("buffers", [])) != 1:
        raise ValueError("The source pipeline requires a single embedded buffer")
    uri = doc["buffers"][0]["uri"]
    if not uri.startswith("data:"):
        raise ValueError("The source pipeline requires an embedded buffer")
    return doc, base64.b64decode(uri.split(",", 1)[1])


def accessor(doc, binary, index):
    a = doc["accessors"][index]
    if "sparse" in a:
        raise ValueError("Sparse accessors are outside the V1 pipeline")
    view = doc["bufferViews"][a["bufferView"]]
    if view.get("buffer", 0) != 0:
        raise ValueError("Only one embedded buffer is supported")
    width, dtype = WIDTHS[a["type"]], np.dtype(DTYPES[a["componentType"]])
    size = width * dtype.itemsize
    stride = view.get("byteStride", size)
    local_offset = a.get("byteOffset", 0)
    required = local_offset + (a["count"] - 1) * stride + size if a["count"] else local_offset
    if stride < size or required > view["byteLength"]:
        raise ValueError(f"Accessor {index} exceeds its bufferView")
    start = view.get("byteOffset", 0) + local_offset
    if view.get("byteOffset", 0) + view["byteLength"] > len(binary):
        raise ValueError("bufferView exceeds binary chunk")
    array = np.ndarray((a["count"], width), dtype=dtype, buffer=binary,
                       offset=start, strides=(stride, dtype.itemsize)).copy()
    if a.get("normalized"):
        divisor = {5120: 127, 5121: 255, 5122: 32767, 5123: 65535}[a["componentType"]]
        return np.maximum(array.astype(float) / divisor, -1)
    return array


def replace_accessor(doc, binary, index, values):
    a = doc["accessors"][index]
    if a.get("normalized") or a["componentType"] != 5126:
        raise ValueError("Only non-normalized float accessors can be rewritten")
    view = doc["bufferViews"][a["bufferView"]]
    width = WIDTHS[a["type"]]
    start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = view.get("byteStride", width * 4)
    for i, row in enumerate(np.asarray(values, dtype="<f4")):
        binary[start + i * stride:start + i * stride + width * 4] = row.tobytes()
    if "min" in a:
        a["min"] = np.min(values, axis=0).tolist()
    if "max" in a:
        a["max"] = np.max(values, axis=0).tolist()


def compact(doc, binary):
    """Copy only referenced accessors and images; remove unused animation/mesh bytes."""
    doc = copy.deepcopy(doc)
    references = []
    for mesh in doc.get("meshes", []):
        for p in mesh["primitives"]:
            references.extend((p["attributes"], key) for key in p["attributes"])
            if "indices" in p:
                references.append((p, "indices"))
            for target in p.get("targets", []):
                references.extend((target, key) for key in target)
    for skin in doc.get("skins", []):
        if "inverseBindMatrices" in skin:
            references.append((skin, "inverseBindMatrices"))
    for animation in doc.get("animations", []):
        for sampler in animation["samplers"]:
            references.extend([(sampler, "input"), (sampler, "output")])
    used = sorted({container[key] for container, key in references})
    output, views, accessors, remap = bytearray(), [], [], {}
    for old in used:
        a = copy.deepcopy(doc["accessors"][old])
        if a.get("normalized"):
            # Preserve raw integer values rather than the normalized decode.
            raw_a = copy.deepcopy(a)
            raw_a.pop("normalized", None)
            temp = copy.deepcopy(doc)
            temp["accessors"][old] = raw_a
            data = accessor(temp, binary, old).tobytes()
        else:
            data = accessor(doc, binary, old).tobytes()
        output.extend(b"\0" * (-len(output) % 4))
        view = {"buffer": 0, "byteOffset": len(output), "byteLength": len(data)}
        original_view = doc["bufferViews"][a["bufferView"]]
        if "target" in original_view:
            view["target"] = original_view["target"]
        a["bufferView"] = len(views)
        a.pop("byteOffset", None)
        views.append(view)
        remap[old] = len(accessors)
        accessors.append(a)
        output.extend(data)
    for container, key in references:
        container[key] = remap[container[key]]
    for img in doc.get("images", []):
        if "bufferView" not in img:
            raise ValueError("Images must be embedded")
        old_view = doc["bufferViews"][img["bufferView"]]
        start = old_view.get("byteOffset", 0)
        data = binary[start:start + old_view["byteLength"]]
        output.extend(b"\0" * (-len(output) % 4))
        img["bufferView"] = len(views)
        views.append({"buffer": 0, "byteOffset": len(output), "byteLength": len(data)})
        output.extend(data)
    doc["accessors"], doc["bufferViews"] = accessors, views
    doc["buffers"] = [{"byteLength": len(output)}]
    return doc, bytes(output)


def qnormalize(q):
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q)


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw*bx + ax*bw + ay*bz - az*by,
                     aw*by - ax*bz + ay*bw + az*bx,
                     aw*bz + ax*by - ay*bx + az*bw,
                     aw*bw - ax*bx - ay*by - az*bz])


def qinverse(q):
    q = qnormalize(q)
    return np.array([-q[0], -q[1], -q[2], q[3]])


def rotation_matrix(q):
    x, y, z, w = qnormalize(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def matrix_quaternion(r):
    # Eigenvector formulation remains stable for rotations near 180 degrees.
    k = np.array([[r[0,0]-r[1,1]-r[2,2], r[1,0]+r[0,1], r[2,0]+r[0,2], r[2,1]-r[1,2]],
                  [r[1,0]+r[0,1], r[1,1]-r[0,0]-r[2,2], r[2,1]+r[1,2], r[0,2]-r[2,0]],
                  [r[2,0]+r[0,2], r[2,1]+r[1,2], r[2,2]-r[0,0]-r[1,1], r[1,0]-r[0,1]],
                  [r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1], r.trace()]]) / 3
    values, vectors = np.linalg.eigh(k)
    q = qnormalize(vectors[:, np.argmax(values)])
    return q if q[3] >= 0 else -q


def trs_matrix(trs):
    result = np.eye(4)
    result[:3,:3] = rotation_matrix(trs.get("rotation", [0,0,0,1])) @ np.diag(trs.get("scale", [1,1,1]))
    result[:3,3] = trs.get("translation", [0,0,0])
    return result


def decompose(matrix):
    scale = np.linalg.norm(matrix[:3,:3], axis=0)
    u, _, v = np.linalg.svd(matrix[:3,:3] / scale)
    rotation = u @ v
    if np.linalg.det(rotation) <= 0 or np.any(scale <= 0):
        raise ValueError("Mirrored bones are outside V1")
    return {"translation": matrix[:3,3].tolist(),
            "rotation": matrix_quaternion(rotation).tolist(), "scale": scale.tolist()}


def bind_skeleton(doc, binary):
    if len(doc.get("skins", [])) != 1:
        raise ValueError("V1 requires one skin shared by all character meshes")
    nodes, skin = doc["nodes"], doc["skins"][0]
    parents = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}
    ibm = accessor(doc, binary, skin["inverseBindMatrices"])
    worlds = {node: np.linalg.inv(m.reshape(4,4, order="F")) for node, m in zip(skin["joints"], ibm)}
    joints = []
    for node in skin["joints"]:
        parent = parents.get(node)
        parent_world = worlds[parent] if parent in worlds else np.eye(4)
        joints.append({"name": nodes[node]["name"],
                       "parent": nodes[parent]["name"] if parent in worlds else None,
                       "rest": decompose(np.linalg.inv(parent_world) @ worlds[node]),
                       "bind_position": worlds[node][:3,3].tolist()})
    return joints


def dump_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
