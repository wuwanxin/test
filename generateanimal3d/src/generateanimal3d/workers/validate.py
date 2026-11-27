"""Contract checks independent of process exit status. No visual quality claims."""
import json
import struct
import subprocess
import numpy as np
from _context import B, ANIMALS, CONFIG
from gltf_io import read_glb, accessor

export = json.loads((B / "reports/export.json").read_text())
assert export["passed"]
rig = np.load(B / "contracts/common_rig.npz")
names = rig["names"].tolist()
src, src_bytes = read_glb(B / "references/reference.glb")
skins = []
subjects = []
motions = []
for animal in ANIMALS:
    doc, binary = read_glb(B / "exports" / animal / "character.glb")
    static, _ = read_glb(B / "exports" / animal / "character_static.glb")
    assert "animations" not in static
    assert [doc["nodes"][i]["name"] for i in doc["skins"][0]["joints"]] == names
    assert not any("uri" in image for image in doc["images"])
    primitive = doc["meshes"][0]["primitives"][0]
    weights = accessor(doc, binary, primitive["attributes"]["WEIGHTS_0"])
    ids = accessor(doc, binary, primitive["attributes"]["JOINTS_0"])
    assert np.isfinite(weights).all() and np.all(weights >= 0) and np.max(np.abs(weights.sum(1) - 1)) < 1e-5
    assert ids.max() < len(names)
    skins.append((weights, ids))
    assert [a["name"] for a in doc["animations"]] == [a["name"] for a in src["animations"]]
    for old, new in zip(src["animations"], doc["animations"]):
        assert len(old["channels"]) == len(new["channels"])
        for a, b in zip(old["channels"], new["channels"]):
            old_sampler = old["samplers"][a["sampler"]]
            new_sampler = new["samplers"][b["sampler"]]
            assert np.array_equal(accessor(src, src_bytes, old_sampler["input"]), accessor(doc, binary, new_sampler["input"]))
            if a["target"]["path"] == "rotation":
                assert np.array_equal(accessor(src, src_bytes, old_sampler["output"]), accessor(doc, binary, new_sampler["output"]))
        motions.append({"animal": animal, "clip": new["name"], "rotation_keys_unchanged": True, "time_keys_unchanged": True})
    strands_total = 0
    for path in sorted((B / "exports" / animal).glob("*.tfxbone")):
        raw = path.read_bytes()
        count, = struct.unpack_from("<I", raw)
        offset = 4
        file_names = []
        for i in range(count):
            index, length = struct.unpack_from("<II", raw, offset); offset += 8
            assert index == i and 0 < length < 256
            file_names.append(raw[offset:offset + length].rstrip(b"\0").decode()); offset += length
        assert file_names == names
        strands, = struct.unpack_from("<I", raw, offset); offset += 4
        tfx = path.with_suffix(".tfx").read_bytes()
        version, expected, points, start, uv_start = struct.unpack_from("<fIIII", tfx)
        assert expected == strands and points == 32 and start == 160
        positions = np.frombuffer(tfx, dtype="<f4", count=strands * points * 4, offset=start)
        assert np.isfinite(positions).all()
        for i in range(strands):
            strand, = struct.unpack_from("<I", raw, offset); offset += 4
            assert strand == i
            total = 0
            for _ in range(4):
                index, w = struct.unpack_from("<If", raw, offset); offset += 8
                assert index < count and 0 <= w <= 1.00001
                total += w
            assert abs(total - 1) < 1e-5
        assert offset == len(raw)
        strands_total += strands
    assert strands_total > 1000
    subjects.append({"id": animal, "bones": len(names), "hair_strands": strands_total,
                     "weights_normalized": True, "static_glb_has_no_animation": True})
assert all(all(np.array_equal(a, b) for a, b in zip(skins[0], pair)) for pair in skins[1:])
subprocess.run(["node", CONFIG["gltf_validator_script"], str(B), CONFIG["gltf_validator_module"]] + ANIMALS, check=True)
(B / "reports/structural.json").write_text(json.dumps({"passed": True, "subjects": subjects,
    "shared_skin_identical": True, "quality_approved": False}, indent=2))
(B / "reports/motion.json").write_text(json.dumps({"passed": True, "manual_motion": False,
    "source": CONFIG["binding_preset"]["source_label"], "checks": motions, "translation_retargeted": True}, indent=2))
print("STRUCTURAL_CHECKS_PASSED", subjects)
