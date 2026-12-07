"""M05. Prove the selected mesh still belongs to the template vertex domain."""
import numpy as np

from _context import ANIMALS, B
from generateanimal3d.storage import digest, read, write
from smal_assets import PROFILE, Mesh, audit, final_mesh, model_parameters, source_mesh, topology_keys

reference = Mesh.read(B / "references/animal-reference.obj", triangulate_reference=True)
model = model_parameters()
if reference.vertices.shape != (3889, 3) or reference.faces.shape != (7774, 3):
    raise ValueError("Unexpected AnimalLift reference revision")
np.testing.assert_array_equal(topology_keys(reference.faces), topology_keys(model["f"]))
recognition = {entry["id"]: entry["species"] for entry in read(B / "reports/recognition.json")["subjects"]}
entries = []
for animal in ANIMALS:
    try:
        source, final = source_mesh(animal), final_mesh(animal)
        metrics = audit(source, final)
        np.testing.assert_array_equal(final.faces, reference.faces)
        np.testing.assert_allclose(final.uv[final.face_uv], reference.uv[reference.face_uv], rtol=0, atol=1e-6)
        source_spans, spans = np.ptp(source.vertices, axis=0), np.ptp(final.vertices, axis=0)
        if (source_spans <= 0).any() or (spans <= 0).any():
            raise ValueError("The shape has zero extent along a canonical axis")
    except (AssertionError, ValueError) as exc:
        write(B / "reports/smal_compatibility-failure.json", {
            "code": "SMAL_INCOMPATIBLE_MESH", "message": str(exc), "details": {"id": animal},
        })
        raise
    entries.append({"id": animal, **metrics, "species": recognition[animal], "mesh_sha256": digest(final.path),
                    "axes": {"forward": "+X", "up": "+Y"}, "source_spans": source_spans.tolist(),
                    "final_spans": spans.tolist(), "compatible": True})
write(B / "reports/compatibility.json", {"module": "M05", "profile": PROFILE, "subjects": entries})
