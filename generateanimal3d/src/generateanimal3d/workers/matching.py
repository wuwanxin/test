"""Match model geometry to explicit ranges; do not treat a donor name as a breed prediction."""
import numpy as np
from _context import B, TASK
from generateanimal3d.routing import choose, RoutingError
from generateanimal3d.storage import read, write

catalog = read(B / "references/preset-registry.json")
recognition = {s["id"]: s for s in read(B / "reports/recognition.json")["subjects"]}
matched = []
try:
    for subject in TASK["spec"]["subjects"]:
        path = B / "outputs/meshes" / (subject["id"] + "_mesh.obj")
        vertices = np.array([[float(v) for v in line.split()[1:4]] for line in path.read_text().splitlines() if line.startswith("v ")])
        if vertices.shape != (3889, 3) or not np.isfinite(vertices).all():
            raise RoutingError("MESH_INVALID", "Expected finite AnimalLift reference-topology vertex positions")
        extent = np.ptp(vertices, axis=0)
        if np.any(extent < 1e-6):
            raise RoutingError("MESH_INVALID", "Degenerate generated body extent")
        metrics = {"length_height": float(extent[0]/extent[1]), "width_height": float(extent[2]/extent[1])}
        species = recognition[subject["id"]]["species"]
        preset, comparisons = choose(catalog, species, metrics, subject.get("preset"))
        matched.append({"id": subject["id"], "species": species, "preset": preset["id"], "metrics": metrics,
                        "comparisons": comparisons, "breed_recognized": False, "geometry_gate": "Overall bounds ratios only"})
    write(B / "reports/matching.json", {"passed": True, "fallback": "error", "subjects": matched})
except RoutingError as exc:
    write(B / "reports/matching-failure.json", {"code": exc.code, "message": str(exc), "details": exc.details, "completed_subjects": matched})
    raise
