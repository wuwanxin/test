"""Scale strict GeoStyle vertex displacements in the original AnimalLift coordinates."""
import argparse
import math
from pathlib import Path

import numpy as np

from strict_mesh import Mesh, audit, file_hash, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--refined", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strength", type=float, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.strength) or args.strength < 0:
        raise ValueError("Strength must be finite and nonnegative")
    source, refined = Mesh.read(args.source), Mesh.read(args.refined)
    audit(source, refined)
    args.output.mkdir(parents=True, exist_ok=True)
    candidate = args.output / "refined_mesh.obj"
    if candidate.resolve() in {source.path.resolve(), refined.path.resolve()}:
        raise ValueError("The candidate must have a separate output path")
    delta = args.strength * (refined.vertices - source.vertices)
    temporary = candidate.with_suffix(".pending.obj")
    source.write_vertices(temporary, source.vertices + delta)
    result = audit(source, Mesh.read(temporary))
    result.update(strength=args.strength, source_sha256=file_hash(source.path),
                  refined_sha256=file_hash(refined.path),
                  mean_vertex_displacement=float(np.linalg.norm(delta, axis=1).mean()))
    np.save(args.output / "vertex_delta.npy", delta)
    write_json(args.output / "metrics.json", result)
    temporary.replace(candidate)


if __name__ == "__main__":
    main()
