"""Check the pinned GeoStyle Poisson path without updating any Jacobian field."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import time

import numpy as np
import scipy.sparse
from scipy.sparse.csgraph import connected_components
import torch

from strict_mesh import Mesh, audit, file_hash, finalize, normalized_vertices, write_json


def load_solver(source_path):
    """Adapt sparse operations to the installed PyTorch and libigl."""
    settings = "USE_TORCH_SPARSE = True"
    legacy_multiply = (
        "res = torch.sparse.addmm(tensor_zero_hack, "
        "torch.sparse_coo_tensor(self.inds.double(),self.vals.double()) , "
        "(dense.double())).type_as(self.vals)"
    )
    script = source_path.read_text(encoding="utf-8")
    if script.count(settings) != 1 or script.count(legacy_multiply) != 1:
        raise ValueError("Unexpected GeoStyle Poisson source. Review the compatibility changes.")
    script = script.replace(settings, "USE_TORCH_SPARSE = False").replace(
        legacy_multiply,
        "res = torch.sparse.mm(torch.sparse_coo_tensor(self.inds, self.vals, (self.n, self.m)), "
        "dense.type_as(self.vals))",
    )
    spec = spec_from_file_location("geostyle_poisson", source_path)
    module = module_from_spec(spec)
    exec(compile(script, str(source_path), "exec"), vars(module))
    module._convert_sparse_igl_grad_to_our_convention = interleave_gradient
    return module


def interleave_gradient(matrix):
    # libigl may omit exact zero coefficients, so use row indices rather than stored-entry counts.
    gradient = matrix.tocoo()
    faces = gradient.shape[0] // 3
    component, face = np.divmod(gradient.row, faces)
    return np.vstack((3 * face + component, gradient.col)), gradient.data, *gradient.shape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geostyle", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--texture", type=Path, required=True)
    parser.add_argument("--hair", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.monotonic()
    source = Mesh.read(args.mesh)
    audit(source, source)
    texture_before, hair_before = file_hash(args.texture), file_hash(args.hair)
    scale_v, transform = normalized_vertices(source.vertices)
    rows = source.faces.reshape(-1)
    cols = source.faces[:, [1, 2, 0]].reshape(-1)
    adjacency = scipy.sparse.coo_matrix(
        ([1] * len(rows), (rows, cols)), shape=(len(scale_v), len(scale_v))
    ).tocsr()
    components = connected_components(adjacency, directed=False, return_labels=False)
    if components != 1:
        raise ValueError(f"One point constraint requires one connected mesh. Found {components}.")
    code = args.geostyle / "src" / "NeuralJacobianFields" / "PoissonSystem.py"
    poisson = load_solver(code)
    system = poisson.poisson_system_matrices_from_mesh(scale_v, source.faces)
    solver = system.create_poisson_solver()
    with torch.no_grad():
        jacobians = solver.jacobians_from_vertices(torch.from_numpy(scale_v)[None, ...])
        solved = solver.solve_poisson(jacobians)[0].numpy()
    metrics = finalize(source, solved, transform, args.output, roundtrip=True)
    texture_after, hair_after = file_hash(args.texture), file_hash(args.hair)
    if texture_before != texture_after or hair_before != hair_after:
        raise ValueError("An original texture or hair asset changed during roundtrip")
    metrics.update(
        elapsed_seconds=time.monotonic() - t0,
        connected_components=int(components),
        torch_version=str(torch.__version__),
        source_poisson_sha256=file_hash(code),
        texture_sha256=texture_after,
        quantized_hair_sha256=hair_after,
        backend="GeoStyle NJF Poisson (CPU float64, Cholespy, torch.sparse.mm)",
    )
    write_json(args.output / "metrics.json", metrics)
    print(f"Roundtrip error {metrics['max_abs_coordinate_change']:.4g} <= {metrics['tolerance']:.4g}")


if __name__ == "__main__":
    main()
