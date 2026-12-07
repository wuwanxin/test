"""Run GeoStyle SDS/Jacobian deformation with strict or upstream mesh processing."""
import argparse
import math
import os
from pathlib import Path
import runpy
import shutil
import sys

import yaml

from strict_mesh import Mesh, audit, file_hash, write_json


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected pinned GeoStyle source near: {old[:90]}")
    return text.replace(old, new)


def adapt_loop(path):
    source = path.read_text(encoding="utf-8")
    source = replace_once(source, "import pymeshlab", (
        "from strict_mesh import Mesh, finalize, normalized_vertices\n"
        "from run_roundtrip import load_solver"
    ))
    source = replace_once(source, "from NeuralJacobianFields import SourceMesh\n", "")
    source = replace_once(source, "dr.RasterizeGLContext()", "dr.RasterizeCudaContext()")
    start = source.index("    ms = pymeshlab.MeshSet()")
    end = source.index("    if cfg.mtl is not None:", start)
    source = source[:start] + """    strict_mesh = Mesh.read(cfg.mesh)
    normalized, transform = normalized_vertices(strict_mesh.vertices)
    load_mesh = obj.load_obj(cfg.mesh)
    np.testing.assert_array_equal(load_mesh.t_pos_idx.cpu().numpy(), strict_mesh.faces)
    np.testing.assert_array_equal(load_mesh.t_tex_idx.cpu().numpy(), strict_mesh.face_uv)
    load_mesh.v_pos = torch.as_tensor(normalized, dtype=torch.float32, device=device)
    if cfg.log_vertex_color:
        vertex_color = (load_mesh.v_pos + 1) / 2

""" + source[end:]
    start = source.index("    jacobian_source = SourceMesh.")
    end = source.index("    with torch.no_grad():", start)
    source = source[:start] + """    poisson_path = pathlib.Path(__file__).resolve().parents[1] / "src/NeuralJacobianFields/PoissonSystem.py"
    solver = load_solver(poisson_path)
    jacobian_source = solver.poisson_system_matrices_from_mesh(
        normalized, strict_mesh.faces
    ).create_poisson_solver().to(device)

""" + source[end:]
    source = source.replace("jacobian_source.vertices_from_jacobians(", "jacobian_source.solve_poisson(")
    source = replace_once(source, "        optimizer.step()\n", """        optimizer.step()
        if (it + 1) in cfg.snapshot_steps:
            with torch.no_grad():
                snapshot = jacobian_source.solve_poisson(gt_jacobians)[0].cpu().numpy()
            finalize(strict_mesh, snapshot, transform, output_path / "snapshots" / f"step-{it + 1}")
""")
    return replace_once(source, "    video.close()\n    obj.write_obj(\n", """    video.close()
    torch.cuda.synchronize()
    with torch.no_grad():
        final_positions = jacobian_source.solve_poisson(gt_jacobians)[0].cpu().numpy()
    import json
    metrics = finalize(strict_mesh, final_positions, transform, output_path / "strict")
    metrics.update(geometry_optimization_steps=cfg.epochs, seed=cfg.seed,
                   max_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))
    (output_path / "strict/metrics.json").write_text(json.dumps(metrics, indent=2))
    obj.write_obj(
""")


def observe_native_loop(path):
    source = path.read_text(encoding="utf-8")
    source = replace_once(source, "dr.RasterizeGLContext()", "dr.RasterizeCudaContext()")
    source = replace_once(source, "    load_mesh = mesh.unit_size(load_mesh)", """    prepared_vertices = load_mesh.v_pos.cpu().numpy().copy()
    load_mesh = mesh.unit_size(load_mesh)
    prepared_mean = load_mesh.v_pos.mean(dim=0).cpu().numpy()
""".rstrip())
    return replace_once(source, "    video.close()\n    obj.write_obj(\n", """    video.close()
    torch.cuda.synchronize()
    with torch.no_grad():
        final_positions = jacobian_source.vertices_from_jacobians(gt_jacobians)[0].cpu().numpy()
    low, high = prepared_vertices.min(axis=0), prepared_vertices.max(axis=0)
    restored = (final_positions + prepared_mean) * ((high - low).max() / 2) + (low + high) / 2
    np.savez(output_path / "native-measurement.npz",
             vertices_before=prepared_vertices, vertices_after=restored,
             faces=load_mesh.t_pos_idx.cpu().numpy(),
             uv=load_mesh.v_tex.cpu().numpy(), face_uv=load_mesh.t_tex_idx.cpu().numpy(),
             geometry_optimization_steps=cfg.epochs, seed=cfg.seed,
             max_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))
    obj.write_obj(
""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geostyle", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--prompt", default="A TOK corgi dog, standing on four short legs, long low body")
    parser.add_argument("--regularization-weight", type=float, default=0.1)
    parser.add_argument("--snapshot-steps", type=int, nargs="*", default=[])
    parser.add_argument("--encoder-path", type=Path,
                        help="Reuse a fitted GeoStyle encoder for matched comparisons on the same mesh")
    parser.add_argument("--mesh-mode", choices=("strict", "upstream"), default="strict")
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError("The pilot needs at least one optimization step")
    if not math.isfinite(args.regularization_weight) or args.regularization_weight < 0:
        raise ValueError("Regularization weight must be finite and nonnegative")
    if args.snapshot_steps and (
        args.mesh_mode != "strict" or any(step < 1 or step >= args.epochs for step in args.snapshot_steps)
    ):
        raise ValueError("Snapshots require strict mode and steps before the final epoch")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.lora.is_file():
        raise FileNotFoundError(args.lora)
    if args.encoder_path is not None and not args.encoder_path.is_file():
        raise FileNotFoundError(args.encoder_path)
    mesh = Mesh.read(args.mesh.resolve())
    audit(mesh, mesh)

    repo = args.output / "runtime"
    shutil.copytree(args.geostyle, repo, dirs_exist_ok=True)
    loop = repo / "scripts/loop.py"
    configure_loop = adapt_loop if args.mesh_mode == "strict" else observe_native_loop
    loop.write_text(configure_loop(loop), encoding="utf-8")
    if args.mesh_mode == "upstream":
        processor = repo / "src/NeuralJacobianFields/MeshProcessor.py"
        code = processor.read_text(encoding="utf-8")
        sampling = "igl.random_points_on_mesh(n, self.vertices, self.faces)"
        processor.write_text(replace_once(code, sampling, sampling + "[:2]"), encoding="utf-8")
    obj_loader = repo / "src/nvdiffrec/src/obj.py"
    code = obj_loader.read_text(encoding="utf-8")
    for corner in ("vs[0]", "vs[i + 1]", "vs[i + 2]"):
        old = f"vv = {corner}.split('/')"
        code = replace_once(code, old, f"{old}\n" + (" " * (12 if corner == "vs[0]" else 16))
                            + "if len(vv) == 2: vv.append('')")
    obj_loader.write_text(code, encoding="utf-8")
    for name in ("src/geostyle/guidance/sdxl.py", "src/geostyle/utilities/approx_encoder.py"):
        path = repo / name
        code = path.read_text(encoding="utf-8")
        code = replace_once(code, '"1.0": "stabilityai/stable-diffusion-xl-base-1.0",',
                            f'"1.0": {str(args.model.resolve())!r},')
        code = replace_once(code, "resume_download=True,", 'variant="fp16", local_files_only=True,')
        if "approx_encoder" in name:
            code = replace_once(code, "dr.RasterizeGLContext()", "dr.RasterizeCudaContext()")
            code = replace_once(code, "vae = pipeline.vae.eval()",
                                "vae = pipeline.vae.float().eval()\n    del pipeline")
        else:
            code = replace_once(code, 'model_type: Literal["stabilityai/stable-diffusion-xl-base-1.0"]',
                                "model_type: str")
            code = replace_once(code, "self.pipeline.load_lora_weights(str(self.lora_path))",
                                "self.pipeline.load_lora_weights(str(self.lora_path.parent), "
                                "weight_name=self.lora_path.name, local_files_only=True)")
        path.write_text(code, encoding="utf-8")

    config = yaml.safe_load((repo / "configs/deformation/hand_maman.yml").read_text(encoding="utf-8"))
    config.update(output_path=str(args.output / "result"), gpu=0, mesh=str(mesh.path),
                  lora_model=str(args.lora.resolve()), epochs=args.epochs, lr=0.001,
                  text_prompt=args.prompt,
                  cfg_scale=15.0, sds_weight=1.0, regularize_jacobians_weight=args.regularization_weight,
                  train_res=512, batch_size=1, log_res=512, log_interval=20,
                  log_interval_im=20, log_vertex_color=0, use_cage_loss=False,
                  segmented_label_path=None, approx_encoder=1, num_latent_img_dataset=24,
                  approx_encoder_path=str(args.encoder_path.resolve()) if args.encoder_path else None,
                  random_light_rotation=0, random_light_rotation_latent_img_dataset=0,
                  texture_res=[1024, 1024], snapshot_steps=args.snapshot_steps)
    config_path = args.output / "pilot.yml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    write_json(args.output / "pilot-manifest.json", {
        "source_mesh_sha256": file_hash(mesh.path), "lora_sha256": file_hash(args.lora),
        "family": "GeoStyle SDS with Jacobian deformation",
        "mesh_mode": args.mesh_mode,
        "cage_loss": False,
        "approx_encoder_fit_images": 0 if args.encoder_path else 24,
        "reused_encoder_sha256": file_hash(args.encoder_path) if args.encoder_path else None,
    })
    os.chdir(repo)
    sys.path[0:0] = [str(repo / "scripts"), str(repo / "src")]
    if args.mesh_mode == "upstream":
        # The native file I/O is intact. Both modes use the same installed sparse back end.
        from run_roundtrip import load_solver
        solver_path = repo / "src/NeuralJacobianFields/PoissonSystem.py"
        sys.modules["NeuralJacobianFields.PoissonSystem"] = load_solver(solver_path)
    sys.argv = [str(repo / "scripts/main.py"), "--config", str(config_path)]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
