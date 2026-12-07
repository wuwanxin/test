"""M04. Run the registered GeoStyle refinement and verify its correspondence."""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from _context import B, CONFIG, TASK
from generateanimal3d import adapters
from generateanimal3d.storage import digest, read, write
from smal_assets import Mesh, PROJECT, audit, source_mesh

settings = CONFIG["model_build"]
recognized = {item["id"]: item["species"] for item in read(B / "reports/recognition.json")["subjects"]}
entries = []
for subject in TASK["spec"]["subjects"]:
    animal = subject["id"]
    source = source_mesh(animal)
    out = B / "outputs/refinement" / animal
    out.mkdir(parents=True, exist_ok=True)
    breed = subject.get("breed")
    profile = settings.get("breeds", {}).get(breed)
    result = {"id": animal, "breed": breed, "source_mesh": str(source.path.relative_to(B)),
              "final_mesh": str((out / "final.obj").relative_to(B)), "applied": False}
    if profile and profile["species"] == recognized[animal]:
        config = settings["geostyle"]
        optimizer = Path(tempfile.mkdtemp(prefix="geostyle-", dir=out))
        weights = B / "references" / f"{breed}.safetensors"
        command = [config.get("python", sys.executable), PROJECT / "tools/geostyle_refinement/run_corgi_pilot.py",
                   "--geostyle", config["source"], "--model", config["model"], "--mesh", source.path,
                   "--lora", weights, "--output", optimizer, "--epochs", profile["steps"],
                   "--regularization-weight", profile["regularization_weight"], "--prompt", profile["prompt"]]
        env = os.environ.copy()
        env.update(PYTHONPATH=config["dependencies"], TORCH_EXTENSIONS_DIR=config["torch_extensions"])
        if config.get("tool_bin"):
            env["PATH"] = config["tool_bin"] + os.pathsep + env["PATH"]
        with adapters.gpu_lease(CONFIG) as index:
            env["CUDA_VISIBLE_DEVICES"] = index
            with (B / "logs" / f"geostyle-{animal}.log").open("w", encoding="utf-8") as log:
                subprocess.run([str(argument) for argument in command], env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
        artifacts = list(optimizer.glob("result/**/refined_mesh.obj"))
        if len(artifacts) != 1:
            raise ValueError(f"Expected one finalized GeoStyle mesh, found {len(artifacts)}")
        optimized = artifacts[0]
        audit(source, Mesh.read(optimized))
        for filename in ("source_vertex.npy", "vertex_delta.npy", "transform.json", "metrics.json"):
            shutil.copyfile(optimized.parent / filename, out / filename)
        shutil.copyfile(optimized, out / "final.obj")
        result.update(applied=True, version=profile["version"], base_model=config["model_version"],
                      dataset=profile["dataset"], lora_sha256=digest(weights), prompt=profile["prompt"],
                      steps=profile["steps"], parameters=str((optimizer / "pilot.yml").relative_to(B)))
    else:
        shutil.copyfile(source.path, out / "final.obj")
        np.save(out / "source_vertex.npy", np.arange(len(source.vertices), dtype=np.int64))
        np.save(out / "vertex_delta.npy", np.zeros_like(source.vertices))
        write(out / "transform.json", {"axis_transform": np.eye(3).tolist(), "scale": 1,
                                      "center_original": [0, 0, 0]})
        write(out / "metrics.json", {**audit(source, source), "max_abs_coordinate_change": 0.0})
        result["reason"] = "breed_not_provided" if breed is None else (
            "breed_not_registered" if profile is None else "breed_species_mismatch")
    final = Mesh.read(out / "final.obj")
    audit(source, final)
    np.testing.assert_array_equal(np.load(out / "source_vertex.npy", allow_pickle=False), np.arange(len(final.vertices)))
    np.testing.assert_allclose(np.load(out / "vertex_delta.npy", allow_pickle=False), final.vertices - source.vertices,
                               rtol=0, atol=1e-10)
    result["final_mesh_sha256"] = digest(final.path)
    entries.append(result)
write(B / "reports/refinement.json", {"module": "M04", "subjects": entries})
