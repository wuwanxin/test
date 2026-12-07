"""Photo-to-character workflow. Animation and rendering consume its exported package."""
import shutil
from pathlib import Path

from . import adapters
from .contracts import ID
from .storage import canonical, digest, inventory, read, write


MODULES = {
    "recognition": "M01", "segmentation": "M02", "reconstruction": "M03",
    "refinement": "M04", "compatibility": "M05", "rigging": "M06",
    "skinning": "M07", "fur": "M08", "export": "M10",
}
INPUT_STAGES = {
    "recognition": (),
    "segmentation": ("recognition",),
    "reconstruction": ("segmentation",),
    "refinement": ("recognition", "reconstruction"),
    "compatibility": ("recognition", "refinement"),
    "rigging": ("refinement", "compatibility"),
    "skinning": ("refinement", "compatibility", "rigging"),
    "fur": ("reconstruction", "refinement", "compatibility"),
    "export": ("reconstruction", "refinement", "rigging", "skinning", "fur"),
}
WORKERS = {
    "recognition": ("recognition", True, False),
    "segmentation": ("segmentation", True, False),
    "reconstruction": ("generate", True, False),
    "refinement": ("refine_geometry", False, False),
    "compatibility": ("smal_compatibility", False, False),
    "rigging": ("smal_rigging", False, False),
    "skinning": ("smal_skinning", False, False),
    "fur": ("alembic_fur", False, True),
    "export": ("assemble_character", False, False),
}
PROJECT = Path(__file__).resolve().parents[2]


def dependencies(config):
    model = config["model_build"]
    animal = config["animallift"]
    paths = {f"animal_{key}": animal[key] for key in ("python", "source", "checkpoint", "vae")}
    paths.update({f"segmentation_{key}": value for key, value in config["mobile_sam"].items()})
    paths.update(reference_obj=model["reference_obj"], smal_parameters=model["smal_parameters"],
                 hair_anchor_template=str(Path(animal["source"]) / "assets/hair_map_meta_uvanchor.npz"),
                 blender=config["blender"], gltf_validator=config["gltf_validator_module"],
                 node=shutil.which("node") or "node")
    if model.get("breeds"):
        paths.update({f"geostyle_{key}": model["geostyle"][key]
                      for key in ("source", "model", "dependencies", "tool_bin", "torch_extensions")
                      if key in model["geostyle"]})
        paths.update({f"lora_{name}": entry["weights"] for name, entry in model["breeds"].items()})
        paths.update({f"joint_calibration_{name}": entry["joint_calibration"] for name, entry in
                      model["breeds"].items() if "joint_calibration" in entry})
    if (model.get("skinning", {}).get("method", "smal") != "smal" or
            any(entry.get("skin_method", "smal") != "smal" for entry in model.get("breeds", {}).values())):
        unirig = model["skinning"]["unirig"]
        paths.update({f"unirig_{key}": unirig[key] for key in ("source", "python", "config", "weights")})
    return paths


def freeze(root, config, spec):
    model = config["model_build"]
    for subject in spec["subjects"]:
        breed = subject.get("breed")
        if breed is not None and (not isinstance(breed, str) or not ID.fullmatch(breed)):
            raise ValueError("breed must be a lowercase identifier, such as corgi")
        if subject.get("preset") is not None:
            raise ValueError("Model building uses SMAL. Use breed for optional GeoStyle refinement.")
    references = root / "references"
    shutil.copyfile(model["reference_obj"], references / "animal-reference.obj")
    shutil.copyfile(model["smal_parameters"], references / "barc.pkl")
    shutil.copyfile(Path(config["animallift"]["source"]) / "assets/hair_map_meta_uvanchor.npz",
                    references / "hair-map-meta.npz")
    requested_breeds = {subject.get("breed") for subject in spec["subjects"]}
    for breed, entry in model.get("breeds", {}).items():
        if not ID.fullmatch(breed):
            raise ValueError(f"Invalid breed registry ID: {breed}")
        if breed not in requested_breeds:
            continue
        source = Path(entry["weights"])
        target = references / f"{breed}.safetensors"
        shutil.copyfile(source, target)
        if digest(target) != entry["sha256"]:
            raise ValueError(f"Incorrect GeoStyle LoRA checksum: {breed}")
        if "joint_calibration" in entry:
            shutil.copyfile(entry["joint_calibration"], references / f"{breed}-joint-calibration.json")
    write(references / "model-build.json", model)


def implementation(stage):
    package = Path(__file__).parent
    worker = WORKERS[stage][0]
    paths = [package / "adapters.py", package / "workers/_context.py",
             package / "workers" / f"{worker}.py"]
    if stage == "recognition":
        paths.append(package / "routing.py")
    if stage in ("refinement", "compatibility", "rigging", "skinning", "fur", "export"):
        paths.extend((package / "workers/smal_assets.py", PROJECT / "tools/geostyle_refinement/strict_mesh.py"))
    if stage == "refinement":
        paths.append(PROJECT / "tools/geostyle_refinement/run_corgi_pilot.py")
    if stage == "export":
        paths.extend((package / "workers/gltf_io.py", PROJECT / "tools/validate_gltf.cjs"))
    return canonical({"module": MODULES[stage], "deps": INPUT_STAGES[stage], "worker": WORKERS[stage],
                      "files": {path.relative_to(PROJECT).as_posix(): digest(path) for path in paths}})


def descendants(stage):
    affected = {stage}
    for candidate, deps in INPUT_STAGES.items():
        if affected.intersection(deps):
            affected.add(candidate)
    return affected - {stage}


def dispatch(stage, root, task):
    name, gpu, blender = WORKERS[stage]
    config = task["config"]
    if stage == "refinement" and config["model_build"].get("breeds"):
        seconds = config["model_build"]["geostyle"]["timeout_seconds"]
        config = {**config, "stage_timeout_seconds": seconds * len(task["spec"]["subjects"])}
    adapters.worker(root / "task.json", config, name, gpu, blender)
    return True


def outputs(root, stage, task):
    shared = {
        "recognition": "recognition", "segmentation": "input-preparation", "reconstruction": "generation",
        "refinement": "refinement", "compatibility": "compatibility", "rigging": "rigging",
        "skinning": "skinning", "fur": "fur", "export": "model-build",
    }
    paths = [root / "reports" / (shared[stage] + ".json")]
    report = read(paths[0])
    for subject in task["spec"]["subjects"]:
        animal = subject["id"]
        expected = {
            "recognition": (),
            "segmentation": (f"prepared/{animal}.png", f"inputs/{animal}_segmented_full.png"),
            "reconstruction": (f"outputs/meshes/{animal}_mesh.obj", f"outputs/textures/{animal}_uv.png",
                               f"outputs/hair/{animal}_hair.npz"),
            "refinement": tuple(f"outputs/refinement/{animal}/{name}" for name in
                                ("final.obj", "source_vertex.npy", "vertex_delta.npy", "transform.json", "metrics.json")),
            "compatibility": (),
            "rigging": (f"contracts/subjects/{animal}/skeleton.profile.json", f"outputs/rig/{animal}.npz"),
            "skinning": (f"outputs/skin/{animal}.npz",),
            "fur": tuple(f"outputs/groom/{animal}/{name}" for name in ("hair.abc", "hair-anchors.npz", "hair.json")),
            "export": tuple(f"exports/{animal}/{name}" for name in ("character.glb", "skeleton.profile.json", "hair.abc",
                                                                   "hair-anchors.npz", "hair.json", "manifest.json"))
                      + (f"reports/gltf-{animal}-character.glb.json",),
        }[stage]
        paths.extend(root / path for path in expected)
    if stage == "refinement":
        paths.extend(root / entry["parameters"] for entry in report["subjects"] if entry.get("parameters"))
    if stage == "export":
        paths.append(root / "reports/gltf-validation.json")
    return paths
