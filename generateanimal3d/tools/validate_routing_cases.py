"""Real-photo negative acceptance cases; never run reconstruction on unexpected recognition success."""
import copy
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from generateanimal3d import workflow, adapters
from generateanimal3d.routing import RoutingError
from generateanimal3d.storage import read, write, digest


def morphology_fixture():
    config = read(ROOT / "configs/server.json")
    target = ROOT / "acceptance/routing-v0.2/morphology-fixture"
    for folder in ("outputs/meshes", "reports", "logs", "references"):
        (target / folder).mkdir(parents=True, exist_ok=True)
    source = Path(config["animallift"]["base"]) / "outputs/meshes/our_biped_dog_mesh.obj"
    shutil.copyfile(source, target / "outputs/meshes/dog_mesh.obj")
    shutil.copyfile(config["preset_registry"], target / "references/preset-registry.json")
    write(target / "reports/recognition.json", {"subjects":[{"id":"dog","species":"dog"}],
          "fixture_only":True, "note":"Known dog fixture; image recognition is not executed in this worker test"})
    write(target / "task.json", {"job_dir":str(target), "config":config, "spec":{"subjects":[{"id":"dog"}]}})
    code = None
    try:
        adapters.worker(target / "task.json", config, "matching")
    except RoutingError as exc:
        code = exc.code
    result = {"passed":code == "MORPHOLOGY_MISMATCH", "actual":code,
              "scope":"Matching worker only, using a preserved AnimalLift dog mesh outside the long-body range",
              "source_mesh":str(source), "source_sha256":digest(source), "fallback_used":False,
              "failure":read(target / "reports/matching-failure.json")}
    write(target.parent / "morphology-negative.json", result)
    print(result)
    if not result["passed"]: raise SystemExit(1)


def main():
    target = ROOT / "acceptance/photo-only-v0.2"
    target.mkdir(parents=True, exist_ok=True)
    config = read(ROOT / "configs/server.json")
    original = read(ROOT / "configs/example-cat-dog.json")
    dog = original["subjects"][1]
    import subprocess
    blank = target / "blank.png"
    subprocess.run([config["animallift"]["python"], "-c",
                    "from PIL import Image; import sys; Image.new('RGB', (320, 320), '#808080').save(sys.argv[1])",
                    str(blank)], check=True)
    cases = [
        ("no_animal", {"id":"pet", "photo":str(blank)}, "RECOGNITION_UNCERTAIN", False),
        ("no_dog_preset", {**dog, "id":"pet", "species":"auto"}, "NO_AVAILABLE_PRESET", True),
        ("category_conflict", {**dog, "id":"pet", "species":"cat"}, "SPECIES_MISMATCH", False),
    ]
    results = []
    for name, subject, expected, disable in cases:
        cfg = copy.deepcopy(config)
        if disable:
            registry = read(config["preset_registry"])
            registry["presets"] = [p for p in registry["presets"] if p["species"] != "dog"]
            file = target / (name + "-registry.json")
            write(file, registry)
            cfg["preset_registry"] = str(file)
        config_file, spec_file = target / (name + "-config.json"), target / (name + "-spec.json")
        write(config_file, cfg)
        write(spec_file, {"schema_version":1, "profile":"auto", "subjects":[subject]})
        job = workflow.create(config_file, spec_file)
        code = None
        try:
            workflow.run(job, only_until="recognition")
        except RoutingError as exc:
            code = exc.code
        state = read(job / "state.json")
        passed = code == expected and state["status"] == "failed" and state["stages"]["recognition"]["attempts"] == 1
        passed = passed and not list((job / "outputs").rglob("*.obj")) and not (job / "references/Fox.glb").exists()
        results.append({"case":name, "expected":expected, "actual":code, "passed":passed, "job":str(job), "reconstruction_called":False})
    result = {"passed":all(r["passed"] for r in results), "cases":results, "fallback_used":False}
    write(target / "negative-cases.json", result)
    print(result)
    if not result["passed"]: raise SystemExit(1)


if __name__ == "__main__":
    if "--morphology-only" in sys.argv: morphology_fixture()
    else: main()
