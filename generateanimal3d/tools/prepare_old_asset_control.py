"""Reuse the exact first AnimalLift meshes for an isolated Fox binding comparison."""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from generateanimal3d import adapters
from generateanimal3d.storage import read, write, digest


def stage_project(target):
    project = target / "godot"
    project.mkdir(exist_ok=True)
    for name in ("project.godot", "Main.tscn", "Control.gd"):
        shutil.copyfile(ROOT / "resources/godot-control" / name, project / name)
    for subject in ("control_cat", "our_biped_dog"):
        dest = project / "assets" / subject
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("unbound.glb", "character_static.glb", "character.glb"):
            shutil.copyfile(target / "exports" / subject / name, dest / name)


def main():
    config = read(ROOT / "configs/server.json")
    original = Path(config["animallift"]["base"])
    template_job = ROOT / "runs/job-20261126-121923-ff828779"
    target = ROOT / "studies/old-assets-fox-20261127"
    if (target / "reports/prepared.json").exists():
        stage_project(target)
        print("Already prepared:", target)
        return
    for folder in ("inputs", "outputs/meshes", "outputs/textures", "outputs/hair", "references", "contracts", "results", "reports", "logs", "exports"):
        (target / folder).mkdir(parents=True, exist_ok=True)
    names = ["control_cat", "our_biped_dog"]
    subjects = []
    provenance = []
    for name, species in zip(names, ("cat", "dog")):
        for directory, filename in (("meshes", name + "_mesh.obj"), ("textures", name + "_uv.png"),
                                    ("hair", name + "_hair.npz"), ("hair", name + "_decoded_strands.npz")):
            source = original / "outputs" / directory / filename
            shutil.copyfile(source, target / "outputs" / directory / filename)
            provenance.append({"source": str(source), "copy": f"outputs/{directory}/{filename}", "sha256": digest(source)})
        photo = original / "inputs" / (name + ".png")
        shutil.copyfile(photo, target / "inputs" / photo.name)
        subjects.append({"id": name, "species": species, "photo": "inputs/" + photo.name})
        dest = target / "exports" / name
        dest.mkdir(exist_ok=True)
        for source in (original / "exports" / name).glob("*.tfx"):
            shutil.copyfile(source, dest / source.name)
    for name in ("common_rig.npz", "skeleton.profile.json"):
        shutil.copyfile(template_job / "contracts" / name, target / "contracts" / name)
    for name in ("predicted_weights.npz", "model_condition.npz"):
        shutil.copyfile(template_job / "results" / name, target / "results" / name)
    shutil.copyfile(template_job / "reports/tokenrig.json", target / "reports/tokenrig.json")
    shutil.copyfile(template_job / "references/Fox.glb", target / "references/Fox.glb")
    task = {"id": "old-assets-fox-20261127", "job_dir": str(target), "schema_version": 1, "config": config,
            "spec": {"subjects": subjects}, "diagnostic_only": True,
            "purpose": "Same original AnimalLift mesh: no rig vs Fox bind rest vs existing Fox animation",
            "generation_rerun": False, "template_skin_reused_from": str(template_job)}
    write(target / "task.json", task)
    write(target / "reports/source-provenance.json", provenance)
    adapters.worker(target / "task.json", config, "export_characters")
    adapters.worker(target / "task.json", config, "validate")
    # Produce a genuinely unskinned baseline, retaining identical geometry/material bytes.
    sys.path.insert(0, str(ROOT / "src/generateanimal3d/workers"))
    from gltf_io import read_glb, write_glb, compact
    for name in names:
        doc, binary = read_glb(target / "exports" / name / "character_static.glb")
        doc["nodes"] = [{"name": "unbound_source_mesh", "mesh": 0}]
        doc["scenes"] = [{"nodes": [0]}]
        doc["scene"] = 0
        doc.pop("skins")
        for mesh in doc["meshes"]:
            for primitive in mesh["primitives"]:
                primitive["attributes"].pop("JOINTS_0")
                primitive["attributes"].pop("WEIGHTS_0")
        doc["asset"]["generator"] = "Unbound baseline from preserved AnimalLift positions and UV texture"
        doc, binary = compact(doc, binary)
        write_glb(target / "exports" / name / "unbound.glb", doc, binary)
    stage_project(target)
    write(target / "reports/prepared.json", {"passed": True, "generation_rerun": False, "fur_rendered": False,
          "subjects": names, "original_mesh_hashes": [p for p in provenance if p["copy"].endswith(".obj")]})
    print(target)


if __name__ == "__main__":
    main()
