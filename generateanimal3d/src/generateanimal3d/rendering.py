"""Fixed renderer package protocol. Worker output is quarantined until verified."""
import shutil
import uuid
import zipfile
from pathlib import Path
from .storage import digest, inside, inventory, read, verify, write


def dispatch(root, config):
    request_path = root / "render_request.json"
    if not request_path.exists():
        project = root / "render_project"
        project.mkdir(exist_ok=True)
        resources = Path(config["renderer"]["resources"])
        for name in ("project.godot", "Main.tscn", "PetResearch.gd"):
            shutil.copyfile(resources / name, project / name)
        shutil.copytree(config["renderer"]["addon"], project / "addons" / "tressfx", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("demos", ".godot", ".git"))
        task = read(root / "task.json")
        subjects = [x["id"] for x in task["spec"]["subjects"]]
        matched = read(root / "reports/matching.json")
        registry = {p["id"]: p for p in read(root / "references/preset-registry.json")["presets"]}
        selections = {s["id"]: s["preset"] for s in matched["subjects"]}
        clips = registry[selections[subjects[0]]]["preview_clips"]
        if any(registry[selections[s]]["preview_clips"] != clips for s in subjects):
            raise ValueError("Selected presets do not share the preview clip names")
        expected_bones = {}
        for subject in subjects:
            profile = read(root / "contracts/subjects" / subject / "skeleton.profile.json")
            expected_bones[subject] = [bone["name"] for bone in profile["bones"]]
        write(project / "subjects.json", subjects)
        write(project / "render_manifest.json", {"subjects": subjects, "clips": clips, "presets": selections,
              "source_motion": [registry[selections[s]]["source_label"] for s in subjects]})
        for item in subjects:
            dest = project / "assets" / item
            dest.mkdir(parents=True, exist_ok=True)
            for source in (root / "exports" / item).iterdir():
                if source.suffix in (".glb", ".tfx", ".tfxbone") and source.name != "character_static.glb":
                    shutil.copyfile(source, dest / source.name)
            shutil.copyfile(root / "outputs" / "textures" / (item + "_uv.png"), dest / "albedo.png")
        package = root / "render_package.zip"
        with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as archive:
            for path in sorted(project.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(project).as_posix())
        write(request_path, {"schema_version": 1, "kind": "godot_tressfx_v1", "task_id": task["id"],
            "request_id": uuid.uuid4().hex, "package": "render_package.zip", "package_sha256": digest(package),
            "subjects": subjects, "clips": clips, "frames": [51,45,45], "expected_bones": expected_bones, "resolution": [1280, 720]})
    submission = root / "render_submission"
    if not (submission / "result.json").is_file():
        return False
    request = read(request_path)
    result = read(submission / "result.json")
    if result.get("request_id") != request["request_id"] or result.get("package_sha256") != request["package_sha256"]:
        raise ValueError("Stale or mismatched rendering result")
    if not result.get("passed") or not verify(submission, result.get("artifacts", [])):
        raise ValueError("Renderer artifacts failed integrity checks")
    report = read(submission / "worker-report.json")
    subjects = report.get("subjects", [])
    if not report.get("passed") or [x["animal"] for x in subjects] != request["subjects"]:
        raise ValueError("Renderer subject/check mismatch")
    if report.get("hair_nodes") != 7 * len(subjects) or any(
        len(x["bones"]) != len(set(x["bones"])) or set(x["bones"]) != set(request["expected_bones"][x["animal"]])
        for x in subjects):
        raise ValueError("Unexpected renderer skeleton or hair count")
    for clip in request["clips"]:
        m = report.get("motion", {}).get(clip, {})
        if min(m.get("changed_bones", [0])) < 1 or m.get("frames", 0) < 40:
            raise ValueError("Bone animation was not observed")
    required = {"worker-report.json", "captures/01_body_rest.png", "captures/02_rig_rest.png", "captures/03_fur_rest.png"}
    required |= {"preview/" + clip.lower() + ".gif" for clip in request["clips"]}
    declared = {a["path"] for a in result["artifacts"]}
    if not required <= declared:
        raise ValueError("Missing render evidence")
    output = root / "render_result"
    output.mkdir(exist_ok=True)
    for a in result["artifacts"]:
        dest = inside(output, a["path"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(inside(submission, a["path"]), dest)
    write(output / "result.json", result)
    return True
