import copy
import datetime as dt
import os
import shutil
import sys
import uuid
from pathlib import Path
from . import __version__
from . import agent, adapters, rendering, bindings, model_build
from .routing import freeze_catalog, RoutingError
from .contracts import ID, validate_spec
from .storage import canonical, digest, inside, inventory, lock, read, verify, write


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def implementation(stage, task):
    if task["schema_version"] == 3:
        return model_build.implementation(stage)
    package = Path(__file__).parent
    workers = {"recognition": ["recognition.py"], "matching": ["matching.py"], "segmentation": ["segmentation.py"], "reconstruction": ["generate.py"],
        "rigging": ["prepare_rig.py", "gltf_io.py"], "skinning": ["run_template_tokenrig.py"],
        "fur": ["decode_fur.py"], "export": ["export_characters.py", "gltf_io.py", "validate.py"]}
    paths = [package / "adapters.py", package / "workers/_context.py"]
    paths += [package / "workers" / name for name in workers.get(stage, [])]
    paths += [package / "routing.py", package / "bindings.py"]
    if stage == "rendering":
        paths.append(package / "rendering.py")
        resources = Path(task["config"]["renderer"]["resources"])
        paths += [p for p in resources.iterdir() if p.is_file()]
    if stage == "review":
        paths += [package / "agent.py", package / "contracts.py"]
    return canonical({str(p): digest(p) for p in paths})


def create(config_path, spec_path):
    config = read(config_path)
    spec = copy.deepcopy(validate_spec(read(spec_path)))
    job_id = "job-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
    root = Path(config["runs_dir"]).resolve() / job_id
    root.mkdir(parents=True)
    for folder in ("inputs", "prepared", "outputs", "reports", "logs", "contracts", "results", "references", "exports"):
        (root / folder).mkdir()
    for item in spec["subjects"]:
        source = Path(item["photo"]).resolve()
        suffix = source.suffix.lower()
        if suffix not in (".jpg", ".jpeg", ".png", ".webp"):
            raise ValueError("Supported image containers: JPEG, PNG, WebP")
        target = root / "inputs" / (item["id"] + "_original" + suffix)
        shutil.copyfile(source, target)
        item["photo"] = target.relative_to(root).as_posix()
        item["source_sha256"] = digest(target)
    if "model_build" in config:
        model_build.freeze(root, config, spec)
        schema, plan = 3, list(model_build.MODULES.values())
    else:
        freeze_catalog(root, config["preset_registry"])
        schema, plan = 2, agent.plan(spec)
    task = {"schema_version": schema, "id": job_id, "job_dir": str(root), "created_at": now(),
            "version": __version__, "config": config, "spec": spec, "plan": plan,
            "reference_artifacts": inventory(root, [p for p in (root / "references").iterdir() if p.is_file()])}
    write(root / "task.json", task)
    write(root / "state.json", {"id": job_id, "status": "queued", "stages": {}, "events": []})
    return root


def stage_outputs(root, stage):
    patterns = {
        "recognition": ["reports/recognition.json"],
        "matching": ["reports/matching.json"],
        "segmentation": ["prepared/*.png", "inputs/*_segmented_full.png", "reports/input-preparation.json"],
        "reconstruction": ["outputs/meshes/*", "outputs/textures/*", "outputs/hair/*_hair.npz", "reports/generation.json"],
        "rigging": ["bindings/*/contracts/*", "bindings/*/inputs/*", "bindings/*/reports/rig-preparation.json", "contracts/subjects/*/*.json"],
        "skinning": ["bindings/*/results/predicted_weights.npz", "bindings/*/results/model_condition.npz", "bindings/*/reports/tokenrig.json"],
        "fur": ["outputs/hair/*_decoded_strands.npz", "exports/*/*.tfx", "reports/fur.json"],
        "export": ["exports/*/*.glb", "exports/*/*.tfxbone", "exports/*/binding.npz", "bindings/*/results/shared_skin.npz", "bindings/*/reports/export.json", "bindings/*/reports/motion.json", "bindings/*/reports/structural.json", "bindings/*/reports/gltf*.json", "reports/bindings.json"],
        "rendering": ["render_result/**/*"],
        "review": ["reports/review.json", "reports/summary.json", "REPORT.md"],
    }
    return [p for pattern in patterns[stage] for p in root.glob(pattern) if p.is_file()]


def dispatch(stage, root, task):
    if task["schema_version"] == 3:
        return model_build.dispatch(stage, root, task)
    config = task["config"]
    path = root / "task.json"
    if stage == "rendering":
        return rendering.dispatch(root, config)
    if stage == "review":
        agent.review(task, config)
        return True
    if stage in ("rigging", "skinning", "export"):
        entries = []
        for folder, cfg, ids in bindings.contexts(root, task):
            name = {"rigging": "prepare_rig", "skinning": "run_template_tokenrig", "export": "export_characters"}[stage]
            adapters.worker(folder / "task.json", cfg, name, gpu=stage == "skinning")
            if stage == "rigging":
                for subject in ids:
                    dest = root / "contracts/subjects" / subject
                    dest.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(folder / "contracts/skeleton.profile.json", dest / "skeleton.profile.json")
            if stage == "export":
                adapters.worker(folder / "task.json", cfg, "validate")
                entries.append({"preset": cfg["binding_preset"]["id"], "subjects": ids,
                                "export": read(folder / "reports/export.json"), "motion": read(folder / "reports/motion.json")})
        if stage == "export":
            write(root / "reports/bindings.json", {"passed": True, "presets": entries})
        return True
    workers = {
        "recognition": ("recognition", True, False),
        "matching": ("matching", False, False),
        "segmentation": ("segmentation", True, False),
        "reconstruction": ("generate", True, False),
        "rigging": ("prepare_rig", False, False),
        "skinning": ("run_template_tokenrig", True, False),
        "fur": ("decode_fur", False, True),
        "export": ("export_characters", False, False),
    }
    name, gpu, blender = workers[stage]
    adapters.worker(path, config, name, gpu, blender)
    if stage == "export":
        adapters.worker(path, config, "validate", False, False)
    return True


def run(root, only_until=None):
    root = Path(root).resolve()
    with lock(root / ".task.lock"):
        task = read(root / "task.json")
        schema = task.get("schema_version")
        if schema not in (2, 3):
            raise RoutingError("LEGACY_TASK", "Historical Fox task preserved; submit a new task for strict preset matching")
        if Path(task["job_dir"]).resolve() != root:
            raise ValueError("Task belongs to a different directory")
        if any("segmentation_prompt" in item for item in task["spec"]["subjects"]):
            raise ValueError("Submit a new task with photos only. This historical task used manual segmentation prompts.")
        for item in task["spec"]["subjects"]:
            if digest(inside(root, item["photo"])) != item["source_sha256"]:
                raise ValueError("Original input was modified; submit a new task")
        if not verify(root, task["reference_artifacts"]):
            code = "REFERENCE_ASSET_INVALID" if schema == 3 else "PRESET_ASSET_INVALID"
            raise RoutingError(code, "A frozen reference asset was modified")
        stages = tuple(model_build.MODULES) if schema == 3 else agent.STAGES
        if only_until is not None and only_until not in stages:
            raise ValueError(f"{only_until} is outside this task's workflow")
        state = read(root / "state.json")
        state["status"] = "running"
        write(root / "state.json", state)
        task_hash = canonical({"task": task, "version": __version__})
        dependency = task_hash
        evidence = {}
        invalidated = False
        for stage in stages:
            entry = state["stages"].get(stage, {})
            if schema == 3:
                dependency = canonical({"task": task_hash, "inputs": {key: evidence[key]
                                                                    for key in model_build.INPUT_STAGES[stage]}})
            fingerprint = canonical({"stage": stage, "dependency": dependency, "implementation": implementation(stage, task)})
            if not invalidated and entry.get("status") == "completed" and entry.get("fingerprint") == fingerprint and verify(root, entry.get("artifacts", [])):
                print(f"SKIP {stage} (verified)", flush=True)
            else:
                # A committed previous manifest is evidence only when every hash is valid.
                if schema == 3:
                    affected = model_build.descendants(stage)
                else:
                    invalidated = True
                    affected = stages[stages.index(stage) + 1:]
                for later in affected:
                    state["stages"].pop(later, None)
                if stage == "rendering" and entry.get("fingerprint") != fingerprint:
                    for name in ("render_request.json", "render_result", "render_submission", "render_project", "render_package.zip"):
                        p = root / name
                        if p.is_dir():
                            shutil.rmtree(p)
                        elif p.exists():
                            p.unlink()
                entry = {"status": "running", "attempts": 0, "fingerprint": fingerprint, "started_at": now()}
                if schema == 3:
                    entry["module"] = model_build.MODULES[stage]
                state["stages"][stage] = entry
                while True:
                    entry["attempts"] += 1
                    entry["status"] = "running"
                    write(root / "state.json", state)
                    print(f"START {stage} attempt={entry['attempts']}", flush=True)
                    try:
                        completed = dispatch(stage, root, task)
                        if not completed:
                            entry["status"] = "waiting_worker"
                            state["status"] = "waiting_worker"
                            write(root / "state.json", state)
                            print("WAITING Godot rendering worker", flush=True)
                            return state
                        paths = model_build.outputs(root, stage, task) if schema == 3 else stage_outputs(root, stage)
                        if not paths:
                            raise RuntimeError("Stage produced no artifacts")
                        entry.update(status="completed", completed_at=now(), artifacts=inventory(root, paths))
                        entry.pop("error", None)
                        break
                    except Exception as exc:
                        entry["error"] = f"{type(exc).__name__}: {exc}"
                        entry["error_code"] = getattr(exc, "code", None)
                        if isinstance(exc, RoutingError):
                            write(root / "reports/routing-error.json", {"stage": stage, "code": exc.code, "message": str(exc), "details": exc.details})
                        action = {"action":"stop_for_review","stage":stage,"reason":str(exc)} if isinstance(exc, RoutingError) else agent.repair(stage, entry["attempts"], entry["error"])
                        state["events"].append({"time": now(), **action})
                        if action["action"] == "retry_same_stage":
                            continue
                        entry["status"] = "failed"
                        state["status"] = "failed"
                        write(root / "state.json", state)
                        raise
            dependency = canonical({"fingerprint": fingerprint, "artifacts": entry["artifacts"]})
            evidence[stage] = dependency
            write(root / "state.json", state)
            if stage == only_until:
                state["status"] = "checkpoint"
                write(root / "state.json", state)
                return state
        state["status"] = "completed" if schema == 3 else "completed_with_findings"
        state["completed_at"] = now()
        write(root / "state.json", state)
        return state
