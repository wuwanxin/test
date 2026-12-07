import argparse
import json
import sys
from pathlib import Path
from . import agent, model_build, workflow
from .storage import read


def doctor(config):
    if "model_build" in config:
        paths = model_build.dependencies(config)
        return {"passed": all(Path(path).exists() for path in paths.values()),
                "workflow": model_build.MODULES,
                "dependencies": {name: {"path": path, "exists": Path(path).exists()} for name, path in paths.items()}}
    paths = {"animal_python": config["animallift"]["python"], "animal_source": config["animallift"]["source"],
             "animal_checkpoint": config["animallift"]["checkpoint"], "animal_vae": config["animallift"]["vae"],
             "sam_source": config["mobile_sam"]["source"], "sam_checkpoint": config["mobile_sam"]["checkpoint"],
             "detector": config["mobile_sam"]["detector_checkpoint"], "tokenrig_python": config["tokenrig"]["python"],
             "tokenrig_source": config["tokenrig"]["source"], "blender": config["blender"],
             "preset_registry": config["preset_registry"], "renderer_resources": config["renderer"]["resources"],
             "tressfx_addon": config["renderer"]["addon"], "tressfx_exporter": config["tressfx_exporter"],
             "gltf_validator_script": config["gltf_validator_script"], "gltf_validator_module": config["gltf_validator_module"]}
    from .routing import load_catalog
    catalog = load_catalog(config["preset_registry"])
    for preset in catalog["presets"]:
        if preset.get("status") == "enabled_research":
            paths["preset_" + preset["id"]] = preset["reference_glb"]
    return {"passed": all(Path(p).exists() for p in paths.values()), "unknown_policy": "error; no fallback", "breed_recognition": False,
            "dependencies": {name: {"path": p, "exists": Path(p).exists()} for name, p in paths.items()},
            "rendering": "external Godot worker", "vision": "configured" if config.get("vision", {}).get("endpoint") else "needs human review"}


def main():
    parser = argparse.ArgumentParser(prog="generateanimal3d")
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("doctor"); d.add_argument("--config", required=True)
    s = sub.add_parser("submit"); s.add_argument("--config", required=True); s.add_argument("--spec", required=True); s.add_argument("--run", action="store_true")
    r = sub.add_parser("resume"); r.add_argument("job"); r.add_argument("--until", choices=tuple(dict.fromkeys((*agent.STAGES, *model_build.MODULES))))
    st = sub.add_parser("status"); st.add_argument("job")
    args = parser.parse_args()
    try:
        if args.command == "doctor":
            result = doctor(read(args.config))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["passed"] else 1
        if args.command == "submit":
            root = workflow.create(args.config, args.spec)
            print(str(root), flush=True)
            if args.run:
                result = workflow.run(root)
                print(json.dumps({"id": result["id"], "status": result["status"]}, ensure_ascii=False))
        elif args.command == "resume":
            result = workflow.run(args.job, args.until)
            print(json.dumps({"id": result["id"], "status": result["status"]}, ensure_ascii=False))
        else:
            state = read(Path(args.job) / "state.json")
            print(json.dumps({"id": state["id"], "status": state["status"], "stages": {
                k: {f: v.get(f) for f in ("module", "status", "attempts", "error", "error_code") if f in v} for k, v in state["stages"].items()}}, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
