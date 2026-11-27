"""Bounded policy: transport failures may retry; visual defects never rewrite assets silently."""
import base64
import json
import os
import urllib.request
from pathlib import Path
from .contracts import validate_visual_review
from .storage import read, write

STAGES = ("recognition", "segmentation", "reconstruction", "matching", "rigging", "skinning", "fur", "export", "rendering", "review")


def plan(spec):
    return {"route": "recognized_species_and_mesh_ranges", "profile": "selected_by_matching_stage",
            "stages": list(STAGES), "motion": "Selected donor preset clips",
            "reason": "Independent cat/dog recognition, explicit geometry gates and per-preset binding; no fallback.",
            "unknown_policy": "error", "breed_recognition": False,
            "skeleton_conditioned_generation": False, "maximum_automatic_retries_per_stage": 1,
            "quality_requires_review": True}


def repair(stage, attempts, message):
    if attempts < 2 and ("No eligible GPU" in message or "timed out" in message):
        return {"action": "retry_same_stage", "reason": "Transient resource/worker failure", "stage": stage}
    return {"action": "stop_for_review", "reason": message[:1000], "stage": stage}


def vision_review(task, config):
    provider = config.get("vision", {})
    if not provider.get("endpoint"):
        return {"provider": "none", "verdict": "needs_review", "findings": [],
                "reason": "No visual model configured; structural checks cannot establish identity, fur quality or natural motion."}
    content = [{"type": "text", "text": "Review these real pet photos and generated 3D previews, in their labelled order. Compare identity, anatomy, skin deformation and fur. Do not infer animation quality from stills. Return ONLY JSON with verdict (needs_review|has_issues|acceptable) and findings array, each {subject,area(identity|anatomy|skin|fur|motion|unknown),severity(info|warning|error),description}. No commands or repair instructions."}]
    for item in task["spec"]["subjects"]:
        content.append({"type": "text", "text": "Original subject " + item["id"]})
        path = Path(task["job_dir"]) / item["photo"]
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()}})
    for name in ("01_body_rest.png", "02_rig_rest.png", "03_fur_rest.png", "Walk_000.png", "Walk_003.png", "Walk_006.png", "Walk_009.png"):
        path = Path(task["job_dir"]) / "render_result" / "captures" / name
        content.extend([{"type": "text", "text": "Generated preview " + name}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()}}])
    body = {"model": provider["model"], "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 2000}
    headers = {"Content-Type": "application/json"}
    token = os.environ.get(provider.get("api_key_env", "GANIMAL_VISION_API_KEY"))
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(provider["endpoint"], data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=120) as response:
        raw = json.load(response)
    text = raw["choices"][0]["message"]["content"]
    write(Path(task["job_dir"]) / "reports" / "vision-raw.json", {"model": provider["model"], "content": text})
    value = validate_visual_review(json.loads(text), [x["id"] for x in task["spec"]["subjects"]])
    return {"provider": provider["model"], **value}


def review(task, config):
    root = Path(task["job_dir"])
    structural = read(root / "render_result" / "worker-report.json")
    try:
        visual = vision_review(task, config)
    except Exception as exc:
        visual = {"provider": config.get("vision", {}).get("model", "none"), "verdict": "needs_review",
                  "findings": [], "reason": f"Visual reviewer unavailable or invalid response: {type(exc).__name__}"}
    result = {"structural_checks_passed": structural["passed"], "visual_review": visual,
              "quality_approved_for_delivery": False,
              "limitations": ["Research weights (AnimalLift CC BY-NC 2.0)", "Identity fidelity is not guaranteed",
                  "Preset motion transfer is a research test, not natural gait validation",
                  "Wind, hair collision, LOD and vehicle performance are not validated"],
              "next_action": "Human inspection of identity, joint alignment, paw contact and fur quality"}
    result["selection"] = read(root / "reports/matching.json")["subjects"]
    result["recognition"] = read(root / "reports/recognition.json")
    result["fallback_used"] = False
    write(root / "reports" / "review.json", result)
    lines = ["# 生成与检查报告", "", f"任务：{task['id']}", "", "结构检查通过；外观质量仍需审阅。", "",
             f"视觉审阅：{visual['verdict']}（{visual['provider']}）", "", "## 产物", "",
             "- exports/<角色>/character_static.glb：网格、贴图、骨架和蒙皮，无动作",
             "- exports/<角色>/character.glb：含现成预设动作的检查版",
             "- exports/<角色>/*.tfx / *.tfxbone：模型毛束与骨骼绑定，需 TressFX 适配器",
             "- render_result/preview/*.gif：实际骨架驱动的 Godot 捕获", "", "## 限制", ""]
    lines.extend("- " + x for x in result["limitations"])
    recognized = {s["id"]: s for s in result["recognition"]["subjects"]}
    lines.extend(["", "## 预设选择", "", "| 角色 | 识别类别 | 检测分数 | 所选预设 |", "|---|---|---|---|"])
    for selection in result["selection"]:
        subject = recognized[selection["id"]]
        lines.append(f"| {selection['id']} | {subject['species']} | {subject['score']:.3f} | {selection['preset']} |")
    lines.extend(["", "未使用后备骨架。检测器不识别品种；网格体型检查仅使用整体长高比、宽高比研究阈值。"])
    if visual.get("reason"):
        lines.extend(["", visual["reason"]])
    write(root / "reports" / "summary.json", result)
    (root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
