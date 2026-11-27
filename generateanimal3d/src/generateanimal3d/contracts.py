import re
from pathlib import Path

ID = re.compile(r"^[a-z][a-z0-9_-]{0,47}$")


def validate_spec(value):
    if value.get("schema_version") != 1:
        raise ValueError("schema_version must be 1")
    subjects = value.get("subjects", [])
    if not 1 <= len(subjects) <= 2:
        raise ValueError("This version supports one or two subjects per task")
    seen = set()
    for item in subjects:
        if not ID.fullmatch(item.get("id", "")) or item["id"] in seen:
            raise ValueError("Subject IDs must be unique lowercase safe identifiers")
        seen.add(item["id"])
        if item.get("species", "auto") not in ("auto", "cat", "dog"):
            raise ValueError("Supported species: auto, cat, dog")
        if item.get("preset") is not None and not ID.fullmatch(item["preset"]):
            raise ValueError("Invalid preset identifier")
        if not Path(item.get("photo", "")).is_file():
            raise ValueError(f"Photo missing for {item['id']}")
        if "segmentation_prompt" in item:
            raise ValueError("Remove segmentation_prompt. Target detection and segmentation use the photo automatically.")
    if value.get("profile", "auto") != "auto":
        raise ValueError("Use profile=auto; legacy Fox selection is not supported in new tasks")
    return value


def validate_visual_review(value, subject_ids):
    if set(value) != {"verdict", "findings"} or value["verdict"] not in ("needs_review", "has_issues", "acceptable"):
        raise ValueError("Invalid vision review schema")
    if not isinstance(value["findings"], list) or len(value["findings"]) > 30:
        raise ValueError("Invalid findings")
    for item in value["findings"]:
        if set(item) != {"subject", "area", "severity", "description"}:
            raise ValueError("Invalid finding fields")
        if item["subject"] not in subject_ids or item["area"] not in ("identity", "anatomy", "skin", "fur", "motion", "unknown"):
            raise ValueError("Invalid finding target")
        if item["severity"] not in ("info", "warning", "error") or not isinstance(item["description"], str) or len(item["description"]) > 2000:
            raise ValueError("Invalid finding severity/description")
    return value
