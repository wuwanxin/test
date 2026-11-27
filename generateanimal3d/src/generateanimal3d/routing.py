"""Conservative, explicit preset selection. Never guess a breed or fall back."""
import copy
import math
from pathlib import Path
from .storage import read, write, digest, inside


class RoutingError(RuntimeError):
    def __init__(self, code, message, **details):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.details = details


def classify(detections, minimum=.5, margin=.15):
    """SSDLite scores are detector scores, not calibrated breed probabilities."""
    valid = [d for d in detections if d["label"] in range(16, 26) and math.isfinite(d["score"])]
    valid.sort(key=lambda d: d["score"], reverse=True)
    if not valid or valid[0]["score"] < minimum:
        raise RoutingError("RECOGNITION_UNCERTAIN", "No animal detection above the configured threshold", detections=valid[:5])
    best = valid[0]
    if best["label"] not in (17, 18):
        raise RoutingError("UNSUPPORTED_SPECIES", "Detected animal is not a supported cat or dog", detection=best)
    for other in valid[1:]:
        if other["score"] < minimum:
            continue
        a, b = best["box"], other["box"]
        area = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
        union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area
        overlap = area/max(union, 1e-12)
        if overlap < .5:
            raise RoutingError("AMBIGUOUS_TARGET", "Multiple animal targets; use a photo of one pet")
        if other["label"] != best["label"] and best["score"]-other["score"] < margin:
            raise RoutingError("RECOGNITION_UNCERTAIN", "Overlapping animal category predictions are ambiguous")
    return {**best, "species": "cat" if best["label"] == 17 else "dog", "breed": None}


def candidates(catalog, species, requested=None):
    active = [p for p in catalog["presets"] if p["species"] == species and p.get("status") == "enabled_research"]
    if requested:
        active = [p for p in active if p["id"] == requested]
    if not active:
        raise RoutingError("NO_AVAILABLE_PRESET", "No enabled preset for the recognized category", species=species, requested=requested)
    return active


def choose(catalog, species, metrics, requested=None):
    options = candidates(catalog, species, requested)
    comparisons = []
    for option in options:
        checks = {}
        for key, bounds in option["morphology_ranges"].items():
            value = metrics.get(key)
            checks[key] = value is not None and math.isfinite(value) and bounds[0] <= value <= bounds[1]
        comparisons.append({"preset": option["id"], "checks": checks, "accepted": all(checks.values())})
    matched = [p for p, c in zip(options, comparisons) if c["accepted"]]
    if not matched:
        raise RoutingError("MORPHOLOGY_MISMATCH", "Generated mesh is outside every candidate's configured body ranges", metrics=metrics, comparisons=comparisons)
    if len(matched) != 1:
        raise RoutingError("AMBIGUOUS_PRESET", "More than one preset matches; no automatic tie-break", comparisons=comparisons)
    return matched[0], comparisons


def load_catalog(path):
    catalog = read(path)
    if catalog.get("schema_version") != 1 or catalog.get("fallback") != "error":
        raise ValueError("Preset registry requires schema_version 1 and fallback=error")
    from .contracts import ID
    seen = set()
    for preset in catalog["presets"]:
        if not ID.fullmatch(preset["id"]) or preset["id"] in seen:
            raise ValueError("Invalid/duplicate preset identifier")
        seen.add(preset["id"])
        if preset["species"] not in ("cat", "dog") or preset["adapter"] != "shared_topology_v2":
            raise ValueError("Unsupported preset category/adapter")
        if not preset.get("morphology_ranges"):
            raise ValueError("A preset must declare morphology ranges")
        for key, bounds in preset["morphology_ranges"].items():
            if key not in ("length_height", "width_height") or len(bounds) != 2 or not all(math.isfinite(x) for x in bounds) or not 0 < bounds[0] < bounds[1]:
                raise ValueError("Invalid morphology range")
        clips = preset.get("preview_clips", [])
        import re
        if len(clips) != 3 or len(set(clips)) != 3 or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,47}", clip) for clip in clips):
            raise ValueError("A preset needs three safe, distinct preview clip names")
    return catalog


def freeze_catalog(root, path):
    import shutil
    catalog = copy.deepcopy(load_catalog(path))
    for preset in catalog["presets"]:
        if preset.get("status") != "enabled_research":
            continue
        source = Path(preset["reference_glb"])
        if not source.is_file() or digest(source) != preset["reference_sha256"]:
            raise RoutingError("PRESET_ASSET_INVALID", "Preset source file is missing or changed", preset=preset["id"])
        relative = "references/" + preset["id"] + ".glb"
        shutil.copyfile(source, inside(root, relative))
        preset["reference_glb"] = relative
    write(root / "references/preset-registry.json", catalog)
    return catalog
