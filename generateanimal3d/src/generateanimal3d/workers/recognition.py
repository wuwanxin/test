"""Independent image-category recognition. Never infer a breed from its rig name."""
from _context import B, CONFIG, TASK
import torch
from PIL import Image, ImageOps
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.transforms.functional import to_tensor
from generateanimal3d.routing import classify, candidates, RoutingError
from generateanimal3d.storage import read, write

torch.set_num_threads(8)
standard = TASK["schema_version"] == 3
catalog = CONFIG["model_build"] if standard else read(B / "references/preset-registry.json")
model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
model.load_state_dict(torch.load(CONFIG["mobile_sam"]["detector_checkpoint"], map_location="cpu", weights_only=True))
model = model.cuda().eval()


def detect(image, region, exclude_clipped=False):
    x0, y0, x1, y1 = region
    width, height = x1 - x0, y1 - y0
    with torch.inference_mode():
        predicted = model([to_tensor(image.crop(region)).cuda()])[0]
    detections = []
    for label, score, box in zip(predicted["labels"].tolist(), predicted["scores"].tolist(), predicted["boxes"].tolist()):
        left, top, right, bottom = box
        if score <= .05 or right <= left or bottom <= top:
            continue
        # Treat boxes at artificial crop boundaries as partial targets.
        if exclude_clipped and (left <= width * .01 or top <= height * .01
                                or right >= width * .99 or bottom >= height * .99):
            continue
        detections.append({"label": label, "score": score, "box": [left + x0, top + y0, right + x0, bottom + y0]})
    return detections


def recognize(image, minimum, margin):
    width, height = image.size
    full = (0, 0, width, height)
    detections = detect(image, full)
    checks = [{"view": "full_image", "region": full,
               "animal_detections": [d for d in detections if 16 <= d["label"] <= 25][:5]}]
    # A confident decision or ambiguity in the full image is authoritative.
    if any(16 <= d["label"] <= 25 and d["score"] >= minimum for d in detections):
        return classify(detections, minimum, margin), full, checks

    dx, dy = round(width * .075), round(height * .075)
    region = (dx, dy, width - dx, height - dy)
    zoomed = detect(image, region, exclude_clipped=True) if region != full else []
    checks.append({"view": "automatic_center_crop_85_percent", "region": region,
                   "animal_detections": [d for d in zoomed if 16 <= d["label"] <= 25][:5]})
    try:
        recognized = classify(zoomed, minimum, margin)
    except RoutingError as exc:
        raise RoutingError(exc.code, "Automatic target detection could not select a supported pet",
                           detection_attempts=checks, **exc.details) from exc
    return recognized, region, checks


subjects = []
try:
    for subject in TASK["spec"]["subjects"]:
        with Image.open(B / subject["photo"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        recognized, region, attempts = recognize(image, catalog["classification"]["minimum_score"],
                                                  catalog["classification"]["minimum_margin"])
        declared = subject.get("species", "auto")
        if declared != "auto" and declared != recognized["species"]:
            raise RoutingError("SPECIES_MISMATCH", "Declared category conflicts with model recognition", subject=subject["id"], declared=declared, recognized=recognized)
        entry = {"id": subject["id"], **recognized, "recognition_roi": region,
                 "detection_attempts": attempts, "manual_prompt_used": False, "breed_recognized": False}
        if not standard:
            available = candidates(catalog, recognized["species"], subject.get("preset"))
            entry["candidate_presets"] = [p["id"] for p in available]
        subjects.append(entry)
    write(B / "reports/recognition.json", {"passed": True, "model": "torchvision SSDLite320 COCO", "subjects": subjects})
except RoutingError as exc:
    write(B / "reports/recognition-failure.json", {"code": exc.code, "message": str(exc), "details": exc.details, "completed_subjects": subjects})
    raise
