"""COCO detector proposes a target; MobileSAM predicts the foreground mask."""
import hashlib
import json
import sys
from pathlib import Path
import math
from _context import B, CONFIG, TASK
import numpy as np
import cv2
import torch
from PIL import Image, ImageOps
from generateanimal3d.storage import read

torch.set_num_threads(8)
sys.path.insert(0, CONFIG["mobile_sam"]["source"])
from mobile_sam import sam_model_registry, SamPredictor

sam = sam_model_registry["vit_t"](checkpoint=CONFIG["mobile_sam"]["checkpoint"]).cuda().eval()
predictor = SamPredictor(sam)
recognized = {s["id"]: s for s in read(B / "reports/recognition.json")["subjects"]}
report = []
for subject in TASK["spec"]["subjects"]:
    path = B / subject["photo"]
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    rgb = np.asarray(image)
    detection = recognized[subject["id"]]
    left, top, right, bottom = detection["box"]
    if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
        raise ValueError("Detected target box outside photo")
    width, height = right - left, bottom - top

    # Segment a local crop, then map the mask back to original-image coordinates.
    # If it touches an artificial crop boundary, retry with more image context.
    for padding in (.08, .40):
        x0 = max(0, math.floor(left - padding * width))
        y0 = max(0, math.floor(top - padding * height))
        x1 = min(image.width, math.ceil(right + padding * width))
        y1 = min(image.height, math.ceil(bottom + padding * height))
        box = np.array([left - x0, top - y0, right - x0, bottom - y0], dtype=np.float32)
        with torch.inference_mode():
            predictor.set_image(rgb[y0:y1, x0:x1])
            masks, scores, _ = predictor.predict(point_coords=None, point_labels=None,
                                                  box=box, multimask_output=False)
        local = masks[0]
        touches_crop = ((x0 > 0 and local[:, 0].any()) or (x1 < image.width and local[:, -1].any())
                        or (y0 > 0 and local[0, :].any()) or (y1 < image.height and local[-1, :].any()))
        if local.any() and not touches_crop:
            break
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[y0:y1, x0:x1] = local
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    removed_pixels = 0
    if count > 2:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        clean = components == largest
        removed_pixels = int(mask.sum() - clean.sum())
        mask = clean
    fraction = float(mask.mean())
    if not .003 < fraction < .95:
        raise RuntimeError(f"INVALID_MASK_AREA: {fraction}")
    cutout = Image.fromarray(np.dstack([rgb, mask.astype(np.uint8) * 255]))
    cutout.save(B / "inputs" / (subject["id"] + "_segmented_full.png"))
    yy, xx = np.where(mask)
    crop_box = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]
    crop = cutout.crop(crop_box)
    side = int(max(crop.size) * 1.16)
    canvas = Image.new("RGBA", (side, side), "white")
    canvas.alpha_composite(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    canvas.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS).save(B / "prepared" / (subject["id"] + ".png"))
    report.append({"animal": subject["id"], "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "foreground_model": "MobileSAM vit_t", "detector": "COCO SSDLite320",
        "detection_score": detection["score"], "prompt": {"box": detection["box"], "positive": [], "negative": []},
        "prompt_source": "automatic_detection_box", "manual_prompt_used": False,
        "inference_crop_xyxy": [x0, y0, x1, y1], "inference_crop_padding": padding,
        "mask_touches_inference_crop": bool(touches_crop),
        "prepared_transform": {"source_crop_xyxy": crop_box, "canvas_side": side,
                               "canvas_offset": [(side - crop.width) // 2, (side - crop.height) // 2],
                               "output_size": [1024, 1024]},
        "mask_score": float(scores[0]), "mask_area_fraction": fraction, "bbox": crop_box,
        "refinement": "Largest connected foreground component", "removed_disconnected_pixels": removed_pixels,
        "manual_mask_painting": False, "pose_redraw": False, "inpainting": False})
(B / "reports/input-preparation.json").write_text(json.dumps(report, indent=2))
print("SEGMENTATION_COMPLETED", json.dumps(report), flush=True)
