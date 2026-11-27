"""Summarize actual Godot captures; no image synthesis or retouching."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "demo-4.0-model-create/quadruped-pet/omni-validation/.deps"))
from PIL import Image, ImageDraw, ImageFont

study = ROOT / "acceptance/old-assets-fox-20261127"
captures = study / "captures"
runtime = json.loads((captures / "runtime.json").read_text(encoding="utf-8"))
assert runtime["passed"] and not runtime["generation_rerun"] and not runtime["fur"]
assert "ERROR:" not in (study / "render.log").read_text(encoding="utf-8")
subjects = ["control_cat", "our_biped_dog"]
labels = ["旧图中的作者示例猫", "旧图中的双足狗参考图所生成的四足狗"]
font_path = "C:/Windows/Fonts/msyh.ttc"
title = ImageFont.truetype(font_path, 32)
normal = ImageFont.truetype(font_path, 24)
small = ImageFont.truetype(font_path, 20)


def sheet(view="threequarter", clip="Walk", frame=3):
    canvas = Image.new("RGB", (1560, 1300), "#f3f5f7")
    draw = ImageDraw.Draw(canvas)
    draw.text((22, 15), "同一份旧网格：Fox 骨架绑定与动画对照", font=title, fill="#172b4d")
    draw.text((22, 62), "未重新生成；相同贴图、相机和灯光；关闭毛发；右列使用现成 Fox 动作", font=small, fill="#344563")
    headers = ["A 未绑定骨架", "B 已绑定，恢复初始姿态", f"C 播放 {clip}，t={frame/15:.2f}s"]
    for col, label in enumerate(headers):
        draw.text((col * 520 + 16, 102), label, font=normal, fill="#172b4d")
    for row, name in enumerate(subjects):
        top = 147 + row * 550
        paths = [captures / f"{name}_{view}_rest_{i}.png" for i in (0, 1)]
        paths.append(captures / f"{name}_{clip}_{frame:03d}.png")
        for col, path in enumerate(paths):
            with Image.open(path) as image:
                canvas.paste(image.convert("RGB"), (col * 520 + 4, top))
        draw.text((20, top + 516), labels[row], font=small, fill="#344563")
    draw.text((20, 1270), "原网格与导出网格顶点一致；静态绑定差异与动态变形分别检查。", font=small, fill="#344563")
    return canvas


metrics = {"passed": True, "generation_rerun": False, "fur": False, "rest_comparisons": [], "motion": []}
for name in subjects:
    for view in ("threequarter", "front", "side"):
        paths = [captures / f"{name}_{view}_rest_{i}.png" for i in (0, 1, 2)]
        images = [np.asarray(Image.open(p).convert("RGB")).astype(np.int16) for p in paths]
        difference = np.abs(images[0] - images[1])
        metrics["rest_comparisons"].append({"subject": name, "view": view,
            "max_rgb_difference_0_255": int(difference.max()), "mean_absolute_rgb_difference": float(difference.mean()),
            "pixels_differing_by_more_than_2": int(np.any(difference > 2, axis=2).sum()),
            "total_pixels": int(difference.shape[0] * difference.shape[1])})
for clip in ("Survey", "Walk", "Run"):
    samples = [s for s in runtime["snapshots"] if s["clip"] == clip]
    assert len(samples) == 45
    changed = []
    for row, name in enumerate(subjects):
        assert len(list(captures.glob(f"{name}_{clip}_*.png"))) == 45
        first = samples[0]["poses"][row]
        changed.append(sum(any(s["poses"][row][i] != pose for s in samples[1:]) for i, pose in enumerate(first)))
    assert min(changed) > 0
    metrics["motion"].append({"clip": clip, "frames": 45, "changed_bones_cat_dog": changed})
    frames = [sheet(clip=clip, frame=i).resize((1170, 975), Image.Resampling.LANCZOS).quantize(colors=128, dither=Image.Dither.NONE) for i in range(45)]
    durations = [60 if i % 3 == 0 else 70 for i in range(45)]
    frames[0].save(study / f"{clip.lower()}_comparison.gif", save_all=True, append_images=frames[1:], duration=durations, loop=0, disposal=2)
sheet().save(study / "comparison.png")
# A/B-only multi-view contact sheet, independent of animation.
canvas = Image.new("RGB", (1560, 1190), "#f3f5f7")
draw = ImageDraw.Draw(canvas)
draw.text((20, 12), "绑定初始姿态核对：每格左侧未绑定，右侧已绑定", font=title, fill="#172b4d")
for col, view in enumerate(("threequarter", "front", "side")):
    draw.text((col * 520 + 20, 65), {"threequarter":"四分之三视角", "front":"正面", "side":"侧面"}[view], font=normal, fill="#172b4d")
    for row, name in enumerate(subjects):
        for side in (0, 1):
            with Image.open(captures / f"{name}_{view}_rest_{side}.png") as im:
                canvas.paste(im.convert("RGB").resize((256, 256)), (col * 520 + side * 256, 130 + row * 470))
        draw.text((col * 520 + 8, 400 + row * 470), "未绑定                  已绑定初始姿态", font=small, fill="#344563")
canvas.crop((0, 0, 1560, 960)).save(study / "rest_multiview.png")
(study / "comparison-metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps(metrics, indent=2))
