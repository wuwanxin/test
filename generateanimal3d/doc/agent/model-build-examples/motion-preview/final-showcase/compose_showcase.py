"""Compose documentation GIFs from measured skeletons and captured engine frames."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps, ImageSequence


BACKGROUND = "#F5F7F9"


def gif(frames, dest, interval=40):
    frames[0].save(dest, save_all=True, append_images=frames[1:], duration=interval,
                   loop=0, disposal=2, optimize=True)
    with Image.open(dest) as animation:
        assert animation.n_frames == len(frames)
        decoded = [frame.convert("RGB") for frame in ImageSequence.Iterator(animation)]
        assert all(ImageChops.difference(decoded[0], decoded[index]).getbbox()
                   for index in (len(decoded) // 3, len(decoded) // 2, len(decoded) - 1))


def motion_evidence(source, dest):
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
    render_w, render_h = 780, 475
    left, top = 20, 4
    width, height = render_w + left * 2, 524
    colors = {"bones": "#2D577B", "front": "#408E84", "rear": "#BE742D"}
    for animal in ("cat", "corgi"):
        folder = source / animal
        info = json.loads((folder / "rig.json").read_text())
        frames = []
        near = set(info["front"]) | set(info["rear"])
        for path, marker in zip(sorted(folder.glob("frame-*.png")), info["points"], strict=True):
            canvas = Image.new("RGBA", (width, height), BACKGROUND)
            layer = Image.open(path).convert("RGBA").resize((render_w, render_h), Image.Resampling.LANCZOS)
            canvas.alpha_composite(layer, dest=(left, top))
            pxy = [(x * render_w + left, y * render_h + top) for x, y in marker]
            draw = ImageDraw.Draw(canvas)
            for index, parent in enumerate(info["parents"]):
                if parent < 0:
                    continue
                selected = index in near
                if selected:
                    draw.line([pxy[parent], pxy[index]], fill="#F6F7FA", width=7)
                draw.line([pxy[parent], pxy[index]], fill=colors["bones"], width=4 if selected else 2)
            for index, (x, y) in enumerate(pxy):
                radius = 4 if index in near else 2.5
                draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                             fill=colors["bones"], outline="#F7F9FB", width=1)
            for x, kind, label in ((66, "bones", "骨架与关节"), (290, "front", "近侧前腿权重"), (539, "rear", "近侧后腿权重")):
                draw.rounded_rectangle((x, 489, x + 29, 497), radius=3, fill=colors[kind])
                draw.text((x + 41, 493), label, font=font, fill="#293F50", anchor="lm")
            frames.append(canvas.convert("RGB"))
        gif(frames, dest / f"{animal}-final-motion-rig.gif")
        frames[3].save(dest / f"{animal}-rig-poster.png")


def godot_final(source, dest):
    timelines = []
    for animal in ("cat", "corgi"):
        paths = sorted((source / animal).glob("frame-*.png"))
        assert len(paths) == (13 if animal == "cat" else 16)
        timelines.append([ImageOps.fit(Image.open(path).convert("RGB"), (504, 307),
                                       Image.Resampling.LANCZOS) for path in paths])
    frames = []
    for index in range(65):
        frame = Image.new("RGB", (1060, 332), "white")
        frame.paste(timelines[0][index % 13], (18, 12))
        frame.paste(timelines[1][index * 64 // 65 % 16], (538, 12))
        frames.append(frame)
    gif(frames, dest / "godot-final-pets.gif")
    frames[3].save(dest / "godot-final-poster.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("rig", "godot"))
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (motion_evidence if args.mode == "rig" else godot_final)(args.source, args.out)
