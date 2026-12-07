"""Build a matched photo row and an animated model row for the document."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageSequence, ImageChops


SUBJECTS = ("cat", "corgi")
LABELS = ("长毛条纹猫", "柯基")
WIDTH, MARGIN, GAP = 1060, 20, 24
PANEL = (WIDTH - 2 * MARGIN - GAP) // 2
BACKDROP = "#F3F6F8"


def paste_centered(canvas, image, x, y, width, height):
    image = ImageOps.contain(image, (width, height), Image.Resampling.LANCZOS)
    point = (x + (width - image.width) // 2, y + (height - image.height) // 2)
    if image.mode == "RGBA":
        canvas.paste(image, point, image)
    else:
        canvas.paste(image, point)


def compose(source, out):
    font = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 27)
    photos = Image.new("RGB", (WIDTH, 374), "white")
    draw = ImageDraw.Draw(photos)
    for index, (name, label) in enumerate(zip(SUBJECTS, LABELS)):
        x = MARGIN + index * (PANEL + GAP)
        draw.text((x + PANEL // 2, 28), label, font=font, fill="#1C2B3A", anchor="mm")
        draw.rounded_rectangle((x, 55, x + PANEL, 363), radius=10, fill=BACKDROP)
        with Image.open(source / name / "original.jpg") as image:
            paste_centered(photos, ImageOps.exif_transpose(image).convert("RGB"), x + 12, 66, PANEL - 24, 286)
    photos.save(out / "pet-original-photos.png", optimize=True)

    clips = []
    for name in SUBJECTS:
        paths = sorted((source / name).glob("frame-*.png"))
        assert len(paths) >= 15
        clips.append([Image.open(path).convert("RGBA") for path in paths])

    frames = []
    for index in range(24):
        frame = Image.new("RGB", (WIDTH, 332), "white")
        for panel, clip in enumerate(clips):
            x = MARGIN + panel * (PANEL + GAP)
            ImageDraw.Draw(frame).rounded_rectangle((x, 4, x + PANEL, 324), radius=10, fill=BACKDROP)
            paste_centered(frame, clip[index * len(clip) // 24], x + 2, 4, PANEL - 4, 320)
        frames.append(frame)
    destination = out / "pet-model-motion.gif"
    frames[0].save(destination, save_all=True, append_images=frames[1:], duration=60, loop=0,
                   disposal=2, optimize=True)
    with Image.open(destination) as image:
        assert image.is_animated and image.n_frames >= 20
        for panel in range(2):
            x = MARGIN + panel * (PANEL + GAP)
            crops = [frame.convert("RGB").crop((x, 4, x + PANEL, 324)) for frame in ImageSequence.Iterator(image)]
            assert sum(ImageChops.difference(crops[0], other).getbbox() is not None for other in crops) >= 10


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compose(args.source, args.output)
