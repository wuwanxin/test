"""Lay out stage renders and measured skin guides in a five-column contact sheet."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


CASES = [
    ("white", "白猫"),
    ("longhair", "长毛条纹猫"),
    ("blackwhite", "黑白猫"),
    ("dachshund", "腊肠犬"),
    ("corgi", "柯基"),
]
HEADERS = ("输入照片", "照片预处理", "模型生成（素模）", "精修（素模）", "骨架与蒙皮 ＋ 毛发位置")
WIDTHS = [266, 262, 320, 320, 630]
MARGIN = 44
GAP = 18
ROW = 216
CORGIR = 426
INK = "#162432"
MUTED = "#616F7C"
RULE = "#DEE5EC"


def font(size, bold=False):
    return ImageFont.truetype(f"C:/Windows/Fonts/msyh{'bd' if bold else ''}.ttc", size)


def render_tile(path, size):
    overlay = ImageOps.fit(Image.open(path).convert("RGBA"), size, Image.Resampling.LANCZOS)
    return Image.alpha_composite(Image.new("RGBA", size, "white"), overlay).convert("RGB")


def place_photo(canvas, path, rect):
    left, top, width, height = rect
    photo = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    photo = ImageOps.contain(photo, (width, height), Image.Resampling.LANCZOS)
    canvas.paste(photo, (left + (width - photo.width) // 2, top + (height - photo.height) // 2))


def rig_tile(folder, variant, size):
    rig = render_tile(folder / f"rig-{variant}.png", size).convert("RGBA")
    details = json.loads((folder / f"rig-{variant}.json").read_text())
    source_width, source_height = Image.open(folder / f"rig-{variant}.png").size
    scale = max(size[0] / source_width, size[1] / source_height)
    offset_x = (size[0] - source_width * scale) / 2
    offset_y = (size[1] - source_height * scale) / 2
    points = [(x * source_width * scale + offset_x, y * source_height * scale + offset_y)
              for x, y in details["points"]]
    overlay = Image.new("RGBA", rig.size)
    draw = ImageDraw.Draw(overlay)
    for child, parent in enumerate(details["parents"]):
        if parent < 0:
            continue
        highlight = child in details["near"]
        draw.line((points[parent], points[child]),
                  fill=(121, 51, 13, 235) if highlight else (29, 62, 93, 177), width=4 if highlight else 2)
    for index, (x, y) in enumerate(points):
        radius = 2.8 if index in details["near"] else 1.9
        draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                     fill="#713a16" if index in details["near"] else "#234768", outline="#E5EDF1", width=1)
    return Image.alpha_composite(rig, overlay).convert("RGB")


def compose(source, output):
    width = sum(WIDTHS) + 4 * GAP + 2 * MARGIN
    header_rule = 102
    footer_top = header_rule + ROW * 4 + CORGIR
    canvas = Image.new("RGB", (width, footer_top + 85), "white")
    draw = ImageDraw.Draw(canvas)
    left = [MARGIN + sum(WIDTHS[:index]) + index * GAP for index in range(len(WIDTHS))]
    centers = [x + w / 2 for x, w in zip(left, WIDTHS)]

    for title, center in zip(HEADERS, centers):
        draw.text((center, 40), title, font=font(30, True), fill=INK, anchor="mm")
    panel_w, panel_h = 307, 184
    panels_x = [left[-1], left[-1] + WIDTHS[-1] - panel_w]
    for label, x in zip(("关节与权重", "毛束位置"), panels_x):
        draw.text((x + panel_w / 2, 75), label, font=font(22), fill=MUTED, anchor="mm")
    draw.line((MARGIN, header_rule, width - MARGIN, header_rule), fill="#9EAEBE", width=2)

    for index, (key, name) in enumerate(CASES):
        folder = source / key
        top = header_rule + index * ROW
        is_corgi = key == "corgi"
        height = CORGIR if is_corgi else ROW
        center_y = top + height // 2
        photo_top = center_y - 73
        draw.text((centers[0], photo_top - 20), name, font=font(24, True), fill=INK, anchor="mm")
        place_photo(canvas, folder / "original.jpg", (left[0], photo_top, WIDTHS[0], 157))
        place_photo(canvas, folder / "prepared.png", (left[1], center_y - 98, WIDTHS[1], 196))
        for stage, column in (("generated", 2), ("refined", 3)):
            x, y = left[column], center_y - 96
            if stage == "refined" and not is_corgi:
                draw.text((centers[column], center_y - 13), "—", font=font(31), fill="#748391", anchor="mm")
                draw.text((centers[column], center_y + 23), "不适用", font=font(22), fill=MUTED, anchor="mm")
                continue
            canvas.paste(render_tile(folder / f"{stage}.png", (WIDTHS[column], 192)), (x, y))
        variants = (("baseline", "未精修", top + 29), ("final", "精修", top + 231)) if is_corgi else (
            ("final", None, center_y - panel_h // 2),)
        for variant, label, y in variants:
            if label:
                draw.text((centers[-1], y - 13), label, font=font(19, True), fill=INK, anchor="mm")
            canvas.paste(rig_tile(folder, variant, (panel_w, panel_h)), (panels_x[0], y))
            canvas.paste(render_tile(folder / f"fur-{variant}.png", (panel_w, panel_h)), (panels_x[1], y))
        draw.line((MARGIN, top + height, width - MARGIN, top + height), fill=RULE, width=2)

    legend_y = footer_top + 38
    for x, color, label in (
        (MARGIN, "#234768", "骨架关节与连线"),
        (MARGIN + 328, "#C06D3E", "近侧后腿的蒙皮影响"),
        (MARGIN + 729, "#19727C", "导出毛束的抽样曲线"),
    ):
        draw.rounded_rectangle((x, legend_y - 6, x + 32, legend_y + 6), radius=3, fill=color)
        draw.text((x + 42, legend_y), label, font=font(22), fill=MUTED, anchor="lm")
    canvas.save(output, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compose(args.source, args.output)
