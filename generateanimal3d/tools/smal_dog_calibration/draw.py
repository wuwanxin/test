"""Orthographic mesh and joint views for comparing the same asset and camera."""

import numpy as np
from PIL import Image, ImageDraw


VIEWS = {
    "left": np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    "right": np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]),
    "front": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]),
    "three_quarter": np.array([[.91, 0, -.42], [0, 1, 0], [.42, 0, .91]]),
    "sit_oblique": np.array([[.55, 0, -.835], [0, 1, 0], [.835, 0, .55]]),
}
FOREGROUND = {
    "left": set(range(11, 15)) | set(range(21, 25)),
    "right": set(range(7, 11)) | set(range(17, 21)),
    "front": set(range(7, 15)),
}
CENTRAL = set(range(7)) | {15, 16} | set(range(25, 33))


def draw_view(vertices, faces, rest, view, size, joints=None, parents=None,
              baseline=None, title=None, labels=False):
    matrix = VIEWS[view]
    rest_view = rest @ matrix.T
    midpoint = (rest_view.min(axis=0) + rest_view.max(axis=0)) / 2
    span = np.ptp(rest_view, axis=0)
    width, height = size
    scale = min((width - 70) / span[0], (height - 65) / span[1])

    def project(points):
        coords = (points @ matrix.T - midpoint) * scale
        coords[:, 0] += width / 2
        coords[:, 1] = height / 2 - coords[:, 1] + 7
        return coords

    canvas = Image.new("RGB", size, "#fafaf8")
    pen = ImageDraw.Draw(canvas)
    projected = project(vertices)
    depth = projected[:, 2][faces].mean(axis=1)
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
    light = np.abs(normals @ np.array([.27, .51, .817]))
    palette = np.clip(np.array([215, 207, 194]) * (.6 + .42 * light[:, None]), 0, 255).astype(int)
    screen_tris = projected[:, :2][faces].astype(int)
    for i in np.argsort(depth):
        pen.polygon([tuple(p) for p in screen_tris[i]], fill=tuple(palette[i]))

    if joints is not None:
        visible = CENTRAL | FOREGROUND.get(view, set(range(len(joints))))
        points = project(joints)[:, :2]
        for i, parent in enumerate(parents):
            if i in visible and parent >= 0:
                pen.line([tuple(points[parent]), tuple(points[i])], fill="#095c6c", width=2)
        for i in visible:
            x, y = points[i]
            pen.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#278c9c")
            if labels and i in FOREGROUND.get(view, ()):
                pen.text((x + 4, y - 12), str(i), fill="#113541")
        if baseline is not None:
            for i, (x, y) in enumerate(project(baseline)[:, :2]):
                if i in visible and np.linalg.norm(joints[i] - baseline[i]) > 1e-6:
                    pen.line([(x, y), tuple(points[i])], fill="#b44925", width=2)
                    pen.ellipse((x - 4, y - 4, x + 4, y + 4), outline="#b44925", width=2)
    if title:
        pen.text((12, 9), title, fill="#223b43")
    return canvas
