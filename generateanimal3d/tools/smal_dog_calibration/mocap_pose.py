"""Find a seated raised-paw frame in the published AI4Animation BVH recordings."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation


def load_bvh(payload):
    header, frames = payload.decode("ascii").split("MOTION", 1)
    root_header, time, frame_data = frames.strip().split("\n", 2)
    frame_count = int(root_header.split(":")[1])
    frame_time = float(time.split(":")[1])
    channel_count = 0
    names, parents, offsets, channels, stack = [], [], [], [], []
    for line in header.splitlines():
        parts = line.split()
        if not parts:
            continue
        token = parts[0]
        if token in ("ROOT", "JOINT", "End"):
            parent = stack[-1] if stack else -1
            names.append(parts[1] if token != "End" else names[parent] + "End")
            parents.append(parent)
            offsets.append(None)
            channels.append([])
            stack.append(len(names) - 1)
        elif token == "OFFSET":
            offsets[stack[-1]] = np.array(parts[1:], dtype=float)
        elif token == "CHANNELS":
            count = int(parts[1])
            channels[stack[-1]] = list(zip(parts[2:], range(channel_count, channel_count + count)))
            channel_count += count
        elif token == "}":
            stack.pop()

    values = np.fromstring(frame_data, sep=" ").reshape(frame_count, channel_count)
    points = np.empty((frame_count, len(names), 3))
    rotations = np.empty((frame_count, len(names), 3, 3))
    for i, parent in enumerate(parents):
        locations = np.broadcast_to(offsets[i], (frame_count, 3)).copy()
        angle_channels = [(kind[0], index) for kind, index in channels[i] if kind.endswith("rotation")]
        for kind, index in channels[i]:
            if kind.endswith("position"):
                locations[:, "XYZ".index(kind[0])] += values[:, index]
        matrices = (
            Rotation.from_euler("".join(a for a, _ in angle_channels),
                                values[:, [j for _, j in angle_channels]], degrees=True).as_matrix()
            if angle_channels else np.broadcast_to(np.eye(3), (frame_count, 3, 3))
        )
        if parent < 0:
            points[:, i], rotations[:, i] = locations, matrices
        else:
            points[:, i] = points[:, parent] + np.einsum("fij,fj->fi", rotations[:, parent], locations)
            rotations[:, i] = rotations[:, parent] @ matrices
    return dict(zip(names, points.transpose(1, 0, 2))), frame_time


def scores(points):
    hips = points["Hips"]
    shoulders = .5 * (points["LeftArm"] + points["RightArm"])
    height = {name: points[name][:, 1] for name in
              ("LeftHandEnd", "RightHandEnd", "LeftFootEnd", "RightFootEnd")}
    front_min = np.minimum(height["LeftHandEnd"], height["RightHandEnd"])
    hind_min = np.minimum(height["LeftFootEnd"], height["RightFootEnd"])
    floor = np.minimum(front_min, hind_min)
    raised = abs(height["LeftHandEnd"] - height["RightHandEnd"])
    torso_rise = shoulders[:, 1] - hips[:, 1]
    hind_support = np.maximum(height["LeftFootEnd"], height["RightFootEnd"]) - floor
    available = ((torso_rise > 11) & (raised > 9) & (hips[:, 1] - floor < 30)
                 & (front_min - floor < 6) & (hind_support < 9))
    score = np.where(available, torso_rise + .65 * raised - 1.1 * hind_support, -np.inf)
    return score, torso_rise, raised, hind_support


def main():
    candidates = []
    with ZipFile("ai4animation-bvh.zip") as archive:
        for name in archive.namelist():
            if not name.lower().endswith(".bvh"):
                continue
            positions, dt = load_bvh(archive.read(name))
            value, rise, lift, support = scores(positions)
            if not np.isfinite(value).any():
                continue
            best = int(np.argmax(value))
            candidates.append({"file": name, "frame_zero_based": best, "seconds": best * dt, "score": float(value[best]),
                               "shoulder_height_above_pelvis": float(rise[best]), "forepaw_height_difference": float(lift[best]),
                               "highest_hind_paw_above_lowest_support": float(support[best])})
    candidates.sort(key=lambda candidate: candidate["score"], reverse=True)
    Path("mocap-candidates.json").write_text(json.dumps(candidates, indent=2), encoding="utf-8")
    print(json.dumps(candidates[:12], indent=2))


if __name__ == "__main__":
    main()
