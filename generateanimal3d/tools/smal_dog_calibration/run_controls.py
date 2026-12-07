"""Compare a published SMAL-fitted dog and two AnimalLift meshes on one run."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

import attach_run
from attach_run import MOTION_TO_MESH, export_glb, mesh_uv, solve_poses
from compare import MOTION, apply_skin, load_weights, measure
from draw import draw_view
from inspect_case import BARC_SHA256, ModelParameters, face_keys, read_obj


FIT_TO_MESH = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
SPINE = (0, 2, 3, 4, 5, 6)
WAIST = (2, 3, 4)
DOGS = ("reference", "holdout")
SIZE = (475, 300)


def load_inputs():
    param = Path("inputs/barc.pkl")
    if hashlib.sha256(param.read_bytes()).hexdigest() != BARC_SHA256:
        raise ValueError("Expected the verified BARC D-SMAL data")
    with param.open("rb") as f:
        smal = ModelParameters(f).load()
    with ZipFile("inputs/motion.zip") as archive:
        with archive.open(f"animals_smal_joints/{MOTION}.npy") as f:
            source = np.load(f, allow_pickle=False) @ MOTION_TO_MESH.T
    mesh, faces = read_obj(Path("inputs/native.obj"))
    if not np.array_equal(face_keys(faces), face_keys(smal["f"])):
        raise ValueError("Published dog fitted template does not match BARC topological indexing")
    mesh = mesh @ FIT_TO_MESH.T
    parents = smal["kintree_table"][0].astype(int)
    parents[0] = -1
    joints = smal["J_regressor"] @ mesh
    return source, mesh, faces, joints, parents, smal["weights"]


def smooth_spine(source, rest):
    """Preserve pelvis and chest motion and remove sharp turns between lumbar samples."""
    indices = list(SPINE)
    neutral_edges = np.diff(rest[indices], axis=0)
    dist = np.r_[0, np.cumsum(np.linalg.norm(neutral_edges, axis=1))]
    u = (dist / dist[-1])[None, :, None]
    line = source[:, 0:1] + (source[:, 6:7] - source[:, 0:1]) * u
    shape = (4 * u * (1 - u))[0, :, 0]
    residual = source[:, indices] - line
    coefficients = np.einsum("j,fjd->fd", shape, residual) / (shape @ shape)
    # Keep the original bend's direction, capped relative to the span of the torso.
    torso_span = np.linalg.norm(source[:, 6] - source[:, 0], axis=1)
    magnitude = np.linalg.norm(coefficients, axis=1)
    coefficients *= np.minimum(1, .13 * torso_span / np.maximum(magnitude, 1e-9))[:, None]
    positions = source.copy()
    interior = list(SPINE[1:-1])
    positions[:, interior] = line[:, 1:-1] + coefficients[:, None] * shape[None, 1:-1, None]
    return positions


def top_four(weights):
    indices = np.argsort(-weights, axis=1, kind="stable")[:, :4]
    values = np.take_along_axis(weights, indices, axis=1)
    fitted = np.zeros_like(weights)
    np.put_along_axis(fitted, indices, values / values.sum(axis=1, keepdims=True), axis=1)
    return fitted


def change_by_frame(vertices, deformed, faces):
    def area(points):
        triangles = points[..., faces, :]
        return np.linalg.norm(np.cross(triangles[..., 1, :] - triangles[..., 0, :],
                                       triangles[..., 2, :] - triangles[..., 0, :]), axis=-1)
    rest = area(vertices)
    use = rest > 2e-8
    return (area(deformed)[..., use] / rest[use] < .5).mean(axis=1)


def spine_only_poses(joints, parents, source, smoothed):
    """Smooth the spine while holding original pelvis and limb world rotations."""
    offsets, _, original_positions, world = solve_poses(joints, parents, source)
    _, _, _, fitted = solve_poses(joints, parents, smoothed)
    world[:, 1:7] = fitted[:, 1:7]
    positions = original_positions.copy()
    local = world.copy()
    for i, parent in enumerate(parents[1:], 1):
        positions[:, i] = positions[:, parent] + world[:, parent] @ offsets[i]
        local[:, i] = world[:, parent].transpose(0, 2, 1) @ world[:, i]
    tracks = Rotation.from_matrix(local.reshape((-1, 3, 3))).as_quat().reshape((*local.shape[:2], 4))
    for index in range(1, len(tracks)):
        flip = np.sum(tracks[index] * tracks[index - 1], axis=1) < 0
        tracks[index, flip] *= -1
    return offsets, tracks, positions, world


def regional_weights(uni, template, hip_mix, waist_mix):
    influence = np.column_stack((template[:, 17:25].sum(axis=1), template[:, 2:6].sum(axis=1)))
    fade = np.clip((influence - .08) / .75, 0, 1)
    fade = np.max(fade * fade * (3 - 2 * fade) * np.array([hip_mix, waist_mix]), axis=1, keepdims=True)
    return (1 - fade) * uni + fade * template


def evaluate(vertices, faces, joints, parents, template_weights, weights, source, smoothed=None):
    if smoothed is None:
        offsets, tracks, positions, rotations = solve_poses(joints, parents, source)
    else:
        offsets, tracks, positions, rotations = spine_only_poses(joints, parents, source, smoothed)
    dense = top_four(weights)
    deformed = apply_skin(vertices, joints, dense, positions, rotations)
    if not np.isfinite(deformed).all():
        raise ValueError("Non-finite evaluated skin deformation")
    # Same face selection across weight variants using correspondence in the base rig.
    influence = template_weights[faces].mean(axis=1)
    waist = faces[influence[:, list(WAIST)].sum(axis=1) > .5]
    hips = faces[influence[:, [17, 21]].sum(axis=1) > .5]
    bending = Rotation.from_quat(tracks[:, [2, 3, 4, 5]].reshape((-1, 4))).magnitude()
    bending = np.degrees(bending.reshape((-1, 4)))
    regional = change_by_frame(vertices, deformed, waist)
    stats = {
        "waist": measure(vertices, deformed, waist),
        "hips": measure(vertices, deformed, hips),
        "peak_waist_collapse_frame_zero_based": int(np.argmax(regional)),
        "max_local_spine_angles_deg": bending.max(axis=0).tolist(),
    }
    stable = deformed - (positions[:, :1] - positions[0, :1])
    stable_joints = positions - (positions[:, :1] - positions[0, :1])
    return stats, stable, stable_joints, (offsets, tracks, positions[:, 0])


def render_comparison(variants, frame_paths, overlay=False):
    cols = len(variants[0])
    count = len(variants[0][0][2])
    framing = {}
    for row in variants:
        for _, _, mesh, rest, _, _ in row:
            framing.setdefault(id(rest), [rest]).append(mesh.reshape(-1, 3))
    framing = {key: np.concatenate(values) for key, values in framing.items()}
    panels = []
    for frame in range(count):
        canvas = Image.new("RGB", (SIZE[0] * cols, SIZE[1] * len(variants)), "#fafaf8")
        for row, series in enumerate(variants):
            for col, (title, faces, meshes, rest, joints, parents) in enumerate(series):
                canvas.paste(draw_view(
                    meshes[frame], faces, framing[id(rest)], "left", SIZE,
                    joints[frame] if overlay else None, parents, title=title,
                ), (col * SIZE[0], row * SIZE[1]))
        ImageDraw.Draw(canvas).text((12, canvas.height - 18), f"Frame {frame + 1} of {count}", fill="#46636d")
        panels.append(canvas)
    gif, hold_frame, png = frame_paths
    if gif:
        panels[0].save(gif, save_all=True, append_images=panels[1:], duration=95, loop=0)
    panels[hold_frame].save(png)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--export", action="store_true")
    cli.add_argument("--sweep", action="store_true")
    cli.add_argument("--hip-mix", type=float, default=.5)
    cli.add_argument("--waist-mix", type=float, default=.5)
    args = cli.parse_args()
    if not (0 <= args.hip_mix <= 1 and 0 <= args.waist_mix <= 1):
        cli.error("Both weight mixes must be between zero and one")
    source, native, faces, native_joints, parents, weights = load_inputs()
    driven = smooth_spine(source, native_joints)
    native_variants, rows, findings = [], [], {"motion": MOTION, "native": {}, "dogs": {}}
    for name, motion in (("original adapter", source), ("smoothed spine", driven)):
        stats, deformed, posed, _ = evaluate(native, faces, native_joints, parents, weights, weights, motion)
        findings["native"][name] = stats
        native_variants.append((f"SMAL reference | {name}", faces, deformed, native, posed, parents))

    for dog in DOGS:
        path = Path(f"inputs/{dog}.obj")
        mesh, triangles = read_obj(path)
        with np.load(f"results/{dog}-calibrated.npz", allow_pickle=False) as placement:
            joints = placement["joints"]
            np.testing.assert_array_equal(placement["parents"], parents)
        uni = load_weights(f"predictions/{dog}-calibrated.npz", len(mesh))
        possibilities = [
            ("unirig_original", uni, source, None, "UniRig / original adapter"),
            ("smal_original", weights, source, None, "SMAL weights / original adapter"),
            ("unirig_smooth", uni, driven, None, "UniRig / smoothed spine"),
            ("smal_smooth", weights, driven, None, "SMAL weights / smoothed spine"),
            ("unirig_spine_only", uni, source, driven, "UniRig / spine-only correction"),
            ("run_adjusted", regional_weights(uni, weights, args.hip_mix, args.waist_mix),
             source, driven, "Regional weights / spine-only"),
        ]
        if args.sweep:
            for hip in (0, .5, .75):
                for waist in (0, .25, .5, .75, 1):
                    stats, _, _, _ = evaluate(mesh, triangles, joints, parents, weights,
                                               regional_weights(uni, weights, hip, waist), source, driven)
                    print(json.dumps({"dog": dog, "hip_mix": hip, "waist_mix": waist, **stats}))
            continue
        renders = []
        findings["dogs"][dog] = {}
        for name, skin, motion, correction, label in possibilities:
            stats, deformed, posed, animation = evaluate(mesh, triangles, joints, parents, weights, skin, motion, correction)
            findings["dogs"][dog][name] = stats
            renders.append((f"{dog} Corgi | {label}", triangles, deformed, mesh, posed, parents))
            if args.export and name in {"unirig_original", "run_adjusted"}:
                attach_run.RUN = f"{MOTION}_{name}"
                offsets, tracks, root = animation
                out = Path(f"results/{dog}-{name}.glb")
                export_glb(out, mesh, triangles, mesh_uv(path, triangles), joints, parents, skin,
                           offsets, tracks, root, np.arange(len(motion)) / 30, Path(f"inputs/{dog}.png"))
        rows.append(renders)

    if args.sweep:
        return
    findings["regional_hip_mix"] = args.hip_mix
    findings["regional_waist_mix"] = args.waist_mix
    worst = findings["dogs"]["reference"]["unirig_original"]["peak_waist_collapse_frame_zero_based"]
    render_comparison([native_variants], ("results/smal-reference.gif", worst, "results/smal-reference.png"))
    render_comparison([row[:4] for row in rows], ("results/corgi-controls.gif", worst, "results/corgi-controls.png"))
    render_comparison([[row[0], row[-1]] for row in rows], ("results/corgi-runs.gif", worst, "results/corgi-runs.png"))
    overview = [[native_variants[0], rows[0][0], rows[0][-1]],
                [native_variants[1], rows[1][0], rows[1][-1]]]
    render_comparison(overview, (None, worst, "results/spine-overlay.png"), overlay=True)
    Path("results/run-controls.json").write_text(json.dumps(findings, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
