"""Keep dog paws at their world-space contact anchors while the body advances."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from adapt_dog_run import follow_hierarchy


LEGS = ((7, 8, 9, 10), (11, 12, 13, 14), (17, 18, 19, 20), (21, 22, 23, 24))


def source_contacts(source):
    toes = source[:, [chain[-1] for chain in LEGS]]
    height = toes[:, :, 1]
    speed = np.linalg.norm(np.gradient(toes[:, :, [0, 2]], axis=0), axis=-1)
    return (height <= height.min(axis=0) + .014) & (speed < .026)


def swing(world, rest, goal):
    current = world @ rest
    delta, _ = Rotation.align_vectors((goal / np.linalg.norm(goal))[None],
                                      (current / np.linalg.norm(current))[None])
    return delta.as_matrix() @ world


def solve_leg(position, world, offsets, chain, goal):
    upper, lower, ankle, toe = chain
    start, knee = position[upper], position[lower]
    direction = goal - world[ankle] @ offsets[toe] - start
    distance = np.linalg.norm(direction)
    axis = direction / max(distance, 1e-9)
    first, second = np.linalg.norm(offsets[[lower, ankle]], axis=-1)
    reach = np.clip(distance, abs(first - second) + 1e-5, first + second - 1e-5)
    along = (first**2 - second**2 + reach**2) / (2 * reach)
    pole = knee - start
    pole -= axis * (pole @ axis)
    pole /= max(np.linalg.norm(pole), 1e-9)
    bend = start + axis * along + pole * np.sqrt(max(first**2 - along**2, 0))
    world[upper] = swing(world[upper], offsets[lower], bend - start)
    world[lower] = swing(world[lower], offsets[ankle], start + axis * reach - bend)


def plant_feet(positions, world, parents, offsets, source, mesh_poses, skin_weights, *,
               contacts=None, loop_travel=None):
    """Infer the support intervals from the source and use two-link leg IK."""
    positions = positions.copy()
    world = world.copy()
    if contacts is None:
        contacts = source_contacts(source)
    toes = [chain[-1] for chain in LEGS]
    sole_offset = []
    for _, _, ankle, toe in LEGS:
        support = skin_weights[:, ankle] + skin_weights[:, toe] > .90
        if not support.any():
            raise ValueError(f"No sole samples in the skin for paw {toe}")
        lower = np.quantile(mesh_poses[:, support, 1], .025, axis=1)
        sole_offset.append(lower - positions[:, toe, 1])
    sole_offset = np.asarray(sole_offset).T
    floor = float(np.median((positions[:, toes, 1] + sole_offset)[contacts]))
    root_delta = np.zeros(len(positions))
    for frame, planted in enumerate(contacts):
        if planted.any():
            height = positions[frame, np.array(toes)[planted], 1] + sole_offset[frame, planted]
            root_delta[frame] = np.clip(floor - np.median(height), -.05, .05)
    root_delta = gaussian_filter1d(root_delta, sigma=.95, mode="wrap")
    positions[:, :, 1] += root_delta[:, None]

    for leg, chain in enumerate(LEGS):
        toe = chain[-1]
        points = positions[:, toe].copy()
        active_frames = np.flatnonzero(contacts[:, leg])
        if not len(active_frames):
            continue
        samples = points[active_frames].copy()
        if loop_travel is not None and contacts[0, leg] and contacts[-1, leg]:
            first_gap = np.flatnonzero(~contacts[:, leg])[0]
            samples[active_frames < first_gap, 0] += loop_travel
        anchor = np.median(samples, axis=0)
        mode = "wrap" if loop_travel is not None else "nearest"
        weights = gaussian_filter1d(contacts[:, leg].astype(float), sigma=.65, mode=mode)
        weights[contacts[:, leg]] = 1
        for frame, weight in enumerate(weights):
            target = anchor.copy()
            if loop_travel is not None:
                target[0] += loop_travel * np.rint((points[frame, 0] - target[0]) / loop_travel)
            goal = points[frame] * (1 - weight) + target * weight
            sole_y = floor - sole_offset[frame, leg]
            goal[1] = max(sole_y, points[frame, 1] * (1 - weight) + sole_y * weight)
            if np.linalg.norm(goal - points[frame]) > 1e-6:
                solve_leg(positions[frame], world[frame], offsets, chain, goal)

    return follow_hierarchy(positions, world, parents, offsets), world, contacts, floor
