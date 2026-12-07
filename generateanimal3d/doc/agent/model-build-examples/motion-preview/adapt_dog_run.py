"""Offline pose controls for the AnimalML3D dog run on a SMAL rig."""
import numpy as np
from scipy.spatial.transform import Rotation


SPINE = (0, 2, 3, 4, 5, 6)
PAWS = ((9, 10), (13, 14), (19, 20), (23, 24))
SPINE_RETENTION = .50


def follow_hierarchy(positions, world, parents, offsets):
    result = positions.copy()
    for index, parent in enumerate(parents[1:], 1):
        result[:, index] = result[:, parent] + world[:, parent] @ offsets[index]
    return result


def restrain_spine(world, parents, retention):
    original = world.copy()
    for index in range(1, SPINE[-1] + 1):
        parent = parents[index]
        original_parent = Rotation.from_matrix(original[:, parent])
        original_child = Rotation.from_matrix(original[:, index])
        local = (original_parent.inv() * original_child).as_rotvec()
        local[:, 2] *= retention
        world[:, index] = (Rotation.from_matrix(world[:, parent]) * Rotation.from_rotvec(local)).as_matrix()


def paw_direction(pitch, yaw):
    return np.stack((np.cos(pitch) * np.cos(yaw), np.sin(pitch), np.cos(pitch) * np.sin(yaw)), axis=-1)


def fit_paw(world, placement, neutral, ankle, toe):
    vector = placement[:, toe] - placement[:, ankle]
    lengths = np.linalg.norm(neutral)
    yaw = np.arctan2(vector[:, 2], np.maximum(abs(vector[:, 0]), lengths * .3))
    # In the source a folded paw can point backward. Use sagittal pitch so it
    # clamps downward instead of suddenly turning upward as X crosses zero.
    pitch = np.arctan2(vector[:, 1], vector[:, 0])
    rest_pitch = np.arctan2(neutral[1], neutral[0])
    rest_yaw = np.arctan2(neutral[2], neutral[0])
    desired_pitch = np.maximum(rest_pitch + np.clip(pitch - rest_pitch, *np.deg2rad([-23, 26])),
                               np.deg2rad(-85))
    desired_yaw = rest_yaw + np.clip(yaw - rest_yaw, *np.deg2rad([-15, 15]))
    near_ground = np.clip(1 - (placement[:, toe, 1] - placement[:, toe, 1].min()) / .035, 0, 1)
    near_ground *= near_ground * (3 - 2 * near_ground)
    desired_pitch = desired_pitch * (1 - .68 * near_ground) + (rest_pitch + np.deg2rad(7)) * (.68 * near_ground)
    desired_yaw = desired_yaw * (1 - .7 * near_ground) + rest_yaw * (.7 * near_ground)
    for frame, direction in enumerate(paw_direction(desired_pitch, desired_yaw)):
        swing, _ = Rotation.align_vectors(direction[None, :], neutral[None, :] / lengths)
        world[frame, ankle] = swing.as_matrix()
        world[frame, toe] = world[frame, ankle]


def adjust_dog_run(positions, world, parents, offsets, retention=SPINE_RETENTION, paws=True):
    """Keep a smooth waist and constrain terminal paw rotations without rescaling bones."""
    revised = world.copy()
    restrain_spine(revised, parents, retention)
    placement = follow_hierarchy(positions, revised, parents, offsets)
    if paws:
        for ankle, toe in PAWS:
            fit_paw(revised, placement, offsets[toe], ankle, toe)
        placement = follow_hierarchy(positions, revised, parents, offsets)
    return placement, revised
