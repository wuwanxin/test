"""Restore phased trunk flex and follow-through for the short-legged run."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from adapt_dog_run import follow_hierarchy


def pitch_offsets(degrees):
    angles = np.zeros((len(degrees), 3))
    angles[:, 2] = np.deg2rad(degrees)
    return Rotation.from_rotvec(angles).as_matrix()


def body_flow(positions, world, parents, offsets, source, strength):
    revised = world.copy()
    reach = source[:, [10, 14], 0].mean(axis=1) - source[:, [20, 24], 0].mean(axis=1)
    reach = gaussian_filter1d(reach, sigma=.7, mode="wrap")
    reach -= reach.mean()
    reach /= max(abs(reach).max(), 1e-8)

    # Spread compression and extension across the torso. Keep the pelvis
    # rotation from the run source and preserve the world-space leg targets
    # until the contact pass adjusts them.
    for joint, share in ((2, .23), (3, .45), (4, .72), (5, .88), (6, 1.0)):
        revised[:, joint] = pitch_offsets(reach * strength * share) @ revised[:, joint]

    neck_response = gaussian_filter1d(np.roll(reach, 1), sigma=.65, mode="wrap")
    head_response = gaussian_filter1d(np.roll(reach, 2), sigma=.8, mode="wrap")
    for joint, response, share in ((15, neck_response, .62), (16, head_response, .36),
                                   (32, head_response, .36), (33, head_response, .36), (34, head_response, .36)):
        revised[:, joint] = pitch_offsets(response * strength * share) @ revised[:, joint]

    for joint in range(25, 32):
        lag = 1 + (joint - 25) // 2
        response = gaussian_filter1d(np.roll(reach, lag), sigma=.8, mode="wrap")
        revised[:, joint] = pitch_offsets(-response * strength * (.15 + .08 * (joint - 25))) @ revised[:, joint]

    return follow_hierarchy(positions, revised, parents, offsets), revised
