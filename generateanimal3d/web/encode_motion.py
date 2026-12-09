"""Publish the accepted offline SMAL run cycles to the browser motion library."""

import json
import sys
from pathlib import Path

import numpy as np

PROFILE = "animal_smal_barc_35_v1"
RELEASES = {
    "cat": ("cat-run-v2/candidates/.62/cat", "cat-run-v2"),
    "dog": ("dog-trunk-final/5/corgi", "dog-run-v4"),
}


def encode(study, reference, destination):
    for species, (source, release) in RELEASES.items():
        animal = "cat" if species == "cat" else "corgi"
        with np.load(reference / "outputs/rig" / f"{animal}.npz", allow_pickle=False) as rig:
            parents = rig["parents"]
        source = study / source
        report = json.loads((source / "motion.json").read_text(encoding="utf-8"))
        poses = np.load(source / "poses.npy", allow_pickle=False)
        with np.load(source / f"{release}.npz", allow_pickle=False) as motion:
            times = motion["time_seconds"]
            rotations = motion["rotation_xyzw"]
            contacts = motion["contacts"]
            offsets = motion["rest_offsets"]
            if motion["profile"].item() != PROFILE or parents.shape != (35,) or offsets.shape != (35, 3):
                raise ValueError(f"Incompatible motion profile: {release}")
            if (len(times) < 2 or times[0] != 0 or (np.diff(times) <= 0).any()
                    or rotations.shape != (len(times), len(parents), 4)
                    or poses.shape[0] != len(times) or contacts.shape != (len(times), 4)):
                raise ValueError(f"Invalid motion frames: {release}")
            np.testing.assert_allclose(np.linalg.norm(rotations, axis=2), 1, atol=1e-5)
            floor = float(report["floor_y"])
            height = float(poses[..., 1].max() - floor)
            if not np.isfinite(height) or height <= 0:
                raise ValueError(f"Invalid motion scale: {release}")
            clearance = np.clip((poses[..., 1].min(axis=1) - floor) / height, 0, .2)
            clearance[contacts.any(axis=1)] = 0
            data = {"profile": PROFILE, "version": release, "species": species, "source": motion["clip"].item(),
                    "names": [f"SMAL_{index:02d}" for index in range(len(parents))], "parents": parents.tolist(),
                    "times": np.round(times, 7).tolist(), "rotations": np.round(rotations, 7).tolist(),
                    "airborneHeight": np.round(clearance, 7).tolist()}
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / f"{species}-run.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
        print(f"{path.name}: {release}, {len(times)} frames")


if __name__ == "__main__":
    encode(*(Path(arg) for arg in sys.argv[1:]))
