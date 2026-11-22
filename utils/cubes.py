"""Intermediate cubes in temp_dir: <name>.npy (H, B, W) plus <name>_wl.npy (wavelengths).

The _wl.npy file is written last; a cube counts as complete when it exists.
"""

import os

import numpy as np


def is_complete(path):
    return os.path.exists(wavelength_path(path))


def wavelength_path(path):
    return path.replace(".npy", "_wl.npy")


def save_cube(path, cube, wavelengths):
    np.save(path, cube)
    np.save(wavelength_path(path), wavelengths)


def load_cube(path):
    """Memory-mapped cube and its wavelengths."""
    return np.load(path, mmap_mode="r"), np.load(wavelength_path(path))


def band_nearest(cube, wavelengths, nm):
    """The (H, W) image of the band closest to nm."""
    return np.asarray(cube[:, int(np.argmin(np.abs(wavelengths - nm))), :])


def to_uint8(image):
    """Scale between the 1st and 99th percentile to 8 bit."""
    image = np.asarray(image, dtype=np.float32)
    lo, hi = np.percentile(image, (1, 99))
    return (np.clip((image - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8)
