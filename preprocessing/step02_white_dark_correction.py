"""
Step 2. White and dark correction.

    rho = rho_white * (Raw - Raw_dark) / (Raw_white - Raw_dark)

Raw_white and Raw_dark are the white and dark reference captures, averaged over their lines.
rho_white is the measured reflectance of the white tile (a CSV in input/, named per setup in
white_reference_file), linearly interpolated onto the camera bands.

reflectance() runs steps 1 and 2 for one capture in blocks of lines and caches the result in
temp/reflectance/<capture path with / as __>.npy. Where the white and dark references are found
is set per setup in input/metadata/setups.csv (default: WHITEREF_<name>, DARKREF_<name>).
"""

import os

import numpy as np

from preprocessing.step01_band_selection import band_mask
from utils.config import INPUT, capture_key, temp_path
from utils.cubes import is_complete, load_cube, wavelength_path
from utils.envi import capture_files, read_envi


def white_dark_correction(raw, dark, white):
    """raw (lines, B, W); white and dark already averaged over their lines, (B, W)."""
    out = raw.astype(np.float32)
    denom = white.astype(np.float32) - dark.astype(np.float32)
    out -= dark
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(denom == 0, 0, out / denom)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def white_tile_reflectance(table_path, wavelengths):
    """rho_white of the white tile (CSV: wavelength_nm, reflectance; path relative to input/) at the given wavelengths."""
    table = np.loadtxt(os.path.join(INPUT, table_path), delimiter=",", skiprows=1)
    return np.interp(np.asarray(wavelengths, dtype=np.float64), table[:, 0], table[:, 1]).astype(np.float32)


def reflectance(cfg, capture, camera, setup, white_capture="", dark_capture="", lines_per_block=256):
    """
    Steps 1 + 2 for one capture ('<folder>/<name>' relative to paths.raw_root); camera is 'capture_1'
    or 'capture_2' (its band range in config band_selection), setup a row of input/metadata/setups.csv.
    Returns an (H, B, W) float32 reflectance cube (memory-mapped) and its wavelengths.
    """
    files = capture_files(cfg["paths"]["raw_root"], capture, setup, white_capture, dark_capture)
    # shortcut: the cache ignores white_capture / dark_capture; delete the .npy after changing them
    out_path = temp_path(cfg, "reflectance", capture_key(capture) + ".npy")
    if is_complete(out_path):
        return load_cube(out_path)

    raw, wavelengths = read_envi(*files["data"])
    white = read_envi(*files["white"])[0].mean(axis=0)
    dark = read_envi(*files["dark"])[0].mean(axis=0)
    keep = band_mask(wavelengths, *cfg["band_selection"][camera])
    rho_white = white_tile_reflectance(setup["white_reference_file"], wavelengths[keep])

    cube = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32,
                                     shape=(raw.shape[0], int(keep.sum()), raw.shape[2]))
    for y in range(0, raw.shape[0], lines_per_block):
        block = white_dark_correction(np.asarray(raw[y:y + lines_per_block]), dark, white)
        cube[y:y + lines_per_block] = block[:, keep, :] * rho_white[None, :, None]
        cube.flush()
    del cube
    np.save(wavelength_path(out_path), wavelengths[keep])
    return load_cube(out_path)
