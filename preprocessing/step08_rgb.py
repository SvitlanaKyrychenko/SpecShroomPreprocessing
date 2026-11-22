"""
Step 8. RGB image generation.

CIE 1931 2-degree observer, illuminant D65 (reference_data/cie_1931_2deg_d65.csv, 1 nm), bands 360-830 nm:
    X = k * sum(rho * S * x_bar),  k = 100 / sum(S * y_bar)        (same for Y and Z)
XYZ / 100 -> linear sRGB (IEC 61966-2-1 matrix) -> clip to [0, 1] -> sRGB transfer function
-> 8-bit PNG.
"""

import os

import numpy as np
from PIL import Image

from utils.config import REPO

SRGB_MATRIX = np.array([[3.2406, -1.5372, -0.4986],
                        [-0.9689, 1.8758, 0.0415],
                        [0.0557, -0.2040, 1.0570]])


CIE_TABLE = np.loadtxt(os.path.join(REPO, "reference_data", "cie_1931_2deg_d65.csv"), delimiter=",", skiprows=1)


def cube_to_srgb(cube, wavelengths):
    """cube (H, B, W) reflectance -> (H, W, 3) sRGB in [0, 1]."""
    keep = (wavelengths >= 360) & (wavelengths <= 830)
    wl = wavelengths[keep].astype(np.float64)
    x_bar, y_bar, z_bar, d65 = (np.interp(wl, CIE_TABLE[:, 0], CIE_TABLE[:, i]) for i in (1, 2, 3, 4))
    k = 100 / np.dot(y_bar, d65)
    spectra = np.transpose(np.asarray(cube)[:, keep, :], (0, 2, 1)).reshape(-1, int(keep.sum())).T
    xyz = k * np.stack([np.dot(x_bar * d65, spectra), np.dot(y_bar * d65, spectra), np.dot(z_bar * d65, spectra)])
    rgb = np.clip(SRGB_MATRIX @ xyz / 100, 0, 1)
    rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return rgb.T.reshape(cube.shape[0], cube.shape[2], 3)


def save_png(path, rgb):
    Image.fromarray(np.round(np.nan_to_num(rgb) * 255).astype(np.uint8)).save(path)
