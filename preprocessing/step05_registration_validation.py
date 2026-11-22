"""
Step 5. Registration validation (pipeline registered_pair).

SSIM and mutual information between one band of capture 1 and one band of capture 2 (nearest to
config registration_validation.capture_1_band_nm and capture_2_band_nm), per pair and averaged
over the pairs. The capture 1 band is read from the fused cube (registered and rescaled).
"""

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from utils.cubes import band_nearest, to_uint8


def mutual_information(a, b, bins):
    a = cv2.normalize(np.asarray(a, dtype=np.float32), None, 0, 255, cv2.NORM_MINMAX)
    b = cv2.normalize(np.asarray(b, dtype=np.float32), None, 0, 255, cv2.NORM_MINMAX)
    joint, _, _ = np.histogram2d(a.ravel(), b.ravel(), bins=bins)
    pxy = joint / joint.sum()
    px_py = pxy.sum(axis=1)[:, None] * pxy.sum(axis=0)[None, :]
    nz = pxy > 0
    return float(np.sum(pxy[nz] * np.log(pxy[nz] / px_py[nz])))


def registration_metrics(cfg, fused, fused_wl, cube_2, wl_2):
    val = cfg["registration_validation"]
    band_1 = np.nan_to_num(band_nearest(fused, fused_wl, val["capture_1_band_nm"]), nan=0.0)
    band_2 = band_nearest(cube_2, wl_2, val["capture_2_band_nm"])
    return (structural_similarity(to_uint8(band_1), to_uint8(band_2)),
            mutual_information(band_1, band_2, val["mi_bins"]))
