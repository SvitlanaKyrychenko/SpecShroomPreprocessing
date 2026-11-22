"""
Step 4. Spectral fusion (pipeline registered_pair).

Logistic splicing correction (Grillini et al. 2023) with the original MATLAB code
(matlab/HyperspectralSplicingCorrection, function HS_splice), called through matlab/run_fusion.m.
config fusion.move_factor (0 to 1) sets how far each spectrum is moved towards the other:
0 rescales only capture 1 to capture 2, 1 only capture 2 to capture 1, 0.5 moves both to their
mean. In the overlap the fused cube has the wavelengths of capture 2. The fused cube is float64.
Output: temp/fused/<pair>.npy.
"""

import os
import subprocess

import numpy as np
from scipy.io import loadmat, savemat

from utils.config import REPO, temp_path
from utils.cubes import is_complete, load_cube, save_cube


def fuse(cfg, pair_id, cube_1, wl_1, cube_2, wl_2):
    out_path = temp_path(cfg, "fused", pair_id + ".npy")
    if is_complete(out_path):
        return load_cube(out_path)
    mat_in = temp_path(cfg, "fused", pair_id + "_in.mat")
    mat_out = temp_path(cfg, "fused", pair_id + "_out.mat")
    # MATLAB layout: rows x columns x bands, double, wavelengths as column vectors.
    savemat(mat_in, {"capture_1": np.transpose(cube_1, (0, 2, 1)).astype(np.float64),
                     "wvl_1": wl_1[:, None].astype(np.float64),
                     "capture_2": np.transpose(cube_2, (0, 2, 1)).astype(np.float64),
                     "wvl_2": wl_2[:, None].astype(np.float64)})
    command = (f"addpath('{os.path.join(REPO, 'matlab')}'); "
               f"run_fusion('{mat_in}', '{mat_out}', {cfg['fusion']['move_factor']})")
    subprocess.run([cfg["paths"]["matlab"], "-batch", command], check=True)
    result = loadmat(mat_out)
    save_cube(out_path, np.transpose(result["full_cube"], (0, 2, 1)), result["wvl_full"].ravel())
    return load_cube(out_path)
