"""
Step 3. Spatial registration of the two captures of a pair (pipeline registered_pair).

The cube of capture 1 is resampled onto the grid of capture 2 with one projective transformation
H, estimated from one band of each capture inside the overlapping range:

    8-bit frames -> SIFT keypoints -> brute-force matching -> Lowe ratio test -> RANSAC H
    -> every band of capture 1 warped by inverse mapping, bilinear interpolation, outside = 0

H of every pair is stored in temp/homographies.json and read from there in later runs.
Output: temp/registered/<pair>.npy, the bands of capture 1 on the grid of capture 2.
"""

import json
import os

import cv2
import numpy as np

from utils.config import temp_path
from utils.cubes import band_nearest, is_complete, load_cube, save_cube, to_uint8


def estimate_homography(frame_1, frame_2, reg):
    cv2.setRNGSeed(reg["seed"])
    sift = cv2.SIFT_create()
    kp_1, des_1 = sift.detectAndCompute(to_uint8(frame_1), None)
    kp_2, des_2 = sift.detectAndCompute(to_uint8(frame_2), None)
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des_1, des_2, k=2)
    good = [p[0] for p in matches if len(p) == 2 and p[0].distance < reg["lowe_ratio"] * p[1].distance]
    if len(good) < 4:
        raise ValueError(f"Registration: only {len(good)} good SIFT matches, at least 4 are needed")
    src = np.float32([kp_1[m.queryIdx].pt for m in good])
    dst = np.float32([kp_2[m.trainIdx].pt for m in good])
    H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, reg["ransac_reprojection_threshold_px"])
    if H is None:
        raise ValueError(f"Registration: RANSAC found no homography from {len(good)} matches")
    return H, len(good), int(inliers.sum())


def warp_cube(cube, H, height, width):
    out = np.zeros((height, cube.shape[1], width), dtype=np.float32)
    for b in range(cube.shape[1]):
        out[:, b, :] = cv2.warpPerspective(np.ascontiguousarray(cube[:, b, :], dtype=np.float32), H, (width, height),
                                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out


def register(cfg, pair_id, cube_1, wl_1, cube_2, wl_2):
    """Cube of capture 1 registered onto the grid of capture 2, cached in temp/registered/."""
    out_path = temp_path(cfg, "registered", pair_id + ".npy")
    if is_complete(out_path):
        return load_cube(out_path)
    path = temp_path(cfg, "homographies.json")
    homographies = json.load(open(path)) if os.path.exists(path) else {}
    if pair_id not in homographies:
        reg = cfg["registration"]
        H, n_good, n_inliers = estimate_homography(band_nearest(cube_1, wl_1, reg["capture_1_band_nm"]),
                                                   band_nearest(cube_2, wl_2, reg["capture_2_band_nm"]), reg)
        print(f"  {pair_id}: {n_good} matches, {n_inliers} RANSAC inliers")
        homographies[pair_id] = H.tolist()
        with open(path, "w") as f:
            json.dump(homographies, f, indent=2)
    H = np.array(homographies[pair_id])
    save_cube(out_path, warp_cube(cube_1, H, cube_2.shape[0], cube_2.shape[2]), wl_1)
    return load_cube(out_path)


def warp_instances(cfg, pair_id, instances, height, width):
    """Annotation masks made on the image of capture 1, moved onto the grid of capture 2 with the pair's H
    (nearest neighbour). Used when annotation_grid is 'capture_1' (the default)."""
    H = np.array(json.load(open(temp_path(cfg, "homographies.json")))[pair_id])
    for inst in instances:
        inst["mask"] = cv2.warpPerspective(inst["mask"].astype(np.uint8), H, (width, height),
                                           flags=cv2.INTER_NEAREST, borderValue=0) > 0
    return instances
