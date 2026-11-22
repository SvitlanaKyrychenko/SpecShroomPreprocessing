"""
Preprocessing: raw hyperspectral captures -> dataset of labelled sample files.

Each step is one module in preprocessing/:

    step01_band_selection            1. Input and band selection
    step02_white_dark_correction     2. White and dark correction
    step03_registration              3. Spatial registration of the two captures (registered_pair only)
    step04_spectral_fusion           4. Spectral fusion, MATLAB                 (registered_pair only)
    step05_registration_validation   5. Registration validation                 (registered_pair only)
    step06_labeling                  6. Labeling
    step07_extraction                7. Sample extraction and cropping
    step08_rgb                       8. RGB image generation
    step09_data_records              9. Data records (HDF5, metadata.xlsx)

Pipelines:
    single_sensor     one capture per acquisition           steps 1, 2,          6, 7, 8, 9
    registered_pair   two captures per acquisition          steps 1, 2, 3, 4, 5, 6, 7, 8, 9

--dataset names the acquisition table input/acquisitions/<dataset>.csv. The dataset is written to
output/<dataset>/, and IDs start with the dataset name in capitals.

Usage:
    python preprocess.py --pipeline single_sensor --dataset my_scans
    python preprocess.py --pipeline single_sensor --dataset my_scans --n 5           # first 5 samples
    python preprocess.py --pipeline registered_pair --dataset my_pairs --stop-after 3   # up to registration

A run that reaches step 6 first deletes output/<dataset>/.
"""

import argparse
import os
import shutil

import numpy as np

from preprocessing.step02_white_dark_correction import reflectance
from preprocessing.step03_registration import register, warp_instances
from preprocessing.step04_spectral_fusion import fuse
from preprocessing.step05_registration_validation import registration_metrics
from preprocessing.step06_labeling import mark_invalid_pixels, present_labels, read_annotation
from preprocessing.step07_extraction import crop_acquisition, crop_cube, extract_samples
from preprocessing.step08_rgb import cube_to_srgb, save_png
from preprocessing.step09_data_records import SampleCounter, write_metadata_xlsx, write_sample
from utils.config import DEFAULT_CONFIG, capture_name, load_config, pair_id, read_inputs, read_setups, read_species
from utils.envi import acquisition_metadata, capture_files


def build_samples(cfg, dataset, row, setup, cube, wl, header, instances, species, counter, written, limit):
    """Steps 7, 6, 8, 9 for every sample of one acquisition."""
    png_dir = os.path.join(cfg["paths"]["out_dir"], dataset, "png")
    os.makedirs(png_dir, exist_ok=True)
    cube, instances = crop_acquisition(cube, instances, row.get("crop_rows", ""), row.get("crop_cols", ""))  # 7
    for sample in extract_samples(instances, (cube.shape[0], cube.shape[2]), setup):                        # 7
        identifier = counter.identifier(sample["species"], sample["number"])                               # 9
        if limit is not None and len(written) >= limit:
            continue                                     # counted, not written
        crop = crop_cube(cube, sample["box"])                                                               # 7
        mask = mark_invalid_pixels(cfg, crop, sample["mask"])                                               # 6
        save_png(os.path.join(png_dir, identifier + ".png"), cube_to_srgb(crop, wl))                        # 8
        write_sample(cfg, dataset, identifier, crop, wl, mask, present_labels(sample, mask),                # 9
                     row, setup, header, species[sample["species"]])
        written.append((dataset, identifier))


def run_single_sensor(cfg, dataset, rows, setups, species, stop_after, limit):
    """One capture per acquisition: reflectance -> labels -> extraction -> RGB -> records."""
    counter, written = SampleCounter(dataset), []
    for row in rows:
        setup = setups[row["setup"]]
        print(f"  {capture_name(row['capture_1'])}")
        cube, wl = reflectance(cfg, row["capture_1"], "capture_1", setup,
                               row.get("white_capture", ""), row.get("dark_capture", ""))                   # 1, 2
        if stop_after < 6:
            continue
        header = acquisition_metadata(*capture_files(cfg["paths"]["raw_root"], row["capture_1"], setup)["data"],
                                      setup)
        shape, instances = read_annotation(row, species)                                                    # 6
        check_shape(row, shape, cube)
        build_samples(cfg, dataset, row, setup, cube, wl, header, instances, species, counter, written, limit)
    return written


def run_registered_pair(cfg, dataset, rows, setups, species, stop_after, limit):
    """Two captures per acquisition (capture_1: shorter, capture_2: longer wavelengths): reflectance of both
    -> registration -> fusion -> validation -> labels -> extraction -> RGB -> records."""
    counter, written, metrics = SampleCounter(dataset), [], []
    for row in rows:
        setup = setups[row["setup"]]
        pair = pair_id(row)
        print(f"  {pair}")
        cube_1, wl_1 = reflectance(cfg, row["capture_1"], "capture_1", setup)                                # 1, 2
        cube_2, wl_2 = reflectance(cfg, row["capture_2"], "capture_2", setup)                                # 1, 2
        if stop_after < 3:
            continue
        registered, registered_wl = register(cfg, pair, cube_1, wl_1, cube_2, wl_2)                     # 3
        if stop_after < 4:
            continue
        fused, fused_wl = fuse(cfg, pair, registered, registered_wl, cube_2, wl_2)                      # 4
        metrics.append(registration_metrics(cfg, fused, fused_wl, cube_2, wl_2))                           # 5
        print(f"    SSIM {metrics[-1][0]:.3f}  MI {metrics[-1][1]:.3f}")
        if stop_after < 6:
            continue
        shape, instances = read_annotation(row, species)                                                    # 6
        if (row.get("annotation_grid") or "capture_1") == "capture_1":
            check_shape(row, shape, cube_1)
            instances = warp_instances(cfg, pair, instances, cube_2.shape[0], cube_2.shape[2])                    # 3 (H)
        else:
            check_shape(row, shape, cube_2)
        header = acquisition_metadata(*capture_files(cfg["paths"]["raw_root"], row["capture_2"], setup)["data"],
                                      setup)
        build_samples(cfg, dataset, row, setup, fused, fused_wl, header, instances, species, counter,
                      written, limit)
    if metrics:
        ssim, mi = np.mean(metrics, axis=0)
        print(f"  registration validation, mean over {len(metrics)} pairs: SSIM {ssim:.2f}  MI {mi:.2f}")
    return written


def check_shape(row, shape, cube):
    if tuple(shape) != (cube.shape[0], cube.shape[2]):
        raise ValueError(f"{row['annotation']}: annotation is {shape[0]}x{shape[1]} px, "
                         f"the capture {cube.shape[0]}x{cube.shape[2]} px")


PIPELINES = {"single_sensor": run_single_sensor, "registered_pair": run_registered_pair}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pipeline", choices=list(PIPELINES), required=True)
    parser.add_argument("--dataset", required=True, help="name of input/acquisitions/<dataset>.csv")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--n", type=int, help="write only the first N samples")
    parser.add_argument("--stop-after", type=int, default=9, help="last step to run (1-9)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    setups, species = read_setups(), read_species()

    dataset = args.dataset
    if os.path.abspath(os.path.join(cfg["paths"]["out_dir"], dataset)) == os.path.abspath(cfg["paths"]["temp_dir"]):
        parser.error(f"--dataset {dataset} is the temp_dir folder; choose another name")
    rows = read_inputs(dataset)
    print(f"=== {dataset}: {len(rows)} acquisitions")
    if args.stop_after >= 6:
        shutil.rmtree(os.path.join(cfg["paths"]["out_dir"], dataset), ignore_errors=True)
    written = PIPELINES[args.pipeline](cfg, dataset, rows, setups, species, args.stop_after, args.n)
    if not written:
        return
    print(f"  {len(written)} samples written")
    write_metadata_xlsx(os.path.join(cfg["paths"]["out_dir"], dataset))                                     # 9


if __name__ == "__main__":
    main()
