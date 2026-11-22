"""
Step 7. Sample extraction and cropping.

An optional crop of the acquisition (input columns crop_rows 'y0:y1' and crop_cols 'x0:x1';
registered_pair: on the grid of capture 2) is applied first to the cube and the annotation masks.
The sample_rule of the setup (input/metadata/setups.csv) then decides what a sample is:

    per_instance   each annotated part is one sample, cropped to the bounding box of its mask
                   plus margin_px. The sample mask holds only that part.
    per_species    each species in the scene is one sample: the whole (cropped) scene, with the
                   parts of that species and the white reference.

Samples are returned in annotation order (per_species: order of the first part of each species);
this order and the order of the input rows give the sample numbers (step 9).
"""

import numpy as np

from preprocessing.step06_labeling import region_map
from utils.config import LABEL_NAMES


def bbox_with_margin(mask, margin):
    """Bounding box (y0, y1, x0, x1) of the labelled pixels of a scene mask, plus margin."""
    ys, xs = np.nonzero(mask > 0)
    return (max(0, ys.min() - margin), min(mask.shape[0], ys.max() + 1 + margin),
            max(0, xs.min() - margin), min(mask.shape[1], xs.max() + 1 + margin))


def parse_crop(rows, cols, shape):
    """'y0:y1', 'x0:x1' -> (y0, y1, x0, x1); an empty value keeps the whole axis."""
    y0, y1 = (int(v) for v in rows.split(":")) if rows else (0, shape[0])
    x0, x1 = (int(v) for v in cols.split(":")) if cols else (0, shape[1])
    return y0, y1, x0, x1


def crop_acquisition(cube, instances, crop_rows="", crop_cols=""):
    """Cube (H, B, W) and instance masks of one acquisition, cropped to crop_rows / crop_cols."""
    y0, y1, x0, x1 = parse_crop(crop_rows, crop_cols, (cube.shape[0], cube.shape[2]))
    for inst in instances:
        inst["mask"] = inst["mask"][y0:y1, x0:x1]
    return cube[y0:y1, :, x0:x1], instances


def extract_samples(instances, shape, setup):
    """List of samples {species, number, box (y0, y1, x0, x1), mask (cropped region map),
    present_labels (per_instance: the part; per_species: None, taken from the final mask)}."""
    samples = []
    if setup["sample_rule"] == "per_instance":
        margin = int(setup["margin_px"])
        for inst in instances:
            if inst["species"] is None or not inst["mask"].any():
                continue
            y0, y1, x0, x1 = bbox_with_margin(inst["mask"], margin)
            samples.append({"species": inst["species"], "number": inst["number"], "box": (y0, y1, x0, x1),
                            "mask": region_map([inst], shape)[y0:y1, x0:x1],
                            "present_labels": [LABEL_NAMES[inst["region"]]]})
    elif setup["sample_rule"] == "per_species":
        shared = [i for i in instances if i["species"] is None]           # white reference
        for code in dict.fromkeys(i["species"] for i in instances if i["species"]):
            own = [i for i in instances if i["species"] == code]
            numbers = [i["number"] for i in own if i["number"] is not None]
            samples.append({"species": code, "number": numbers[0] if numbers else None, "box": (0, shape[0], 0, shape[1]),
                            "mask": region_map(own + shared, shape), "present_labels": None})
    else:
        raise ValueError(f"Unknown sample_rule {setup['sample_rule']!r} (per_instance or per_species)")
    return samples


def crop_cube(cube, box):
    """The sample's part of an acquisition cube (H, B, W), loaded into memory."""
    y0, y1, x0, x1 = box
    return np.array(cube[y0:y1, :, x0:x1])
