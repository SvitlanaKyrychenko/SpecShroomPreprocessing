"""
Step 6. Labeling.

Region values: background 0, cap 1, gills 2, stalk 3, white reference 4. Where regions overlap,
the higher value wins. Pixels with a non-finite or negative reflectance, or a reflectance above
labels.max_valid_reflectance in any band are set to -1 and excluded from all statistics.

Annotation files are read by a reader chosen per acquisition (column annotation_format of
input/acquisitions/<dataset>.csv). Every reader returns:

    image shape (H, W) and a list of instances {"label", "species", "region", "mask", "number"}

    label    the name given in the tool, '<genus>_<epithet>_<part>' (e.g. 'russula_paludosa_cap')
             or 'white_ref'
    species  code in input/metadata/species.csv (e.g. 'RUS_PAL'), None for the white reference
    region   1-4 (see above)
    mask     (H, W) bool
    number   optional sample number (overrides the counting of step 9), else None

Readers:
    labelme      Labelme JSON ('mask', 'polygon' and 'rectangle' shapes; number in the shape's
                 description).
    mask_image   instance PNG(s) + CSV (image, instance, label[, number]). Each PNG holds 0 for
                 unlabelled pixels and 1..N for instances. Works with any tool that exports masks
                 (CVAT, Label Studio, napari, GIMP ...).

To use another tool, write a function path -> (shape, instances) and add it to READERS.
"""

import base64
import csv
import io
import json
import os
import re

import numpy as np
from PIL import Image, ImageDraw

from utils.config import INPUT, LABEL_NAMES

REGION_WORDS = {"cap": 1, "gills": 2, "gils": 2, "gill": 2, "stalk": 3, "stal": 3, "leg": 3, "white": 4}


def fix_label_typos(label):
    """Lower case and the replacements below, applied to every label before it is parsed."""
    label = label.lower().strip()
    for wrong, right in (("gils", "gills"), ("russul_betularum", "russula_betularum"),
                         ("russul__betularum", "russula_betularum"), ("russul_ betularum", "russula_betularum")):
        label = label.replace(wrong, right)
    return label


def label_region(label):
    """'russula_betularum_cap' -> 1. None for labels that are not a region. Whole words are matched
    first (so 'cortinarius_caperatus_stalk' is a stalk), then parts of words ('cap2')."""
    for word in reversed(re.split(r"[\s_\-]+", label)):
        if word in REGION_WORDS:
            return REGION_WORDS[word]
    if "cap" in label:
        return 1
    if "gil" in label:
        return 2
    if "stalk" in label or "stal" in label or "leg" in label:
        return 3
    if "white" in label:
        return 4
    return None


def label_species(label, species):
    """Species code of a label: 'russula_paludosa_cap' -> 'RUS_PAL' (None for the white reference).
    The words before the part name are matched with the scientific names in input/metadata/species.csv."""
    words = [w for w in re.split(r"[\s_\-]+", fix_label_typos(label)) if w]
    words = [w for w in words if w not in REGION_WORDS and w != "ref"]
    if not words:
        return None
    by_name = {"_".join(s["scientific_name"].lower().split()): code for code, s in species.items()}
    code = by_name.get("_".join(words))
    if code is None:
        raise ValueError(f"Label {label!r}: species {' '.join(words)!r} is not in input/metadata/species.csv")
    return code


def instance(label, mask, species, number=None):
    region = label_region(fix_label_typos(label))
    if region is None:
        raise ValueError(f"Label {label!r} names no region (cap, gills, stalk, white_ref)")
    return {"label": label, "species": None if region == 4 else label_species(label, species),
            "region": region, "mask": mask, "number": int(number) if number not in (None, "") else None}


# -------------------------------------------------------------------------------------------
# Readers
# -------------------------------------------------------------------------------------------

def labelme_shape_mask(shape, height, width):
    """Pixels of one Labelme shape as an (H, W) bool mask."""
    mask = np.zeros((height, width), dtype=bool)
    kind = shape.get("shape_type") or "polygon"
    if kind == "mask":
        local = np.array(Image.open(io.BytesIO(base64.b64decode(shape["mask"])))) > 0
        if local.ndim == 3:
            local = local[..., 0]
        x0, y0 = (int(round(v)) for v in shape["points"][0])
        y1, x1 = min(height, y0 + local.shape[0]), min(width, x0 + local.shape[1])
        mask[max(0, y0):y1, max(0, x0):x1] = local[max(0, -y0):y1 - y0, max(0, -x0):x1 - x0]
    elif kind in ("polygon", "rectangle"):
        points = [tuple(p) for p in shape["points"]]
        if kind == "rectangle":
            (xa, ya), (xb, yb) = points
            points = [(xa, ya), (xb, ya), (xb, yb), (xa, yb)]
        image = Image.new("1", (width, height))
        ImageDraw.Draw(image).polygon(points, fill=1, outline=1)
        mask = np.array(image, dtype=bool)
    else:
        raise ValueError(f"Labelme shape type {kind!r} is not supported")
    return mask


def read_labelme(path, species):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    height, width = data["imageHeight"], data["imageWidth"]
    instances = []
    for shape in data["shapes"]:
        if label_region(fix_label_typos(shape["label"])) is None:
            continue                                         # shapes without a region are skipped
        number = (shape.get("description") or "").strip()
        instances.append(instance(shape["label"], labelme_shape_mask(shape, height, width), species,
                                  number if number.isdigit() else None))
    return (height, width), instances


def read_mask_image(path, species):
    """path: the CSV. Its 'image' column names the PNG (relative to the CSV) that holds the instance."""
    folder = os.path.dirname(path)
    images, instances, shape = {}, [], None
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["image"] not in images:
                images[row["image"]] = np.array(Image.open(os.path.join(folder, row["image"])))
                shape = images[row["image"]].shape
            mask = images[row["image"]] == int(row["instance"])
            instances.append(instance(row["label"], mask, species, row.get("number")))
    return shape, instances


READERS = {"labelme": read_labelme, "mask_image": read_mask_image}


def read_annotation(row, species):
    """Instances of one acquisition (row of input/acquisitions/<dataset>.csv); annotation path relative to input/."""
    fmt = row.get("annotation_format") or "labelme"
    if fmt not in READERS:
        raise ValueError(f"Unknown annotation_format {fmt!r}; available: {', '.join(READERS)}")
    return READERS[fmt](os.path.join(INPUT, row["annotation"]), species)


# -------------------------------------------------------------------------------------------
# Region masks
# -------------------------------------------------------------------------------------------

def region_map(instances, shape):
    """Semantic mask (region values) of a set of instances; the higher value wins."""
    mask = np.zeros(shape, dtype=np.int32)
    for inst in instances:
        mask[inst["mask"]] = np.maximum(mask[inst["mask"]], inst["region"])
    return mask


def mark_invalid_pixels(cfg, cube, mask):
    """Set -1 where any band is NaN, +-inf, above the maximum valid reflectance or (mark_negative_invalid)
    negative."""
    lab = cfg["labels"]
    with np.errstate(invalid="ignore"):
        bad = ~np.isfinite(cube) | (cube > lab["max_valid_reflectance"])
        if lab["mark_negative_invalid"]:
            bad |= cube < 0
    mask = mask.astype(np.int32)
    mask[bad.any(axis=1)] = lab["invalid_label"]
    return mask


def present_labels(sample, mask):
    """Per-instance samples list their part; per-species samples every region left in the mask."""
    if sample["present_labels"] is not None:
        return sample["present_labels"]
    return [LABEL_NAMES[v] for v in sorted(set(np.unique(mask).tolist())) if v >= 0]
