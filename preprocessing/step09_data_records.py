"""
Step 9. Data records.

One HDF5 file per sample (layout: utils/h5.py, attributes: METADATA_COLUMNS) and one metadata.xlsx
per dataset. The cube is stored as (height, bands, width). Region statistics use all pixels
of the region except those marked -1; std uses N in the denominator; absent regions get NaN
spectra and a pixel count of 0.

Identifier: <DATASET>_<GEN>_<SPE>_<NNNN>, e.g. MY_SCANS_RUS_PAL_0007. NNNN counts the samples of
each species in processing order (rows of input/acquisitions/<dataset>.csv top to bottom,
samples of a row in annotation order); the first sample gets 0001. A number given in the
annotation overrides the count.

Where the metadata come from (tables in input/):
    camera header           date, texp, latitude, longitude (keys set per setup)
    acquisitions/<dataset>   date, latitude, longitude when the row gives them (override the header)
    metadata/setups         capture_condition ... reference_white, coor_uncert, gt_labels; latitude
                            and longitude when neither the row nor the header has them
    metadata/species        mushroom_class, taxonomy, finnish_name, poisonous, region, district,
                            biogeographical_region
    computed                height, width, bands, wl, masks, statistics
"""

import os

import numpy as np
import openpyxl

from utils.config import LABEL_NAMES
from utils.h5 import read_h5_fields, write_h5

METADATA_COLUMNS = [
    "identifier_code", "mushroom_class", "capture_condition", "type_environment", "device", "date",
    "height", "width", "bands", "range", "range_value", "wl",
    "texp", "illumination", "illumination_geometry", "reference_white",
    "latitude", "longitude", "coor_uncert", "region", "district", "biogeographical_region",
    "kingdom", "phylum", "class", "order", "family", "genus", "specific_epithet", "finnish_name", "poisonous",
    "GT_labels", "present_labels",
]


class SampleCounter:
    """Sample numbers per species, in processing order."""

    def __init__(self, dataset):
        self.prefix, self.count, self.used = dataset.upper(), {}, set()

    def identifier(self, species, number=None):
        self.count[species] = self.count.get(species, 0) + 1
        identifier = f"{self.prefix}_{species}_{number or self.count[species]:04d}"
        if identifier in self.used:
            raise ValueError(f"{identifier} is assigned twice; check the sample numbers in the annotations")
        self.used.add(identifier)
        return identifier


def label_statistics(cube, mask):
    """Mean and std spectrum and pixel count of every region (rows in LABEL_NAMES order)."""
    pixels = np.moveaxis(cube, 1, -1)                          # (H, W, B)
    mean = np.full((len(LABEL_NAMES), cube.shape[1]), np.nan, dtype=np.float32)
    std = np.full((len(LABEL_NAMES), cube.shape[1]), np.nan, dtype=np.float32)
    count = np.zeros(len(LABEL_NAMES), dtype=np.uint32)
    for value in range(len(LABEL_NAMES)):
        selected = mask == value
        count[value] = selected.sum()
        if count[value]:
            mean[value] = np.nanmean(pixels[selected], axis=0)
            std[value] = np.nanstd(pixels[selected], axis=0)
    return mean, std, count


def write_sample(cfg, dataset, identifier, cube, wl, mask, present, row, setup, header, sp):
    """Write <out_dir>/<dataset>/datacubes/<identifier>.h5. row: line of input/acquisitions/<dataset>.csv,
    setup: line of input/metadata/setups.csv, header: acquisition_metadata() of the capture,
    sp: line of input/metadata/species.csv."""
    mean, std, count = label_statistics(cube, mask)

    def value(key):                         # first found in: input row, camera header, setup
        return row.get(key) or header.get(key) or setup.get(key)

    root = {"identifier_code": identifier, "mushroom_class": sp["scientific_name"],
            "capture_condition": setup["capture_condition"], "type_environment": setup["type_environment"],
            "device": setup["device"], "date": value("date")}
    groups = {
        "cube_metadata": {"height": np.uint32(cube.shape[0]), "width": np.uint32(cube.shape[2]),
                          "bands": np.uint32(cube.shape[1]), "range": np.array(setup["range"], dtype=np.uint8),
                          "range_value": np.array(setup["range_value"], dtype=np.uint32),
                          "wl": wl.astype(np.float32)},
        "acquisition": {"texp": np.float64(header["texp"]), "illumination": setup["illumination"],
                        "illumination_geometry": setup["illumination_geometry"],
                        "reference_white": setup["reference_white"]},
        "location": {"latitude": np.float64(value("latitude")), "longitude": np.float64(value("longitude")),
                     "coor_uncert": np.uint32(setup["coor_uncert"]), "region": sp["region"],
                     "district": sp["district"], "biogeographical_region": sp["biogeographical_region"]},
        "biology": {k: sp[k] for k in ("kingdom", "phylum", "class", "order", "family", "genus", "specific_epithet")}
                   | {"finnish_name": sp["finnish_name"], "poisonous": np.bool_(sp["poisonous"] == "1")},
    }
    path = os.path.join(cfg["paths"]["out_dir"], dataset, "datacubes", identifier + ".h5")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_h5(path, cube, root, groups, mask, setup["gt_labels"], present, mean, std, count)


def cell(name, value):
    """One spreadsheet cell; arrays become comma-separated text, wl rounded to 2 decimals."""
    if isinstance(value, list):
        return ", ".join(value)
    value = np.asarray(value)
    if value.ndim == 0:
        item = value.item()
        return item.decode() if isinstance(item, bytes) else item
    if name == "wl":
        return ", ".join(str(round(float(v), 2)) for v in value)
    return ", ".join(str(v.item()) for v in value)


def write_metadata_xlsx(dataset_dir):
    """<dataset>/metadata.xlsx: one row per .h5 file, copy of its attributes."""
    directory = os.path.join(dataset_dir, "datacubes")
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(["filename"] + METADATA_COLUMNS)
    for name in sorted(n for n in os.listdir(directory) if n.endswith(".h5")):
        fields = read_h5_fields(os.path.join(directory, name))
        sheet.append([name] + [cell(c, fields[c]) for c in METADATA_COLUMNS])
    workbook.save(os.path.join(dataset_dir, "metadata.xlsx"))
