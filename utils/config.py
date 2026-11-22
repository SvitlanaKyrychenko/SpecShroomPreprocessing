"""Configuration, input tables (input/) and paths of intermediate files."""

import csv
import os

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT = os.path.join(REPO, "input")
DEFAULT_CONFIG = os.path.join(INPUT, "config.yaml")
LABEL_NAMES = ["background", "cap", "gills", "stalk", "white_ref"]

# Used where a column of input/metadata/setups.csv is left empty. The capture layout and header keys
# are those of the Specim cameras. File patterns have no extension: <file>.hdr is the ENVI header,
# the binary data is <file>.raw (or .dat, .img, or no extension).
SETUP_DEFAULTS = {
    "capture_file": "{name}",
    "white_file": "WHITEREF_{name}",
    "dark_file": "DARKREF_{name}",
    "header_date": "acquisition date",
    "date_format": "",               # empty: the first yyyy-mm-dd in the header value
    "header_exposure": "tint",
    "header_latitude": "latitude",
    "header_longitude": "longitude",
    "sample_rule": "per_instance",   # per_instance: one sample per annotated part; per_species: one per species
    "margin_px": "0",
}
LIST_COLUMNS = ("range", "range_value", "gt_labels")       # ';'-separated in setups.csv


def load_config(path=DEFAULT_CONFIG):
    """Relative paths in the config are relative to the repository."""
    if not os.path.exists(path):
        raise SystemExit(f"Config not found: {path}\nCreate it from the template: copy templates/input/ "
                         "to input/ (see README, 'Preparing input/') and set the paths in input/config.yaml.")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key, value in cfg["paths"].items():
        if key != "matlab" and value and not os.path.isabs(value):
            cfg["paths"][key] = os.path.join(REPO, value)
    return cfg


def read_table(name):
    """Rows of a CSV file, path relative to input/ (e.g. 'metadata/setups.csv')."""
    with open(os.path.join(INPUT, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_inputs(dataset):
    """input/acquisitions/<dataset>.csv: one row per acquisition, in processing order."""
    return read_table(os.path.join("acquisitions", dataset + ".csv"))


def read_setups():
    """input/metadata/setups.csv as {setup: row}; empty columns get SETUP_DEFAULTS."""
    setups = {}
    for row in read_table(os.path.join("metadata", "setups.csv")):
        for key, default in SETUP_DEFAULTS.items():
            if not row.get(key):
                row[key] = default
        for key in LIST_COLUMNS:
            row[key] = row[key].split(";")
        setups[row["setup"]] = row
    return setups


def read_species():
    """input/metadata/species.csv as {code: row}, code e.g. 'RUS_PAL'."""
    return {row["code"]: row for row in read_table(os.path.join("metadata", "species.csv"))}


def capture_name(capture):
    """'<folder>/<name>' -> '<name>'."""
    return os.path.basename(capture.replace("\\", "/"))


def capture_key(capture):
    """File name of a capture's cached cube: its relative path with / replaced by __."""
    return capture.replace("\\", "/").strip("/").replace("/", "__")


def pair_id(row):
    """Name of a capture pair (cached cubes, homographies)."""
    return f"pair_{capture_name(row['capture_1'])}__{capture_name(row['capture_2'])}"


def temp_path(cfg, *parts):
    """Path inside temp_dir; the parent folder is created."""
    path = os.path.join(cfg["paths"]["temp_dir"], *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path
