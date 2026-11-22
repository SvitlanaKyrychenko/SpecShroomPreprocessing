"""Reading ENVI captures (.hdr + binary data), with a configurable capture layout."""

import os
import re
from datetime import datetime

import numpy as np

ENVI_DTYPES = {1: np.uint8, 2: np.int16, 3: np.int32, 4: np.float32, 5: np.float64,
               12: np.uint16, 13: np.uint32, 14: np.int64, 15: np.uint64}
DATA_EXTENSIONS = (".raw", ".dat", ".img", "")


def read_envi_header(hdr_path):
    """Fields of an ENVI .hdr file as a dict of strings (wavelength as an array)."""
    with open(hdr_path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    header = {}
    for m in re.finditer(r"(?ms)^\s*([^=\n]+?)\s*=\s*(\{.*?\}|[^\n]*)", text):
        header[m.group(1).strip().lower()] = m.group(2).strip()
    if "wavelength" in header:
        values = re.split(r"[,\s]+", header["wavelength"].strip("{}").strip())
        header["wavelength"] = np.array([float(v) for v in values if v])
    return header


def read_envi(directory, name):
    """Memory-map <name>.hdr + <name>.raw (.dat, .img). Returns the cube as (lines, bands, samples)
    and the wavelengths."""
    header = read_envi_header(os.path.join(directory, name + ".hdr"))
    lines, bands, samples = int(header["lines"]), int(header["bands"]), int(header["samples"])
    data = next((os.path.join(directory, name + e) for e in DATA_EXTENSIONS
                 if os.path.isfile(os.path.join(directory, name + e))), None)
    if data is None:
        raise FileNotFoundError(f"No data file next to {os.path.join(directory, name)}.hdr")
    raw = np.memmap(data, mode="r", dtype=ENVI_DTYPES[int(header["data type"])],
                    offset=int(header.get("header offset", 0)))
    interleave = header["interleave"].lower()
    if interleave == "bil":
        cube = raw.reshape(lines, bands, samples)
    elif interleave == "bsq":
        cube = raw.reshape(bands, lines, samples).transpose(1, 0, 2)
    elif interleave == "bip":
        cube = raw.reshape(lines, samples, bands).transpose(0, 2, 1)
    else:
        raise ValueError(f"Unknown interleave {interleave!r} in {name}.hdr")
    return cube, header["wavelength"]


def capture_files(raw_root, capture, setup, white_capture="", dark_capture=""):
    """
    (directory, name) of the data, white reference and dark reference of one capture.
    capture: '<folder>/<name>' relative to raw_root, as in input/acquisitions/<dataset>.csv. The white and dark
    files follow the setup's patterns (default: WHITEREF_<name>, DARKREF_<name> in the same folder)
    unless white_capture / dark_capture give their own '<folder>/<name>'.
    """
    directory, name = os.path.split(os.path.join(raw_root, capture))

    def locate(pattern, explicit):
        if explicit:
            return os.path.split(os.path.join(raw_root, explicit))
        return os.path.split(os.path.join(directory, pattern.format(name=name)))

    return {"data": locate(setup["capture_file"], ""),
            "white": locate(setup["white_file"], white_capture),
            "dark": locate(setup["dark_file"], dark_capture)}


def parse_date(value, date_format):
    """ISO date (yyyy-mm-dd) from a header value. Empty format: the first yyyy-mm-dd in the value
    (line scanners: 'DATE(yyyy-mm-dd): 2023-08-28'); otherwise strptime (Specim IQ: '%d-%m-%Y')."""
    if not date_format:
        return re.search(r"\d{4}-\d{2}-\d{2}", value).group(0)
    return datetime.strptime(value.strip(), date_format).strftime("%Y-%m-%d")


def acquisition_metadata(directory, name, setup):
    """Date, exposure time and GPS position written by the camera into the ENVI header; the
    header keys come from the setup (Specim defaults: acquisition date, tint, latitude, longitude)."""
    header = read_envi_header(os.path.join(directory, name + ".hdr"))
    meta = {"date": parse_date(header.get(setup["header_date"], ""), setup["date_format"]),
            "texp": float(header[setup["header_exposure"]])}
    for key in ("latitude", "longitude"):
        if setup["header_" + key] in header:
            meta[key] = float(header[setup["header_" + key]])
    return meta
