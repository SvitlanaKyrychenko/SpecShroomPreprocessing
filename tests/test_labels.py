"""Tests of label parsing and sample numbering.
Run: python -m pytest tests  (or python tests/test_labels.py)"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing.step06_labeling import instance, label_region  # noqa: E402
from preprocessing.step09_data_records import SampleCounter  # noqa: E402

SPECIES = {"RUS_PAL": {"scientific_name": "Russula paludosa"},
           "COR_CAP": {"scientific_name": "Cortinarius caperatus"},
           "RUS_BET": {"scientific_name": "Russula betularum"}}
MASK = np.ones((2, 2), dtype=bool)


def test_labels():
    assert label_region("russula_paludosa_cap") == 1
    assert label_region("cortinarius_caperatus_stalk") == 3      # 'caperatus' must not read as cap
    assert label_region("cap2") == 1
    assert label_region("nothing") is None
    inst = instance("Russul_Betularum_Gils", MASK, SPECIES, "7")    # typos and case are fixed
    assert (inst["species"], inst["region"], inst["number"]) == ("RUS_BET", 2, 7)
    assert instance("white_ref", MASK, SPECIES)["species"] is None


def test_counter():
    c = SampleCounter("my_scans")
    assert c.identifier("RUS_PAL") == "MY_SCANS_RUS_PAL_0001"
    assert c.identifier("RUS_PAL", 5) == "MY_SCANS_RUS_PAL_0005"
    assert c.identifier("COR_CAP") == "MY_SCANS_COR_CAP_0001"
    try:
        c.identifier("RUS_PAL", 1)                                 # 0001 was already counted
    except ValueError:
        return
    raise AssertionError("an ID assigned twice must raise")


if __name__ == "__main__":
    test_labels()
    test_counter()
    print("ok")
