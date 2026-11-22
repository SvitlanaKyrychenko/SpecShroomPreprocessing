"""Writing and reading sample files (.h5)."""

import h5py
import numpy as np

GROUPS = ("cube_metadata", "acquisition", "location", "biology")


def write_h5(path, cube, root, groups, mask, gt_labels, present_labels, mean, std, count):
    """
    root: root attributes; groups: {group name: attributes} for the four metadata groups.
    The cube is stored as (height, bands, width), gzip level 4.
    """
    string = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w", track_order=True) as f:
        for key, value in root.items():
            f.attrs.create(key, value, dtype=string)
        f.create_dataset("cube", data=cube, compression="gzip", compression_opts=4)
        for name in GROUPS:
            group = f.create_group(name)
            for key, value in groups[name].items():
                if isinstance(value, str):
                    group.attrs.create(key, value, dtype=string)
                else:
                    group.attrs[key] = value
        masks = f.create_group("labels/masks")
        masks.create_dataset("GT_mask", data=mask.astype(np.int32))
        masks.create_dataset("GT_labels", data=np.array(gt_labels, dtype=object), dtype=string)
        masks.create_dataset("present_labels", data=np.array(present_labels, dtype=object), dtype=string)
        stats = f.create_group("labels/statistics")
        stats.create_dataset("spectra_mean", data=mean)
        stats.create_dataset("spectra_std", data=std)
        stats.create_dataset("pixels_averaged", data=count)


def read_h5_fields(path):
    """All attributes and the label-name datasets of one file as a flat dict."""
    with h5py.File(path, "r") as f:
        fields = dict(f.attrs)
        for group in GROUPS:
            fields.update(f[group].attrs)
        for name in ("GT_labels", "present_labels"):
            fields[name] = [v.decode() if isinstance(v, bytes) else v for v in f["labels/masks"][name][()]]
    return fields
