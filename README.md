# Hyperspectral preprocessing

This code documents how **SpecShroom** dataset (TODO: link) was build. Its three datasets are produced by:

```bash
python preprocess.py --pipeline single_sensor   --dataset Field_VNIR
python preprocess.py --pipeline single_sensor   --dataset Lab_VNIR
python preprocess.py --pipeline registered_pair --dataset Lab_VNIR_SWIR
```

## What it does

The code turns raw hyperspectral captures (ENVI format) into a dataset of labelled samples: one
HDF5 file per sample with its reflectance cube, region mask, region statistics and metadata, plus
an RGB image per sample and a `metadata.xlsx` per dataset.

| Pipeline | Input per acquisition | Steps |
|---|---|---|
| `single_sensor` | one capture (snapshot camera or line scanner) | 1, 2, 6, 7, 8, 9 |
| `registered_pair` | two captures of the same scene with overlapping spectral ranges, registered and fused into one cube | 1–9 |

## Files

```
preprocess.py              main script: raw captures -> dataset (steps 1-9)
templates/input/           empty templates of every file in input/ (config and tables)
preprocessing/stepNN_*.py  one file per step (see Pipeline)
utils/                     helpers: configuration and tables, ENVI reading, intermediate cubes, HDF5 writing
reference_data/            CIE 1931 2-degree colour-matching functions and D65 (1 nm), for the RGB images
matlab/                    run_fusion.m, calling HS_splice of HyperspectralSplicingCorrection (git submodule)
tests/                     tests of label parsing and sample numbering

input/                     input data (see "Preparing input/")
output/                    all outputs of the scripts
  temp/                    intermediate results of steps 2-4
    reflectance/           <capture>.npy + <capture>_wl.npy: reflectance cube and wavelengths (step 2)
    registered/            <pair>.npy + <pair>_wl.npy: capture 1 on the grid of capture 2 (step 3)
    fused/                 <pair>.npy + <pair>_wl.npy: fused cube; <pair>_in.mat, _out.mat: MATLAB input and output (step 4)
    homographies.json      homography H of every pair (step 3)
  <dataset>/               the resulting dataset
    datacubes/<ID>.h5      one file per sample: cube, region mask, region statistics, metadata
    png/<ID>.png           RGB image of each sample
    metadata.xlsx          one row per sample, with its metadata attributes
```

## Setup

```bash
git clone --recurse-submodules <this repository>
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # Linux/macOS: .venv/bin/pip
```

MATLAB (written for R2021b) with the Curve Fitting Toolbox is needed only for the `registered_pair`
pipeline, to fuse the spectra of the two cameras (step 4). `single_sensor` runs on Python alone.

## Preparing `input/`

`templates/input/` contains every file that `input/` needs: the config and the tables, each with
its column names and a few example rows. Copy it into `input/`, then
replace the example rows with your own data:

```bash
cp -r templates/input/. input/                     # PowerShell: Copy-Item templates/input/* input -Recurse
```

```
input/
  config.yaml                        paths and processing parameters
  raw/                               optional: the raw captures (default paths.raw_root)
  white_references/white_tile.csv    measured reflectance of a white tile (one per tile)
  metadata/species.csv               one row per species
  metadata/setups.csv                one row per acquisition setup
  labels/mask_image_annotation.csv   annotation in the mask_image format (one per acquisition)
  acquisitions/single_sensor.csv     table for a single_sensor dataset   } rename to <dataset>.csv,
  acquisitions/registered_pair.csv   table for a registered_pair dataset } one per dataset
```

The sections below explain how to fill in each file. Delete the templates you do not use, and
delete every example row you do not replace: each row of an acquisition table is processed.

Most of the values in the tables become metadata of the result dataset
(`output/<dataset>/datacubes/*.h5`) and `output/<dataset>/metadata.xlsx`). The column
*In the result dataset as* gives the name they get there; empty means the value is only used
during processing. *Type*: a *list* holds several values separated by `;` (e.g. `400;1000`); a
*path* is written with `/` and relative to the folder given in the description; empty cells of
optional columns are allowed.

### 1. `config.yaml`

Where the data is and how it is processed. One file is used by every run.

Set `paths.raw_root` to the folder that holds the captures (or put them in `input/raw/`). The
processing parameters are explained in the file.

### 2. `white_references/<tile>.csv`

Needed to turn the raw camera signal into reflectance (step 2). One file per white tile, reused by
every setup that uses that tile.

| Column | Type | Description |
|---|---|---|
| `wavelength_nm` | number | Wavelength in nm |
| `reflectance` | number | Measured reflectance of the tile (0–1) |

### 3. `metadata/species.csv`

The biological information attached to every sample, and the species code of the sample IDs.
One row per species, reused by all samples of that species.

| Column | Type | Description | In the result dataset as |
|---|---|---|---|
| `code` | text | `GEN_SPE`, the first three letters of the genus and of the epithet (e.g. `RUS_PAL`) | part of `identifier_code` |
| `scientific_name` | text | e.g. `Russula paludosa` | `mushroom_class` |
| `finnish_name` | text | Common name | `finnish_name` |
| `kingdom`, `phylum`, `class`, `order`, `family`, `genus`, `specific_epithet` | text | Taxonomy | same names |
| `poisonous` | `0` / `1` | `1` or `0` | `poisonous` |
| `region`, `district`, `biogeographical_region` | text | Where the species was collected | same names |

### 4. `metadata/setups.csv`

Everything that is the same for all acquisitions made the same way: camera, light, white tile,
how a capture is stored, and what counts as one sample. One row per setup, reused by many
acquisitions.

| Column | Type | Description | In the result dataset as |
|---|---|---|---|
| `setup` | text | Name of the setup, used in the `setup` column of the acquisition tables | |
| `capture_condition` | text | e.g. `controlled`, `uncontrolled` | `capture_condition` |
| `type_environment` | text | e.g. `lab`, `forest` | `type_environment` |
| `device` | text | Camera name | `device` |
| `range` | list of `0` / `1` | One flag per spectral range, 1 = covered (e.g. `1;0`) | `range` |
| `range_value` | list of integers | Limits of the ranges in nm (e.g. `400;1000`) | `range_value` |
| `illumination` | text | e.g. `2 halogen lamps` | `illumination` |
| `illumination_geometry` | text | e.g. `bilateral 45°/0°` | `illumination_geometry` |
| `reference_white` | text | Name of the white tile | `reference_white` |
| `white_reference_file` | path | The tile's file, relative to `input/` (e.g. `white_references/white_tile.csv`) | |
| `coor_uncert` | integer | Uncertainty of the position in m | `coor_uncert` |
| `latitude`, `longitude` | number | Optional: used when neither the acquisition row nor the camera header gives them | `latitude`, `longitude` |
| `gt_labels` | list of text | Region names, by region value (e.g. `background;cap;gills;stalk;white_ref`) | `GT_labels` |
| `sample_rule` | `per_instance` / `per_species` | `per_instance` (default): one sample per annotated part; `per_species`: one sample per species in the scene | |
| `margin_px` | integer | `per_instance`: pixels added around each part's bounding box (default 0) | |

#### Camera file layout (last columns of `setups.csv`)

Every capture must be an ENVI file: a text header (`.hdr`) plus a binary data file, with the bands
stored in any of the ENVI layouts (BIL, BSQ or BIP). Beyond that, cameras save a capture in
different ways: the files have different names, the white and dark references are stored
differently, and the header uses different names and date formats for the same information.
These columns tell the code how your camera does it, so the files do not have to be renamed.
Leave them empty for Specim cameras; the defaults describe the Specim layout:

```
<folder>/                          capture_1 in the acquisition table: <folder>/<name>
  <name>.hdr, <name>.raw           the capture: header and data
  WHITEREF_<name>.hdr, .raw        white reference, recorded with the capture
  DARKREF_<name>.hdr, .raw         dark reference, recorded with the capture
```

and in `<name>.hdr`, lines such as:

```
acquisition date = DATE(yyyy-mm-dd): 2023-08-28
tint = 24
latitude = 60.1699
longitude = 24.9384
```

In the file columns, `{name}` stands for the `<name>` of the capture, and files are given without
extension: `.hdr` is added for the header, and the data file is found as `.raw`, `.dat`, `.img`
or a file without extension. Write the header line names in lower case.

| Column | Type | Default | Description | In the result dataset as |
|---|---|---|---|---|
| `capture_file` | text pattern | `{name}` | Name of the capture's files in `<folder>` | |
| `white_file`, `dark_file` | text pattern | `WHITEREF_{name}`, `DARKREF_{name}` | Names of the white and dark reference files in `<folder>` (or give their paths per acquisition with `white_capture` / `dark_capture`) | |
| `header_date` | text | `acquisition date` | Name of the header line with the acquisition date | `date` |
| `date_format` | text | first `yyyy-mm-dd` in the line | How the date is written, as a [strptime format](https://docs.python.org/3/library/datetime.html#format-codes); e.g. `%d-%m-%Y` for `28-08-2024` (Specim IQ) | |
| `header_exposure` | text | `tint` | Name of the header line with the exposure time of one frame, in ms (Specim calls it integration time, `tint`); saved as `texp` | `texp` |
| `header_latitude`, `header_longitude` | text | `latitude`, `longitude` | Names of the header lines with the GPS position; lines that are missing are skipped | `latitude`, `longitude` |

Example: a camera that saves `scan.hdr` + `scan.dat`, the references as `scan_white` and `scan_dark`,
and writes `date = 2024/08/28` and `exposure = 24` in the header, needs `white_file` =
`{name}_white`, `dark_file` = `{name}_dark`, `header_date` = `date`, `date_format` = `%Y/%m/%d`
and `header_exposure` = `exposure`; `capture_file` stays empty.

In a `registered_pair`, the date, exposure time and GPS position are read from the header of
capture 2 only; the header of capture 1 is not used for them.

### 5. `labels/`: annotations

Marks which pixels belong to which mushroom part; the samples are cut out from these marks.
One file per acquisition.

Each part is labelled `<genus>_<epithet>_<part>`, where the genus and epithet are those of a
`scientific_name` in `species.csv` and the part is `cap`, `gills` or `stalk`
(e.g. `russula_paludosa_cap`); the white reference is labelled `white_ref`. Annotations cover the
full capture; for `registered_pair` they are on the image of capture 1 (or of capture 2 with
`annotation_grid` = `capture_2`).

Two formats are read (`annotation_format` in the acquisition table):

- **`labelme`**: a [Labelme](https://github.com/wkentaro/labelme) JSON. `mask`, `polygon` and
  `rectangle` shapes are read; a number in the shape's description is the sample number.
- **`mask_image`**: a CSV (template `mask_image_annotation.csv`) plus the PNG(s) it names. Each PNG
  has the size of the capture: 0 = unlabelled, 1…N = instance.

  | Column | Type | Description |
  |---|---|---|
  | `image` | path | PNG file, relative to the CSV |
  | `instance` | integer | Pixel value of the instance in that PNG |
  | `label` | text | Label of the instance (see above) |
  | `number` | integer | Optional: sample number (see *Sample IDs*) |

**Another format.** Add a function to `preprocessing/step06_labeling.py` that takes `(path, species)`
and returns `(image shape, instances)`, using `instance(label, mask, species, number)`, and add it
to `READERS`. The steps after step 6 only use the returned instances.

### 6. `acquisitions/<dataset>.csv`

The list of what to process: links each acquisition to its capture(s), annotation and setup.
One file per dataset, one row per acquisition. The rows are processed from top to bottom, and the
sample numbers are counted in that order.

Choose a name for your dataset, e.g. `my_scans`, and name the table after it:
`acquisitions/my_scans.csv` (from the template `single_sensor.csv` or `registered_pair.csv`).
The same name is then used in three places:

- you pass it to the script: `python preprocess.py ... --dataset my_scans`
- the results are written to `output/my_scans/`
- every sample ID starts with it in capitals: `MY_SCANS_RUS_PAL_0001`

Any name works except `temp`, which is the folder of the intermediate results.

| Column | Type | Pipeline | Description | In the result dataset as |
|---|---|---|---|---|
| `capture_1` | path | both | Capture path relative to `paths.raw_root`, **without extension**: `<folder>/<name>`, where `<name>.hdr` is the ENVI header | |
| `capture_2` | path | `registered_pair` | The second camera's capture, same form. It must cover the longer wavelengths | |
| `annotation` | path | both | Annotation file, relative to `input/` (e.g. `labels/my_scans/scan_0400.json`) | |
| `annotation_format` | `labelme` / `mask_image` | both | `labelme` (default) or `mask_image` | |
| `annotation_grid` | `capture_1` / `capture_2` | `registered_pair` | Image the annotations were made on: `capture_1` (default; masks are moved onto the grid of capture 2 with H) or `capture_2` | |
| `setup` | text | both | Name of a row in `metadata/setups.csv` | |
| `crop_rows`, `crop_cols` | range `start:end` | both | Optional: use only rows `y0:y1` and columns `x0:x1` of the capture (`registered_pair`: of capture 2); empty = all | |
| `date`, `latitude`, `longitude` | date `yyyy-mm-dd`, number, number | both | Optional: replace the values from the camera header | `date`, `latitude`, `longitude` |
| `white_capture`, `dark_capture` | path | `single_sensor` | Optional: explicit `<folder>/<name>` of the white or dark reference | |

The other attributes of the sample files are computed: `identifier_code`, `height`, `width`, `bands`,
`wl`, `GT_mask`, `present_labels` and the region statistics.

### Sample IDs

IDs are `<DATASET>_<GEN>_<SPE>_<NNNN>`, e.g. `MY_SCANS_RUS_PAL_0007`. `NNNN` counts the samples of
each species in processing order: rows of the acquisition table from top to bottom, and the samples
of one row in annotation order. The first sample gets `0001`. A `number` in the annotation (the
Labelme shape description, or the `number` column) replaces the count.

## Running

```bash
python preprocess.py --pipeline single_sensor --dataset my_scans                  # all steps
python preprocess.py --pipeline single_sensor --dataset my_scans --n 5            # first 5 samples
python preprocess.py --pipeline registered_pair --dataset my_pairs --stop-after 3 # up to registration, no MATLAB
python -m pytest tests                                                           # or: python tests/test_labels.py
```

The results of steps 2–4 are cached in `output/temp/`; a re-run reads them from there. Deleting a
cached cube makes the next run compute it again. A run that reaches step 6 first deletes
`output/<dataset>/`.

## Pipeline

1. **Input and band selection.** The bands inside `band_selection.capture_1` and `band_selection.capture_2` are kept (defaults 400–1000 nm and 980–2400 nm).
2. **White and dark correction.** ρ = ρ_white · (Raw − Raw_dark) / (Raw_white − Raw_dark). The white and dark references are averaged over their lines. ρ_white is the measured tile reflectance, linearly interpolated onto the camera bands.
3. **Spatial registration** (`registered_pair`). The bands nearest `registration.capture_1_band_nm` / `capture_2_band_nm` are used to estimate a homography H: SIFT keypoints, brute-force matching, Lowe ratio test, RANSAC. Every band of capture 1 is then warped onto the grid of capture 2 (bilinear interpolation, pixels outside = 0). H is stored in `output/temp/homographies.json`.
4. **Spectral fusion** (`registered_pair`). Logistic splicing correction (Grillini et al. 2023), using the MATLAB function `HS_splice`. `fusion.move_factor` (0 to 1) sets which spectrum is rescaled: 0 rescales only capture 1 to capture 2, 1 only capture 2 to capture 1, and 0.5 moves both to their mean. The fused cube is float64.
5. **Registration validation** (`registered_pair`). SSIM and mutual information between the band of capture 1 (read from the fused cube) and the band of capture 2 nearest `registration_validation.capture_1_band_nm` / `capture_2_band_nm`, per pair and averaged over the pairs.
6. **Labeling.** The annotation file of each acquisition is read into a list of instances. Region values: background 0, cap 1, gills 2, stalk 3, white reference 4. Pixels that are NaN, ±inf, negative or above `labels.max_valid_reflectance` in any band become −1 (`labels.mark_negative_invalid: false` keeps negative values).
7. **Sample extraction and cropping.** If the row gives `crop_rows`/`crop_cols`, the acquisition is cropped to them first. The setup's sample rule then sets what one sample is:
   - `per_instance`: one sample per annotated part, cropped to its bounding box plus `margin_px`.
   - `per_species`: one sample per species in the scene, keeping the whole scene.
8. **RGB image generation.** CIE 1931 2° observer under D65, then XYZ → linear sRGB → clip → sRGB transfer function.
9. **Data records.** One HDF5 file per sample plus `metadata.xlsx`. Region statistics exclude the −1 pixels and compute the std with N in the denominator.

## Credits

- Logistic splicing correction: F. Grillini, J.-B. Thomas, S. George, *Logistic splicing correction for VNIR–SWIR reflectance imaging spectroscopy*, Optics Letters 48(2), 2023. Code: federigr/HyperspectralSplicingCorrection.
- Labelme (K. Wada).

## License

MIT, see `LICENSE`.
