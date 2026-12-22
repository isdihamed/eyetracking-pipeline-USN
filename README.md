# Eye-Tracking Pipeline for Unilateral Spatial Neglect (USN)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25524133.svg)](https://doi.org/10.5281/zenodo.25524133)

Pipeline for processing and analyzing eye-tracking recordings from patients with
unilateral spatial neglect (USN) following stroke or brain tumor resection.

Developed as part of the **aPA-NEGLECT** study (prismatic adaptation and USN),
Geneva University Hospitals (HUG).

## What it does

- Reads the scene-video frames with OpenCV
- Synchronises gaze and video using the scene-video timestamps (`vts` records)
- Automatically detects stimulus images via image recognition (ORB + RANSAC)
- Applies an I-VT fixation filter (Tobii-style parameters)
- Computes visuo-spatial asymmetry indices (left/right bias, first fixation)
- Generates scanpaths (per image and global)
- Exports results as CSV and JSON

## Requirements

- Python 3.9+
- Python packages: `pandas`, `numpy`, `opencv-python`, `matplotlib`

```bash
pip install pandas numpy opencv-python matplotlib
```

> Developed and tested on macOS. The matplotlib backend (`MacOSX`) is currently
> hardcoded and needs adjusting on Windows or Linux.
>
> Code comments and console output are in French, reflecting the original
> development context; the module docstring and this README are in English.

## Expected data structure

```
root_folder/
├── images_reference/          # image1.png ... image10.png
├── APA001_condition1/
│   ├── livedata.json.gz
│   └── fullstream.mp4
├── APA001_condition2/
│   └── ...
```

## Usage

```bash
python eyetracking_pipeline_usn.py              # all sessions not yet processed
python eyetracking_pipeline_usn.py APA10_pre    # one session only
```

The script processes each session, automatically skips sessions already present
in the output CSV, and saves results incrementally (CSV, JSON, scanpath images).

## Outputs

- `resultats_eyetracking_v5.csv` — per-image and per-session fixation counts
  (left/right), asymmetry measures, first-fixation side/coordinates, and gaze
  data quality (`n_samples`, `pct_valid`)
- `fixations_detaillees_v5.json` — detailed fixations (coordinates, duration,
  ROI, number of samples, longest gap between samples)
- `scanpaths_v5/` — eye-movement trajectory visualizations

Fixations in the central zone are saved in the JSON file but are not counted in
`fix_total`. The two asymmetry measures have opposite signs: `bias` (per image)
is (right − left) / total, whereas `index_asymetrie` (per session) is
(left − right) / total.

## Changes in v2.0.0

Fixation detection and gaze-video synchronisation were corrected, so results
may differ from those obtained with v1.0.0. Main changes:

- Gaze-video synchronisation now uses the scene-video timestamps (`vts`)
- A fixation is cut when the gaze signal is missing for more than 75 ms
- Gaze samples flagged invalid by the eye tracker are treated as missing data
- Fixations are detected on all gaze samples; those centred outside the picture
  are removed afterwards
- Adjacent fixations are merged before those shorter than 60 ms are discarded
- Picture onsets and offsets are refined frame by frame
- ffmpeg is no longer needed

The full list is in the docstring of `eyetracking_pipeline_usn.py`, where v11,
v12 and v13 are internal development versions (v2.0.0 corresponds to v13).

## Limitations

Tablet localization is semi-automatic: the tablet corners are identified via
manual annotation at the start and end of each stimulus presentation. For
each individual gaze sample, corner positions are estimated by linear
interpolation between these two reference points, and a homography matrix
(`cv2.findHomography`) is recomputed at that timestamp to project the gaze
sample into the stimulus image's reference frame. Manual re-annotation is
available when a between-frame shift is visually detected during the
verification step.

## Citation

If you use this pipeline, please cite the version you used:

> Hamed, I. (2026). Eye-Tracking Pipeline for Unilateral Spatial Neglect (USN)
> Assessment (Version v2.0.0) [Computer software]. Zenodo.
> https://doi.org/10.5281/zenodo.25524133

The previous version, v1.0.0, is archived at
https://doi.org/10.5281/zenodo.21862296.

See also `CITATION.cff`.

## License

Distributed under the [MIT License](LICENSE) © 2026 Isdihar Hamed, HUG.

## Contact

Isdihar Hamed — Service of Neurology, Geneva University Hospitals, Geneva, Switzerland
