# Eye-Tracking Pipeline for Unilateral Spatial Neglect (USN)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21862296.svg)](https://doi.org/10.5281/zenodo.21862296)

Pipeline for processing and analyzing eye-tracking recordings from patients with
unilateral spatial neglect (USN) following stroke or brain tumor resection.

Developed as part of the **aPA-NEGLECT** study (prismatic adaptation and USN),
Geneva University Hospitals (HUG).

## What it does

- Extracts and pre-processes video frames (ffmpeg)
- Automatically detects stimulus images via image recognition (ORB + RANSAC)
- Applies an I-VT fixation filter (Tobii-style parameters)
- Computes visuo-spatial asymmetry indices (left/right bias, first fixation)
- Generates scanpaths (per image and global)
- Exports results as CSV and JSON

## Requirements

- Python 3.9+
- ffmpeg / ffprobe
- Python packages: `pandas`, `numpy`, `opencv-python`, `matplotlib`

```bash
pip install pandas numpy opencv-python matplotlib
```

> Developed and tested on macOS. The ffmpeg path and the matplotlib backend
> (`MacOSX`) are currently hardcoded and may need adjusting on Windows or
> Linux.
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
python eyetracking_pipeline_usn.py
```

The script processes each session, automatically skips sessions already present
in the output CSV, and saves results incrementally (CSV, JSON, scanpath images).

## Outputs

- `resultats_eyetracking_v3.csv` — per-image and per-session fixation counts
  (left/right), asymmetry bias, and first-fixation side/coordinates
- `fixations_detaillees_v3.json` — detailed fixations (coordinates, duration, ROI)
- `scanpaths_v3/` — eye-movement trajectory visualizations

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

If you use this pipeline, please cite the archived version on Zenodo:

> Hamed, I. (2026). Eye-Tracking Pipeline for Unilateral Spatial Neglect (USN)
> Assessment (Version v1.0.0) [Computer software]. Zenodo.
> https://doi.org/10.5281/zenodo.21862296

See also `CITATION.cff`.

## License

Distributed under the [MIT License](LICENSE) © 2026 Isdihar Hamed, HUG.

## Contact

Isdihar Hamed — Service of Neurology, Geneva University Hospitals, Geneva, Switzerland
