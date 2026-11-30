# Calcium Imaging Pipeline for In Vitro Neuronal Cultures

A device-independent pipeline, built on [CaImAn](https://github.com/flatironinstitute/CaImAn), for detecting neurons and extracting their activity from fluorescence microscopy recordings of in vitro cultures. It is developed as part of a master's dissertation on closed-loop control of neuronal activity, and it is meant to be the offline reference that a real-time system can be compared against.

<p align="center">
  <!-- Replace with your photo, e.g. a correlation image with the detected components -->
  <img src="assets/accepted_comp.png" alt="Overview of the pipeline: detected components over the correlation image" width="700">
</p>
<p align="center"><em>detected components over the correlation image.</em></p>

> **Status:** work in progress. The structure below shows what exists and what is planned. 

## Goals

- Run the same analysis on recordings from different microscopes and cameras, by taking only physical quantities as input (frame rate, pixel size, indicator decay time, cell diameter).
- Make each step inspectable: parameters are built in one place, every fit starts from a fresh model, and each result can be reviewed visually.
- Produce a reference set of neurons, traces and events to benchmark real-time methods.

## Pipeline

1. **Load data**: convert a movie (`.avi`, `.tif`, ...) to a memory-mapped file, optionally using only the first *N* frames and a spatial crop.
2. **Set parameters**: derive CaImAn parameters (`gSig`, `rf`, `stride`, ...) from the frame rate, decay time, pixel size and expected cell diameter.
3. **Fit** a CNMF model (patch-based).
4. **Evaluate components** (SNR, spatial correlation, optional CNN) and tune the thresholds without refitting.
5. **Refit** on the accepted components over the full field of view.
6. **Inspect** components in an interactive window: cropped video, denoised trace `C`, deconvolved signal `S`.
7. **Export** the model, traces and parameters.

Planned: motion correction, event detection with a validated threshold, a graphical interface, and a causal (frame-by-frame) extraction path for closed-loop use.

## Installation

```bash
conda create -n caiman_env -c conda-forge caiman
conda activate caiman_env
pip install pyqt5        # interactive component viewer
```

CaImAn's own installation notes are the reference if anything fails: https://caiman.readthedocs.io

## Quick start

```python
import caiman as cm
from utils import prep

# 1. start a cluster and load the data (first 500 frames while tuning)
images, mmap_path, correlation_image = prep.load_data(
    path='./test_data/video1.avi', n_frames=500, cluster=cluster)

# 2. build the CNMF model from physical units
model = prep.build_model(
    mmap_path, fr=30, decay_time=0.8, dxy=(1.1, 1.1),
    cell_diameter_um=10, cluster=cluster, n_processes=n_processes)

# 3. fit, evaluate, inspect
model.fit(images)
model.estimates.evaluate_components(images, model.params, dview=cluster)
```

The values above are examples. `fr`, `dxy` and `decay_time` should come from your acquisition setup and indicator (see below).

## Input parameters

| Parameter | Meaning | Where to get it |
|---|---|---|
| `fr` | Frame rate (frames per second) | Acquisition timestamps, not the nominal setting |
| `dxy` | Pixel size (µm per pixel) | Camera pixel pitch ÷ total magnification, ideally checked with a calibration slide |
| `decay_time` | Typical transient length (s) | Indicator literature, refined by measuring isolated transients in your data |
| `cell_diameter_um` | Expected cell diameter (µm) | Images of the culture; sets the spatial scale (`gSig`) |

## Repository structure

```
.
├── utils/
│   └── eval.py          # data loading and model construction
|   └── prep.py  
|   └── source_extraction.py  
|   └── visualization.py  
├── test_data/           # sample recordings (not tracked, see below)
├── results/       # figures used in this README
└── README.md
|__ processing_pipeline.ipynb
```



## Notes and known limitations

- Compressed video formats such as `.avi` can introduce artifacts and change intensities. For quantitative analysis, use the original acquisition files (e.g. TIFF stacks) when possible.
- Memory-mapped files are written to CaImAn's temp folder and are not deleted automatically, so clean them up periodically.
- The pretrained CaImAn CNN classifier was trained on two-photon data. Its scores may not be reliable for widefield images, so it is off by default here.
- Event times come from model-based deconvolution and depend on the noise estimate and threshold. They are not spike counts.

## Data

Sample recordings are not included in the repository. Describe here where to obtain them or how to request access.

## Citation and credits

- Giovannucci et al., *CaImAn: An open source tool for scalable calcium imaging data analysis*, eLife, 2019.

## License

To be decided.