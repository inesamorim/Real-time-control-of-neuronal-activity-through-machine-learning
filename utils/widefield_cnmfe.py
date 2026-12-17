"""3D synthetic movies and source extraction (CNMF-E and OnACID).

Spatial counterpart of ``trace_construction``: traces are placed on 2D
footprints to build a movie (``Y = A*C + B + E``), then CaImAn extracts the
sources again so the result can be compared with the known truth.

Sections:
    1. 1-photon widefield movies (out-of-focus background) and CNMF-E.
    2. Benchmarks and parameter sweeps for CNMF-E.
    3. 2D movies and OnACID (online processing, per-frame latency).

Needs CaImAn (``conda activate caiman``).
"""
import os
import time
import uuid

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
import tifffile

import caiman as cm
from caiman.source_extraction.cnmf import params
from caiman.source_extraction.cnmf.cnmf import CNMF
from caiman.source_extraction.cnmf.online_cnmf import OnACID
from caiman.summary_images import correlation_pnr

from pathlib import Path
import h5py
import scipy.io as sio


from .trace_construction import make_kernel, make_spike_train, samples_per_frame, spike_frames
from .spike_deconvolution_baseline import plot_single_heatmap, plot_summary_grid  # noqa: F401  (re-exported heatmap helpers)

CAIMAN_AVAILABLE = True  # kept for the checks inside the runners


# ===================== 1. 1-photon widefield movies and CNMF-E ================

def generate_1p_widefield_movie(
    fov_size=(128, 128),
    num_neurons=30,
    soma_radius=8.0,
    dur_s=50.0,
    fr_hz=20.0,
    snr=8.0,
    f0=1000.0,
    amplitude=0.5,
    firing_rate_hz=1.0,
    bg_out_of_focus_weight=1.5,
    use_photobleaching=False,
    bleach_tau_s=150.0,
    seed=42,
    late_onset_frac = 0.4,
    late_onset_window = (550, 1500),
    start_frames = None,
    return_components=False,
    # --- Saving options ---
    save_dir=None,
    save_name=None,
    save_meta=True,
    mask_bin_thr=0.2,
):
    """
    Synthesizes 1P Widefield movie matrix Y = A*C + B_1P + E.
    If return_components=True, also returns intermediate stages for progressive visualization.
    """
    rng = np.random.default_rng(seed)
    d1, d2 = fov_size
    T = int(dur_s * fr_hz)

    h, tau_r = make_kernel(tau_d_ms=97.2, t_peak_ms=24.8)

    # Determine per-neuron onset frames
    if start_frames is None:
        start_frames = np.zeros(num_neurons, dtype=int)
        n_late = int(round(num_neurons * late_onset_frac))
        if n_late > 0:
            low, high = late_onset_window
            high = min(high, max(low + 1, T - int(5 * fr_hz)))  # leave >=5s of activity
            start_frames[-n_late:] = np.sort(rng.integers(low, high, size=n_late))
            print(f"Late-onset neurons (n={n_late}) start at frames: {start_frames[-n_late:]}")
    else:
        start_frames = np.asarray(start_frames, dtype=int)

    # Optional: Photobleaching
    t_sec = np.arange(T) / fr_hz
    if use_photobleaching and bleach_tau_s is not None and bleach_tau_s > 0:
        bleach_factor = np.exp(-t_sec / bleach_tau_s)
    else:
        bleach_factor = np.ones(T)

    # 1. Spatial Footprints A_gt (Peak normalized so center = 1.0)
    A_gt = np.zeros((d1 * d2, num_neurons))
    centers = rng.uniform(20, min(d1, d2) - 20, size=(num_neurons, 2))
    sigma = soma_radius / 2.0

    x_grid, y_grid = np.meshgrid(np.arange(d1), np.arange(d2))
    for k in range(num_neurons):
        cx, cy = centers[k]
        dist_sq = (x_grid - cx) ** 2 + (y_grid - cy) ** 2
        spatial = np.exp(-dist_sq / (2 * sigma**2))
        spatial /= np.max(spatial)  # Peak normalization
        A_gt[:, k] = spatial.ravel()

    # 2. Temporal Traces C_gt
    C_gt = np.zeros((num_neurons, T))
    ground_truth_spikes = {}
    noise_sd = f0 * amplitude / snr

    for k in range(num_neurons):
        sf_k = int(start_frames[k])
        spikes = make_spike_train(firing_rate_hz, dur_s, rng, start_frame=sf_k, fr_hz=fr_hz)
        # spikes = make_spike_train(firing_rate_hz, dur_s, rng, start_frame=0, fr_hz=fr_hz)
        calcium = np.convolve(spikes.astype(float), h)[: len(spikes)]
        spf = samples_per_frame(fr_hz)
        n_f = len(calcium) // spf
        c_frame = calcium[: n_f * spf].reshape(n_f, spf).mean(axis=1)
        c_frame = c_frame[:T]

        C_gt[k, : len(c_frame)] = c_frame * amplitude * f0
        sf, _ = spike_frames(spikes, fr_hz)
        ground_truth_spikes[k] = np.unique(sf[sf < T])

    # 3. 1P Out-of-Focus Background Model (B_1P)
    static_bg_map = f0 * (1.0 + 0.3 * np.sin(np.pi * x_grid / d1) * np.cos(np.pi * y_grid / d2))

    # Apply photobleaching to neuronal signal
    c_gt_movie = C_gt * bleach_factor[np.newaxis, :]
    signal_movie_flat = A_gt @ c_gt_movie
    signal_movie_3d = signal_movie_flat.reshape((d1, d2, T), order="F")

    out_of_focus_bg_3d = np.zeros_like(signal_movie_3d)
    for t in range(T):
        blurred_frame = gaussian_filter(signal_movie_3d[:, :, t], sigma=20.0)
        out_of_focus_bg_3d[:, :, t] = (
            static_bg_map * bleach_factor[t] + bg_out_of_focus_weight * blurred_frame
        )

    B_1P_flat = out_of_focus_bg_3d.reshape((d1 * d2, T), order="F")

    # 4. Observation Noise E
    E = rng.normal(0, noise_sd, size=(d1 * d2, T))

    # Combined 1P Movie Matrix: Y = A*C + B_1P + E
    Y_flat = signal_movie_flat + B_1P_flat + E
    Y_movie = Y_flat.reshape((d1, d2, T), order="F")

    # Optional: Save to disk in SUNS format (+ optional GT metadata)
    if save_dir is not None:
        save_root = Path(save_dir)
        dir_data = save_root / "data"
        dir_masks = save_root / "GT Masks"
        dir_data.mkdir(parents=True, exist_ok=True)
        dir_masks.mkdir(parents=True, exist_ok=True)

        name = save_name or f"syn_1p_n{num_neurons}_snr{snr:g}_seed{seed}"

        # Movie as (T, d1, d2) float32 at root of .h5
        h5_path = dir_data / f"{name}.h5"
        with h5py.File(h5_path, "w") as f:
            f.create_dataset("mov", data=np.moveaxis(Y_movie, -1, 0).astype(np.float32))

        # Binary GT masks as (num_neurons, d1, d2) uint8 in FinalMasks_*.mat
        masks = np.zeros((num_neurons, d1, d2), dtype=np.uint8)
        for k in range(num_neurons):
            fp = A_gt[:, k].reshape((d1, d2), order="F")
            if fp.max() > 0:
                masks[k] = (fp > mask_bin_thr * fp.max()).astype(np.uint8)

        mat_path = dir_masks / f"FinalMasks_{name}.mat"
        sio.savemat(str(mat_path), {"FinalMasks": masks})

        print(f"Saved SUNS movie: {h5_path} | shape={(T, d1, d2)}")
        print(f"Saved SUNS masks: {mat_path} | shape={masks.shape}")

        if save_meta:
            dir_meta = save_root / "gt_meta"
            dir_meta.mkdir(parents=True, exist_ok=True)
            meta_path = dir_meta / f"{name}.npz"
            np.savez(
                meta_path,
                A_gt=A_gt.astype(np.float32),
                c_gt_movie=c_gt_movie.astype(np.float32),
                centers=centers.astype(np.float32),
                start_frames=start_frames.astype(np.int32),
                ground_truth_spikes=np.array(ground_truth_spikes, dtype=object),
            )
            print(f"Saved GT metadata: {meta_path}")

    if return_components:
        A_only_2d = np.max(A_gt, axis=1).reshape((d1, d2), order="F")
        ACB_movie = (signal_movie_flat + B_1P_flat).reshape((d1, d2, T), order="F")
        components = {
            "A_only": A_only_2d,              # Stage 1: Static spatial masks A
            "AC_movie": signal_movie_3d,      # Stage 2: Clean spiking somata A * C(t)
            "ACB_movie": ACB_movie,           # Stage 3: + 1P neuropil blur & static background B(t)
            "Y_movie": Y_movie,               # Stage 4: + Independent sensor noise E(t)
        }
        return Y_movie, A_gt, c_gt_movie, ground_truth_spikes, centers, components

    return Y_movie, A_gt, c_gt_movie, ground_truth_spikes, centers

def run_cnmfe_pipeline(
    Y_movie,
    A_gt,
    C_gt,
    gt_spikes=None,
    fr_hz=20.0,
    decay_time = 0.1,
    K=4,
    gSig=(8, 8),
    gSiz=(17, 17),
    p=1,
    min_corr=0.80,
    min_pnr=8.0,
    ring_size_factor=1.5,
    ssub=1,
    tsub=1,
    s_min=-2.0,           # Configurable OASIS spike threshold parameter
    stride = 20,
    n_processes= 4,
    rf = 50,
    merge_thr=0.8,
    r_val_thr= 0.8,
    min_SNR=2.5,
    print_bool=True,
    d_view=None
):
    """
    Runs offline CNMF-E pipeline on 1P widefield synthetic movie.
    """
    if not CAIMAN_AVAILABLE:
        print("CaImAn is not installed in the current environment.")
        print("Run this script in your local caiman conda environment (`conda activate caiman`).")
        return None, None, None

    d1, d2, T = Y_movie.shape if Y_movie.shape[2] != Y_movie.shape[0] else (Y_movie.shape[1], Y_movie.shape[2], Y_movie.shape[0])
    
    if Y_movie.shape[-1] == T:
        movie_frames = np.moveaxis(Y_movie, -1, 0)
    else:
        movie_frames = Y_movie

    run_id = uuid.uuid4().hex
    temp_tif = os.path.abspath(f"temp_cnmfe_movie_{run_id}.tif")
    try:
        tifffile.imwrite(temp_tif, movie_frames.astype(np.float32))
        filename_raw = cm.save_memmap(
            [temp_tif],
            base_name=f"cnmfe_synth_movie_{run_id}",
            order='C'
        )
    finally:
        if os.path.exists(temp_tif):
            os.remove(temp_tif)

    if print_bool: 
        print("1. Initializing CNMF-E parameters (1P Local Ring Background Model)...")
    opts = params.CNMFParams()
    
    opts.change_params({
        'data': {
            'fr': fr_hz,
            'decay_time': decay_time,
            'fnames': [filename_raw]
        },
        'init': {
            'gSig': gSig,
            'gSiz': gSiz,
            'K': K,
            'min_corr': min_corr,
            'min_pnr': min_pnr,
            'center_psf': True,        
            'method_init': 'corr_pnr', 
            'ssub': ssub,
            'tsub': tsub,
            'normalize_init': False,
            'ring_size_factor': ring_size_factor
        },
        'temporal': {
            'p': p,
            's_min': s_min
        },
        'patch': {
            'rf': rf,
            'stride': stride,
        },
        "quality": {
            "use_cnn": False,
            'min_SNR': min_SNR, 
            'min_cnn_thr': 0.9, 
            'rval_lowest': -1, 
            'rval_thr': r_val_thr, 
            'use_cnn': False
        },
        'merging':{
            'merge_thr': merge_thr
         }
    })
    Yr, dims, T = cm.load_memmap(filename_raw)
    images = Yr.T.reshape((T,) + dims, order="F")
    # images = cm.load(filename_raw)
    # print(type(images))
    images.filename = filename_raw
    if isinstance(images.filename, (list, tuple)):
        images.filename = images.filename[0]

    if print_bool: 
        print("2. Computing Spatial Correlation and PNR Summary Maps...")
    cn_filter, pnr = correlation_pnr(images[::tsub], gSig=gSig[0], swap_dim=False)

    if print_bool: 
        print("3. Running CNMF-E Source Extraction...")
    t0 = time.time()
    cnm = CNMF(n_processes=n_processes, params=opts)
    cnm.fit(images)
    elapsed = time.time() - t0

    num_found = cnm.estimates.A.shape[1] if cnm.estimates.A is not None else 0

    cnm.estimates.evaluate_components(images, cnm.params, dview=d_view)
    # cnm.estimates.select_components(use_object=True)
    est = cnm.estimates


    if print_bool:
        print("n" + "=" * 55)
        print("CNMF-E PERFORMANCE SUMMARY")
        print("=" * 55)
        print(f"Ground-Truth Neurons:   {A_gt.shape[1]}")
        print(f"Components Discovered: {num_found}")
        print(f"Number of Components Accepted: {len(est.idx_components)}")
        print(f"Number of Components Rejected: {len(est.idx_components_bad)}")
        print(f"Total Processing Time: {elapsed:.2f} seconds")
        print(f"Average FPS:           {T / elapsed:.2f} frames/sec")
        print("=" * 55)

    return cnm, cn_filter, pnr, images


def plot_1p_summary_maps(Y_movie, gSig=(8, 8), figsize=(10, 9), dpi=120):
    """Plot max, mean, correlation, and PNR summary maps for a 1P movie.

    ``Y_movie`` may have shape ``(d1, d2, T)`` or ``(T, d1, d2)``.
    Returns the figure, axes, correlation map, and PNR map.
    """
    if Y_movie.ndim == 3 and Y_movie.shape[-1] != Y_movie.shape[0]:
        movie_frames = np.moveaxis(Y_movie, -1, 0)
        max_projection = np.max(Y_movie, axis=-1)
        mean_projection = np.mean(Y_movie, axis=-1)
    else:
        movie_frames = Y_movie
        max_projection = np.max(Y_movie, axis=0)
        mean_projection = np.mean(Y_movie, axis=0)

    cn_filter, pnr = correlation_pnr(movie_frames, gSig=gSig, swap_dim=False)

    fig, axes = plt.subplots(2, 2, figsize=figsize, dpi=dpi)
    summary_maps = [
        (max_projection, "Max Intensity Projection (Raw 1P)", "magma"),
        (mean_projection, "Mean Background Light", "viridis"),
        (cn_filter, "Correlation Map (Spatial Coherence)", "jet"),
        (pnr, "PNR Map (Peak-to-Noise Ratio)", "inferno"),
    ]
    for ax, (summary_map, title, cmap) in zip(axes.ravel(), summary_maps):
        image = ax.imshow(summary_map, cmap=cmap)
        ax.set_title(title, fontweight="bold")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        ax.axis("off")

    plt.tight_layout()
    return fig, axes, cn_filter, pnr


import matplotlib.animation as animation


def plot_1p_component_progression(components, figsize=(16, 4.2), dpi=150):
    """
    Plots the 4-stage progressive construction of the synthetic 1P movie:
      1. Spatial Footprints (A)
      2. + Temporal Traces (A * C)
      3. + 1P Neuropil Blur & Background (A * C + B)
      4. + Sensor Noise (Y = A * C + B + E)
    """
    stages = [
        (components["A_only"], "1. Spatial Footprints\n$A_{gt}$", "magma"),
        (np.max(components["AC_movie"], axis=-1), "2. + Temporal Activity\n$A_{gt}C_{gt}(t)$", "magma"),
        (np.max(components["ACB_movie"], axis=-1), "3. + 1P Blur & Background\n$A_{gt}C_{gt}(t) + B(t)$", "magma"),
        (np.max(components["Y_movie"], axis=-1), "4. + Pixel Noise (Final 1P)\n$Y(t) = A_{gt}C_{gt}(t) + B(t) + E(t)$", "magma"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=figsize, dpi=dpi)
    for ax, (img, title, cmap) in zip(axes, stages):
        im = ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    plt.tight_layout()
    return fig, axes


def save_component_comparison_video(
    components,
    out_path="1p_components_progression.mp4",
    fr_hz=20.0,
    max_frames=200,
    dpi=120,
):
    """
    Saves a synchronized 1x4 video (MP4 or GIF) showing A, A*C(t), A*C(t)+B(t),
    and Y(t)=A*C(t)+B(t)+E(t) evolving side-by-side in real time.
    """
    T = min(max_frames, components["Y_movie"].shape[-1])
    A_static = components["A_only"]
    AC = components["AC_movie"][:, :, :T]
    ACB = components["ACB_movie"][:, :, :T]
    Y = components["Y_movie"][:, :, :T]

    # Fix contrast limits across time so fluorescence flashes stand out clearly
    lims = [
        (0.0, 1.0),
        (np.percentile(AC, 1), np.percentile(AC, 99.8)),
        (np.percentile(ACB, 1), np.percentile(ACB, 99.8)),
        (np.percentile(Y, 1), np.percentile(Y, 99.8)),
    ]
    titles = [
        "1. Spatial Footprints (A)",
        "2. + Temporal Traces (AC)",
        "3. + 1P Background (AC + B)",
        "4. + Sensor Noise (Y = AC + B + E)",
    ]

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.0), dpi=dpi)
    ims = []
    init_frames = [A_static, AC[:, :, 0], ACB[:, :, 0], Y[:, :, 0]]

    for ax, frame0, (vmin, vmax), title in zip(axes, init_frames, lims, titles):
        im = ax.imshow(frame0, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")
        ims.append(im)

    time_text = fig.suptitle("t = 0.00 s", fontsize=11, fontweight="bold", y=0.98)
    plt.tight_layout()

    def update(t):
        ims[1].set_data(AC[:, :, t])
        ims[2].set_data(ACB[:, :, t])
        ims[3].set_data(Y[:, :, t])
        time_text.set_text(f"t = {t / fr_hz:.2f} s")
        return ims + [time_text]

    anim = animation.FuncAnimation(fig, update, frames=T, interval=1000.0 / fr_hz, blit=True)
    if out_path.endswith(".gif"):
        anim.save(out_path, writer="pillow", fps=fr_hz)
    else:
        anim.save(out_path, writer="ffmpeg", fps=fr_hz)
    plt.close(fig)
    print(f"Saved progressive component animation to {out_path}")


def plot_cnmfe_footprints( bg_image, cnm, gt_centers=None, figsize=(7, 7), dpi=120, 
                          title='CNMF-E Extracted Footprints vs. Ground Truth', only_accepted=False): 
    """Overlays extracted CNMF-E contours against ground-truth soma centers. 
    Parameters: ----------- 
    bg_image : ndarray (d1, d2) Background map (e.g., cn_filter or pnr). 
    cnm : CNMF object or ndarray Fitted CNMF/CNMF-E object containing estimates.A, or spatial matrix A. 
    gt_centers : ndarray, shape (N, 2), optional Ground-truth soma center coordinates (x, y). """ 
    
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi) 
    ax.imshow(bg_image, cmap='gray') 
    # 1. Plot Ground Truth centers 
    if gt_centers is not None: 
        ax.scatter( gt_centers[:, 1], gt_centers[:, 0], color='cyan', marker='+', 
                   s=80, linewidths=1.5, label='Ground Truth Somas', )
    # 2. Extract spatial footprints matrix A 
    if hasattr(cnm, 'estimates') and cnm.estimates.A is not None: 
        A_mat = ( cnm.estimates.A.toarray() if hasattr(cnm.estimates.A, 'toarray') else np.array(cnm.estimates.A) ) 
        if only_accepted and hasattr(cnm.estimates, 'idx_components'):
            idx_acc = cnm.estimates.idx_components
            if idx_acc is not None and len(idx_acc) > 0:
                A_mat = A_mat[:, idx_acc]
            else:
                print("Warning: No accepted components found in cnm.estimates")
    elif isinstance(cnm, np.ndarray): 
        A_mat = cnm 
    else: 
        A_mat = None 
    # 3. Contour overlay 
    if A_mat is not None and A_mat.shape[1] > 0:
        d1, d2 = bg_image.shape 
        A_sum = A_mat.sum(axis=1).reshape((d1, d2), order='F') 
        ax.contour(A_sum > 0, colors='lime', linewidths=1.2) 

    if only_accepted:
        title += ' (Accepted Only)'
    ax.set_title(title, fontweight='bold') 
    if gt_centers is not None: 
        ax.legend(loc='upper right') 
    plt.axis('off') 
    plt.tight_layout() 
    return fig, ax

def plot_corr_pnr_histograms(cn_filter, pnr, figsize=(12, 4), dpi=120):
  """Histograms of the local-correlation and PNR images, with percentiles.

  Useful to choose ``min_corr`` and ``min_pnr`` for CNMF-E: seeds are pixels
  that exceed both thresholds.

  Args:
    cn_filter (np.ndarray): Local correlation image from ``correlation_pnr``.
    pnr (np.ndarray): Peak-to-noise ratio image from ``correlation_pnr``.
    figsize (tuple): Figure size, in inches.
    dpi (int): Figure resolution.

  Returns:
    None. Shows the figure and prints the median, 90th percentile and
    maximum of both images.
  """
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, dpi=dpi)

  # Correlation Histogram
  ax1.hist(
      cn_filter.ravel(),
      bins=100,
      color='navy',
      alpha=0.7,
      edgecolor='none',
      density=True,
  )
  ax1.set_xlabel('Spatial Correlation Value', fontweight='bold')
  ax1.set_ylabel('Density', fontweight='bold')
  ax1.set_title('cn_filter Value Distribution', fontweight='bold')
  ax1.grid(True, linestyle=':', alpha=0.6)

  # PNR Histogram
  ax2.hist(
      pnr.ravel(),
      bins=100,
      color='crimson',
      alpha=0.7,
      edgecolor='none',
      density=True,
  )
  ax2.set_xlabel('Peak-to-Noise Ratio (PNR)', fontweight='bold')
  ax2.set_ylabel('Density', fontweight='bold')
  ax2.set_title('PNR Value Distribution', fontweight='bold')
  ax2.grid(True, linestyle=':', alpha=0.6)

  plt.tight_layout()
  plt.show()

  # Print statistical percentiles
  print('--- STATISTICAL PERCENTILES ---')
  print(
      f'Correlation (cn_filter) -> Median:'
      f' {np.median(cn_filter):.3f}, 90th percentile:'
      f' {np.percentile(cn_filter, 90):.3f}, Max: {np.max(cn_filter):.3f}'
  )
  print(
      f'PNR                    -> Median: {np.median(pnr):.3f}, 90th'
      f' percentile: {np.percentile(pnr, 90):.3f}, Max: {np.max(pnr):.3f}'
  )

# ============================ 2. CNMF-E evaluation ============================

def evaluate_cnmfe_results(A_found, A_gt, C_found, C_gt, gt_spikes, fr_hz=20.0, spatial_thresh=0.5, tol_frames=1):
    """
    Matches extracted spatial footprints (A_found) to ground-truth (A_gt)
    using Jaccard spatial overlap, then evaluates spatial precision/recall 
    and temporal spike timing bias/precision/recall on matched neurons.
    """
    if A_found is None or A_found.shape[1] == 0:
        return {
            'spatial_precision': 0.0, 'spatial_recall': 0.0, 'spatial_f1': 0.0,
            'spike_precision': 0.0, 'spike_recall': 0.0, 'bias_ms': np.nan,
            'avg_events': 0
        }

    n_gt = A_gt.shape[1]
    n_det = A_found.shape[1]

    # Binarize spatial footprints at 20% of peak intensity
    mask_gt = A_gt > (0.2 * np.max(A_gt, axis=0, keepdims=True))
    mask_det = A_found > (0.2 * np.max(A_found, axis=0, keepdims=True))

    # Compute Jaccard Overlap Matrix: (n_gt x n_det)
    jaccard = np.zeros((n_gt, n_det))
    for i in range(n_gt):
        for j in range(n_det):
            intersection = np.logical_and(mask_gt[:, i], mask_det[:, j]).sum()
            union = np.logical_or(mask_gt[:, i], mask_det[:, j]).sum()
            jaccard[i, j] = intersection / union if union > 0 else 0.0

    # Hungarian algorithm matching (maximizing Jaccard overlap)
    cost = 1.0 - jaccard
    gt_ind, det_ind = linear_sum_assignment(cost)

    matched_gt = []
    matched_det = []
    for g, d in zip(gt_ind, det_ind):
        if jaccard[g, d] >= spatial_thresh:
            matched_gt.append(g)
            matched_det.append(d)

    tp = len(matched_gt)
    fp = n_det - tp
    fn = n_gt - tp

    s_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    s_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    s_f1 = 2 * s_prec * s_rec / (s_prec + s_rec) if (s_prec + s_rec) > 0 else 0.0

    # Temporal spike evaluation on matched components
    biases = []
    spk_tp = 0
    spk_fp = 0
    spk_fn = 0
    total_det_events = 0

    for g, d in zip(matched_gt, matched_det):
        true_f = gt_spikes.get(g, np.array([]))
        det_trace = C_found[d, :]
        
        # Detect spikes in extracted trace by finding local peaks above threshold
        threshold = np.mean(det_trace) + 2.0 * np.std(det_trace)
        det_f = np.where((det_trace[1:-1] > det_trace[:-2]) & 
                         (det_trace[1:-1] > det_trace[2:]) & 
                         (det_trace[1:-1] > threshold))[0] + 1

        

        if len(true_f) == 0:
            spk_fp += len(det_f)
            continue
        if len(det_f) == 0:
            spk_fn += len(true_f)
            continue

        total_det_events += len(det_f)

        # Match detected spike frames to true spike frames within tolerance window
        matched_true = set()
        for df in det_f:
            diffs = df - true_f
            abs_diffs = np.abs(diffs)
            min_idx = np.argmin(abs_diffs)
            if abs_diffs[min_idx] <= tol_frames:
                spk_tp += 1
                matched_true.add(min_idx)
                biases.append(diffs[min_idx] * (1000.0 / fr_hz))
            else:
                spk_fp += 1
        spk_fn += (len(true_f) - len(matched_true))

    spk_prec = spk_tp / (spk_tp + spk_fp) if (spk_tp + spk_fp) > 0 else 0.0
    spk_rec = spk_tp / (spk_tp + spk_fn) if (spk_tp + spk_fn) > 0 else 0.0
    med_bias = np.median(biases) if len(biases) > 0 else 0.0
    spk_f1 = (
        2 * spk_prec * spk_rec / (spk_prec + spk_rec)
        if spk_prec + spk_rec > 0 else 0.0
    )

    return {
        'spatial_precision': s_prec,
        'spatial_recall': s_rec,
        'spatial_f1': s_f1,
        'spike_precision': spk_prec,
        'spike_recall': spk_rec,
        'spike_f1': spk_f1,
        'bias_ms': med_bias,
        'avg_events': total_det_events / max(1, len(matched_gt))
    }


def run_cnmfe_snr_benchmark(
    snr_levels=[2, 3, 5, 8, 12],
    num_seeds=5,
    fr_hz=20.0,
    dur_s=50.0,
    num_neurons=30,
    soma_radius=8.0,
    min_corr=0.8,
    min_pnr=4.0,
    print_bool=True
):
    """
    Main evaluation loop running CNMF-E across multiple SNR levels and seeds.
    """
    if not CAIMAN_AVAILABLE:
        print("CaImAn environment not detected. Activate your caiman conda environment (`conda activate caiman`).")
        return None

    results_table = []

    print("=" * 80)
    print(f"BENCHMARKING CNMF-E SOURCE EXTRACTION ACROSS SNR LEVELS {snr_levels}")
    print("=" * 80)
    print(f"{'SNR':<5} | {'S_Prec':<8} | {'S_Rec':<8} | {'S_F1':<8} | {'Spk_Prec':<9} | {'Spk_Rec':<9} | {'Bias(ms)':<8}")
    print("-" * 80)

    for snr in snr_levels:
        res_list = []
        for seed in range(num_seeds):
            # 1. Generate 1P synthetic movie with current SNR
            Y_movie, A_gt, C_gt, gt_spikes, centers = generate_1p_widefield_movie(
                fov_size=(700, 700),
                num_neurons=num_neurons,
                soma_radius=soma_radius,
                dur_s=dur_s,
                fr_hz=fr_hz,
                snr=snr,
                amplitude=0.5,
                bg_out_of_focus_weight=1.5,
                seed=seed
            )

            # 2. Run CNMF-E Source Extraction
            cnm, cn_filter, pnr = run_cnmfe_pipeline(
                Y_movie, A_gt, C_gt, gt_spikes,
                fr_hz=fr_hz,
                gSig=(int(soma_radius), int(soma_radius)),
                gSiz=(int(2 * soma_radius + 1), int(2 * soma_radius + 1)),
                min_corr=min_corr,
                min_pnr=min_pnr,
                ring_size_factor=1.5,
                print_bool=print_bool
            )

            # 3. Score results against ground truth
            if cnm is not None and hasattr(cnm, 'estimates') and cnm.estimates.A is not None:
                A_found = cnm.estimates.A.toarray() if hasattr(cnm.estimates.A, 'toarray') else np.array(cnm.estimates.A)
                C_found = cnm.estimates.C
                metrics = evaluate_cnmfe_results(A_found, A_gt, C_found, C_gt, gt_spikes, fr_hz=fr_hz)
            else:
                metrics = {
                    'spatial_precision': 0.0, 'spatial_recall': 0.0, 'spatial_f1': 0.0,
                    'spike_precision': 0.0, 'spike_recall': 0.0, 'bias_ms': 0.0
                }

            res_list.append(metrics)

        # Aggregate metrics across seeds
        s_prec = np.nanmean([r['spatial_precision'] for r in res_list]).round(2)
        s_rec = np.nanmean([r['spatial_recall'] for r in res_list]).round(2)
        s_f1 = np.nanmean([r['spatial_f1'] for r in res_list]).round(2)
        spk_prec = np.nanmean([r['spike_precision'] for r in res_list]).round(2)
        spk_rec = np.nanmean([r['spike_recall'] for r in res_list]).round(2)
        bias_ms = np.nanmedian([r['bias_ms'] for r in res_list]).round(1)

        print(f"{snr:<5} | {s_prec:<8} | {s_rec:<8} | {s_f1:<8} | {spk_prec:<9} | {spk_rec:<9} | {bias_ms:<8}")

        results_table.append({
            'SNR': snr,
            'Spatial_Precision': s_prec,
            'Spatial_Recall': s_rec,
            'Spatial_F1': s_f1,
            'Spike_Precision': spk_prec,
            'Spike_Recall': spk_rec,
            'Bias_ms': bias_ms
        })

    return pd.DataFrame(results_table)


def run_smin_snr_grid_sweep(
    snr_list=[2, 3, 5, 8, 12],
    s_min_list=[-5, -4, -3, -2, -1, 0],
    num_seeds=5,
    fr_hz=20.0,
    dur_s=50.0,
    num_neurons=30,
    soma_radius=8.0, 
    min_corr = 0.6,
    min_pnr = 4.2, 
    stride: int = 20,
    n_processes: int = 4,
    rf: int = 50,
    print_bool= True
):
    """
    Executes a 2D parameter sweep over s_min and SNR levels.
    Returns metric pivot tables (including spatial precision and recall) and
    the full results table.
    """
    records = []

    print("=" * 80)
    print(f"STARTING 2D PARAMETER SWEEP OVER s_min {s_min_list} AND SNR {snr_list}")
    print("=" * 80)

    for snr in snr_list:
        for s_min in s_min_list:
            res_list = []
            for seed in range(num_seeds):
                Y_movie, A_gt, C_gt, gt_spikes, centers = generate_1p_widefield_movie(
                    fov_size=(700, 700),
                    num_neurons=num_neurons,
                    soma_radius=soma_radius,
                    dur_s=dur_s,
                    fr_hz=fr_hz,
                    snr=snr,
                    amplitude=0.5,
                    bg_out_of_focus_weight=1.5,
                    seed=seed
                )

                cnm, cn_filter, pnr, est = run_cnmfe_pipeline(
                    Y_movie, A_gt, C_gt, gt_spikes,
                    fr_hz=fr_hz,
                    gSig=(int(soma_radius), int(soma_radius)),
                    gSiz=(int(2 * soma_radius + 1), int(2 * soma_radius + 1)),
                    min_corr=min_corr,
                    min_pnr=min_pnr,
                    s_min=s_min,
                    stride= stride,
                    n_processes =n_processes,
                    rf = rf,
                    print_bool=print_bool
                )

                if cnm is not None and hasattr(cnm, 'estimates') and cnm.estimates.A is not None:
                    A_found = cnm.estimates.A.toarray() if hasattr(cnm.estimates.A, 'toarray') else np.array(cnm.estimates.A)
                    C_found = cnm.estimates.C
                    metrics = evaluate_cnmfe_results(A_found, A_gt, C_found, C_gt, gt_spikes, fr_hz=fr_hz)
                else:
                    metrics = {
                        'spatial_precision': 0.0, 'spatial_recall': 0.0, 'spatial_f1': 0.0,
                        'spike_precision': 0.0, 'spike_recall': 0.0, 'spike_f1': 0.0,
                        'bias_ms': 0.0, 'avg_events': 0
                    }

                res_list.append(metrics)

            spk_prec = np.nanmean([r['spike_precision'] for r in res_list])
            spk_rec = np.nanmean([r['spike_recall'] for r in res_list])
            spk_f1 = np.nanmean([r['spike_f1'] for r in res_list])
            spatial_prec = np.nanmean([r['spatial_precision'] for r in res_list])
            spatial_rec = np.nanmean([r['spatial_recall'] for r in res_list])
            s_f1 = np.nanmean([r['spatial_f1'] for r in res_list])
            avg_ev = np.nanmean([r['avg_events'] for r in res_list])

            records.append({
                'SNR': snr,
                's_min': s_min,
                'precision': spk_prec,
                'recall': spk_rec,
                'f1_score': spk_f1,
                'spatial_precision': spatial_prec,
                'spatial_recall': spatial_rec,
                'spatial_f1': s_f1,
                'avg_events': avg_ev
            })
            print(
                f"SNR={snr:<2} | s_min={s_min:<2} | "
                f"Spike Precision: {spk_prec:.2f} | Spike Recall: {spk_rec:.2f} | "
                f"Spike F1: {spk_f1:.2f} | "
                f"Spatial Precision: {spatial_prec:.2f} | Spatial Recall: {spatial_rec:.2f}"
            )

    df_sweep = pd.DataFrame(records)

    # Convert to 2D Pivot Tables (s_min as index/rows, SNR as columns)
    pivot_precision = df_sweep.pivot(index='s_min', columns='SNR', values='precision')
    pivot_recall = df_sweep.pivot(index='s_min', columns='SNR', values='recall')
    pivot_f1 = df_sweep.pivot(index='s_min', columns='SNR', values='f1_score')
    pivot_spatial_precision = df_sweep.pivot(index='s_min', columns='SNR', values='spatial_precision')
    pivot_spatial_recall = df_sweep.pivot(index='s_min', columns='SNR', values='spatial_recall')
    pivot_spatial_f1 = df_sweep.pivot(index='s_min', columns='SNR', values='spatial_f1')

    results_dict = {
        'precision': pivot_precision,
        'recall': pivot_recall,
        'f1_score': pivot_f1,
        'spatial_precision': pivot_spatial_precision,
        'spatial_recall': pivot_spatial_recall,
        'spatial_f1': pivot_spatial_f1,
        'df_full': df_sweep
    }

    return results_dict


def plot_spatial_summary_grid(results_dict, cmap="YlGnBu"):
    """Plot spatial precision, recall, and F1 across the SNR and s_min grid."""
    metrics = [
        ("spatial_precision", "Spatial Precision"),
        ("spatial_recall", "Spatial Recall"),
        ("spatial_f1", "Spatial F1-Score"),
    ]
    missing = [key for key, _ in metrics if key not in results_dict]
    if missing:
        raise KeyError(
            f"Missing spatial metric(s) in results_dict: {', '.join(missing)}. "
            "Rerun run_smin_snr_grid_sweep with the updated module."
        )

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=120, sharey=True)
    for ax, (key, title) in zip(axes, metrics):
        sns.heatmap(
            results_dict[key],
            annot=True,
            fmt=".2f",
            cmap=cmap,
            cbar=True,
            cbar_kws={"label": title},
            linewidths=0.5,
            linecolor="white",
            vmin=0.0,
            vmax=1.0,
            ax=ax,
        )
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        ax.set_xlabel("SNR", fontsize=11)
        if ax is axes[0]:
            ax.set_ylabel("$s_{min}$ Parameter", fontsize=11)

    plt.suptitle(
        "CNMF-E Spatial Component Detection Across SNR & $s_{min}$",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    return fig, axes


# ========================== 3. 2D movies and OnACID ===========================
# NOTE: moved unchanged from synthetic_data_creation.py. Not validated yet:
# see the notes in the project notebook.

def generate_2d_synthetic_movie(
    fov_size=(128, 128),
    num_neurons=30,
    dur_s=100.0,
    fr_hz=20.0,
    snr=5.0,
    f0=1000.0,
    amplitude=0.1,
    firing_rate_hz=1.0,
    seed=42
):
    """
    Combines 1D temporal functions with 2D spatial soma footprints,
    low-rank background, and noise to create a 2D CaImAn-compatible movie matrix Y.
    """
    rng = np.random.default_rng(seed)
    d1, d2 = fov_size
    T = int(dur_s * fr_hz)
    
    # Construct jGCaMP8f kernel
    h, tau_r = make_kernel(tau_d_ms=97.2, t_peak_ms=24.8)
    
    # A: Spatial Footprints (2D Gaussian somas)
    A_gt = np.zeros((d1 * d2, num_neurons))
    centers = rng.uniform(15, min(d1, d2) - 15, size=(num_neurons, 2))
    radius = 5.0  # Soma radius in pixels
    
    x_grid, y_grid = np.meshgrid(np.arange(d1), np.arange(d2))
    for k in range(num_neurons):
        cx, cy = centers[k]
        dist_sq = (x_grid - cx)**2 + (y_grid - cy)**2
        spatial = np.exp(-dist_sq / (2 * (radius/2)**2))
        spatial /= np.linalg.norm(spatial)
        A_gt[:, k] = spatial.ravel()
        
    # C: Temporal Traces using fine-grid convolution and 20 Hz frame integration
    C_gt = np.zeros((num_neurons, T))
    ground_truth_spikes = {}
    noise_sd = f0 * amplitude / snr
    
    for k in range(num_neurons):
        # Stagger neuron activation times to test dynamic online discovery in OnACID
        start_frame = int((k / num_neurons) * (T * 0.5))
        spikes = make_spike_train(firing_rate_hz, dur_s, rng, start_frame=start_frame, fr_hz=fr_hz)
        
        calcium = np.convolve(spikes.astype(float), h)[:len(spikes)]
        spf = samples_per_frame(fr_hz)
        n_f = len(calcium) // spf
        c_frame = calcium[:n_f * spf].reshape(n_f, spf).mean(axis=1)
        
        C_gt[k, :len(c_frame)] = c_frame * amplitude * f0
        
        sf, _ = spike_frames(spikes, fr_hz)
        ground_truth_spikes[k] = np.unique(sf[sf < T])
        
    # B: Low-rank Background
    b_gt = np.ones((d1 * d2, 1)) * f0
    f_gt = 1.0 + 0.05 * np.sin(2 * np.pi * np.linspace(0, 5, T))
    B_gt = b_gt @ f_gt.reshape(1, -1)
    
    # E: Observation noise
    E = rng.normal(0, noise_sd, size=(d1 * d2, T))
    
    # Combined Movie: Y = A*C + B + E
    Y_flat = A_gt @ C_gt + B_gt + E
    Y_movie = Y_flat.reshape((d1, d2, T), order='F')
    
    return Y_movie, A_gt, C_gt, ground_truth_spikes, centers


# def run_onacid_pipeline(Y_movie, A_gt, C_gt, gt_spikes, fr_hz=20.0, init_batch=500):
#     """Runs OnACID streaming analysis on the synthetic movie and benchmarks execution."""
#     d1, d2, T = Y_movie.shape
    
#     # Save temporary memory mapped file required by CaImAn
#     filename_raw = cm.save_memmap_each([Y_movie], base_name="synth_onacid_movie", order='C')
    
#     opts = params.CNMFParams()
#     opts.set('main', {'fr': fr_hz, 'decay_time': 0.1})  # Fast decay for jGCaMP8f
#     opts.set('data', {'fnames': [filename_raw]})
#     opts.set('init', {
#         'K': 10,
#         'init_batch': init_batch,
#         'gSig': (5, 5)
#     })
#     opts.set('online', {
#         'rval_thr': 0.85,    # Space correlation threshold
#         'N_peaks': 10,
#         's_min': -2,         # Optimal OASIS noise-scaled threshold from Exp 1
#         'epochs': 1,
#         'lb': 100            # Rolling residual buffer length
#     })
    
#     cnm = OnACID(params=opts)
    
#     print(f"1. Initializing OnACID batch phase on first {init_batch} frames...")
#     cnm.initialize_online()
    
#     print("2. Running streaming frame-by-frame loop...")
#     frame_latencies = []
    
#     for t in range(init_batch, T):
#         t_start = time.perf_counter()
#         frame = Y_movie[:, :, t]
#         cnm.fit_next(t, frame.ravel(order='F'))
#         t_elapsed = (time.perf_counter() - t_start) * 1000.0  # ms
#         frame_latencies.append(t_elapsed)
        
#     mean_lat = np.mean(frame_latencies)
#     max_lat = np.max(frame_latencies)
#     num_found = cnm.estimates.A.shape[1]
    
#     print("n" + "=" * 55)
#     print("ONACID PERFORMANCE BENCHMARK SUMMARY")
#     print("=" * 55)
#     print(f"Ground-Truth Neurons:   {A_gt.shape[1]}")
#     print(f"Components Discovered: {num_found}")
#     print(f"Mean Processing Time:  {mean_lat:.2f} ms per frame")
#     print(f"Max Processing Time:   {max_lat:.2f} ms per frame")
#     print(f"Closed-Loop Budget:    50.00 ms (20 Hz)")
#     print(f"Budget Status:         {'SUCCESS (< 50ms)' if mean_lat < 50.0 else 'EXCEEDED'}")
#     print("=" * 55)
    
#     return cnm, frame_latencies

def sweep_rf_stride_limits( Y_movie, A_gt, C_gt,
                        gt_spikes=None, rf_values=[1-4], stride_ratios=[0.33, 0.50, 0.66], 
                        gSig=(9, 9), gSiz=(23, 23), min_corr=0.65, min_pnr=6.0, n_processes=4, ):
    """Sweeps patch size (rf) and stride ratios on 700x700 widefield data to identify runtime vs. metric scaling limits. """ 
    records = [] 
    for rf in rf_values: 
        for ratio in stride_ratios: 
            stride = int(rf * ratio) 
            if stride < 1 or stride >= rf: 
                continue 
            
            # Estimated number of patches covering 700x700 
            approx_patches = int(np.ceil(700 / stride)) ** 2 
            print( f"n--- Testing rf={rf} ({2*rf}x{2*rf} px), stride={stride} (~{approx_patches}" " patches) ---" ) 
            t0 = time.time() 
            try: 
                cnm, cn_filter, pnr,est = run_cnmfe_pipeline( Y_movie, A_gt, C_gt, gSig=gSig, gSiz=gSiz, 
                                                             s_min=-2.0, min_corr=min_corr, min_pnr=min_pnr, 
                                                             ssub=1, tsub=1, stride=stride, rf=rf, 
                                                             ring_size_factor=1.4, p=1, n_processes=n_processes, print_bool=False) 
                elapsed = time.time() - t0 
                # Evaluate performance against ground truth 
                A_found = est.A.toarray() if hasattr(est.A, 'toarray') else np.array(est.A)
                C_found = est.C
                metrics = evaluate_cnmfe_results(A_found=A_found, A_gt=A_gt, C_found=C_found, C_gt=C_gt, gt_spikes=gt_spikes) 
                records.append({ 'rf': rf, 'Patch Size': f'{2*rf}x{2*rf}', 'stride': stride, 
                                'Approx Patches': approx_patches, 'Runtime (s)': round(elapsed, 2), 
                                'Accepted Components': len(est.idx_components), 'Spatial F1': round(metrics['spatial_f1'], 3), 
                                'Spatial Recall': round(metrics['spatial_recall'], 3), 
                                'Spike F1': round(metrics['spike_f1'], 3), 'Spike Recall': round(metrics['spike_recall'], 3), }) 
                print( f"-> Done in {elapsed:.1f}s | Spatial F1: {metrics['spatial_f1']:.3f}" 
                      f" | Spike F1: {metrics['spike_f1']:.3f}" ) 
                
            except Exception as e: 
                print(f'-> Failed: {str(e)[:40]}') 
            
    df_limits = pd.DataFrame(records) 
    return df_limits