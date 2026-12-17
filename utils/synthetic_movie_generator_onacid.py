"""
Synthetic 2D Calcium Imaging Movie Generator & OnACID Benchmark Pipeline
==========================================================================
Designed for 20 Hz acquisition using jGCaMP8f bi-exponential indicator kinetics.

Features:
1. Constructs 1D temporal calcium responses using jGCaMP8f bi-exponential kernel (24.8 ms peak)
   and frame-averaging over 50 ms camera exposures (20 Hz).
2. Synthesizes a 2D movie matrix Y = A*C + B + E with spatial soma footprints, low-rank background,
   and configurable SNR Gaussian noise.
3. Provides an integrated OnACID online streaming pipeline runner (CaImAn fit_online) to benchmark
   dynamic neuron discovery, spike deconvolution (s_min = -2), spatial Jaccard overlap, and 
   real-time frame latency (< 50 ms budget).
"""

import time
import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt
import scipy.sparse as spr
from scipy.optimize import linear_sum_assignment
from scipy.signal import medfilt 

# Try importing CaImAn for local execution in user's caiman environment
try:
    import caiman as cm
    from caiman.source_extraction.cnmf import params
    from caiman.source_extraction.cnmf.online_cnmf import OnACID
    from caiman.source_extraction.cnmf.estimates import Estimates
    # print("foo")
    CAIMAN_AVAILABLE = True

    # =========================================================================
    # SAFE PATCH FOR CAIMAN ESTIMATES.SELECT_COMPONENTS BUG
    # =========================================================================
    _orig_select_components = Estimates.select_components

    def _safe_select_components(self, *args, **kwargs):
        """
        Stashes 0D scalar numpy/float attributes (e.g. vr = numpy.float32)
        so select_components doesn't raise `TypeError: object of type 'numpy.float32' has no len()`.
        """
        scalars = {}
        for k, v in list(self.__dict__.items()):
            if np.isscalar(v) or isinstance(v, (float, int, np.number)):
                scalars[k] = v
                setattr(self, k, None)

        res = _orig_select_components(self, *args, **kwargs)

        for k, v in scalars.items():
            setattr(self, k, v)

        return res

    Estimates.select_components = _safe_select_components

    # =========================================================================
    # 2. SAFE PATCH FOR ONACID._PREPARE_OBJECT (1P / CORR_PNR INIT BUG)
    # =========================================================================
    _orig_prepare_object = OnACID._prepare_object

    def _safe_prepare_object(self, Yr, T, new_dims=None, idx_components=None):
        """
        Fixes 1P corr_pnr initialization gaps before _prepare_object constructs OASISinstances:
        - Reshapes 1D YrA vectors (N,) to 2D column vectors (N, 1).
        - Populates g, lam, bl, and neurons_sn if corr_pnr left them as None.
        """
        # print("is1p:", getattr(self, "is1p", "<missing>"))
        # print("online params at initialization:", self.params.online)

        if hasattr(self, 'estimates') and self.estimates is not None:
            # A. Convert dense W matrix to CSR sparse matrix for sparse indexing
            if hasattr(self.estimates, 'W') and self.estimates.W is not None and isinstance(self.estimates.W, np.ndarray):
                self.estimates.W = spr.csr_matrix(self.estimates.W)

            # B. Reshape 1D YrA to 2D column vector (N, 1)
            if hasattr(self.estimates, 'YrA') and self.estimates.YrA is not None and getattr(self.estimates.YrA, 'ndim', 0) == 1:
                self.estimates.YrA = self.estimates.YrA[:, None]

            # C. Populate missing AR / OASIS parameters if corr_pnr left them as None
            N = self.estimates.A.shape[1] if (hasattr(self.estimates, 'A') and self.estimates.A is not None) else 0
            if N > 0:
                if getattr(self.estimates, 'g', None) is None:
                    fr = self.params.get('data', 'fr')
                    decay_time = self.params.get('data', 'decay_time')
                    gamma = float(np.exp(-1.0 / (fr * decay_time)))
                    self.estimates.g = np.array([[gamma]] * N, dtype=np.float32)

                if getattr(self.estimates, 'lam', None) is None:
                    self.estimates.lam = np.zeros(N, dtype=np.float32)

                if getattr(self.estimates, 'bl', None) is None:
                    self.estimates.bl = np.zeros(N, dtype=np.float32)

                if getattr(self.estimates, 'neurons_sn', None) is None:
                    self.estimates.neurons_sn = np.ones(N, dtype=np.float32)

        return _orig_prepare_object(self, Yr, T, new_dims=new_dims, idx_components=idx_components)

    OnACID._prepare_object = _safe_prepare_object

except ImportError:
    CAIMAN_AVAILABLE = False

import os 
import tifffile
import uuid
# =============================================================================
# 3. ONACID BENCHMARK RUNNER
# =============================================================================
def run_onacid_pipeline(Y_movie, A_gt, C_gt, gt_spikes, fr_hz=20.0, init_batch=500, 
                        rval_thr=0.9, N_peaks=10, s_min=-2, lb=100, gSig=(6,6), gSiz=(13,13), K=10, decay_time=0.1,
                        min_corr=0.6, min_pnr=4.0, min_snr=5, ring_size_factor=1.4, d_view=None, ssub=1, tsub=1,
                        update_num_comp=True, motion_correct=True, is_cnmfe = True,
                        drop_frames=False, deadline_pct=0.75, check_periodicity=False, periodicity_threshold_ms=None,
                        dist_shape_update = True, max_comp_update_shape=0, overseed_prune=False, rval_thr_online=0.9, min_snr_online=5.0,
                        compute_summary_maps=True):
    """Runs OnACID streaming analysis on the synthetic movie and benchmarks execution."""
    if not CAIMAN_AVAILABLE:
        print("CaImAn is not installed in the current environment.")
        print("Run this script in your local caiman conda environment (`conda activate caiman`).")
        return None, [], [], [], []

    if is_cnmfe:
        method_init = 'corr_pnr'
        nb = 0
    else:
        method_init = 'greedy_roi'
        nb = 3
        
    d1, d2, T = Y_movie.shape if Y_movie.ndim == 3 and Y_movie.shape[2] != Y_movie.shape[0] else (Y_movie.shape[1], Y_movie.shape[2], Y_movie.shape[0])

    budget_ms = 1000.0 / fr_hz # e.g., 50.0 ms for 20 Hz 
    cutoff_ms = deadline_pct * budget_ms # e.g., 37.5 ms

    # 1. Transpose from (d1, d2, T) to frame-first order (T, d1, d2) for TIFF format 
    if Y_movie.shape[-1] == T: 
        movie_frames = np.moveaxis(Y_movie, -1, 0)
    else: 
        movie_frames = Y_movie 
    
    # 1. Keep only the initialization window for disk memmap creation
    init_frames = (
        np.moveaxis(Y_movie[:, :, :init_batch], -1, 0)
        if Y_movie.shape[-1] == T
        else Y_movie[:init_batch]
    )

    # 2. Save only init_batch frames to temporary TIFF & memmap
    run_id = uuid.uuid4().hex
    temp_tif = os.path.abspath(f"temp_cnmfe_movie_{run_id}.tif")
    try:
        tifffile.imwrite(temp_tif, init_frames.astype(np.float32))
        filename_raw = cm.save_memmap(
            [temp_tif],
            base_name=f"cnmfe_synth_movie_{run_id}",
            order='C'
        )
    finally:
        if os.path.exists(temp_tif):
            os.remove(temp_tif)

    Yr, dims, T_init = cm.load_memmap(filename_raw)
    images = Yr.T.reshape((T_init,) + dims, order="F")
    images.filename = filename_raw[0] if isinstance(filename_raw, (list, tuple)) else filename_raw
        
    

    # 4. Compute 1P Correlation & PNR Summary Maps for footprint plotting 
    if compute_summary_maps:
        print("Computing correlation and PNR summary maps for footprint plotting...")
        cn_filter, pnr = cm.summary_images.correlation_pnr(
            images[:init_batch:tsub].transpose(1, 2, 0), gSig=gSig[0]
        )
    else:
        cn_filter, pnr = None, None

    start_time = time.perf_counter()
    # Create CNMFParams object
    opts = params.CNMFParams()

    # General Data Params
    opts.set('data', {
        'fr': fr_hz,
        'decay_time': decay_time,
        'fnames': [filename_raw],
    })

    # 1P / 2P Initialization Params
    opts.set('init', {
        'K': K,
        'gSig': gSig,
        'gSiz': gSiz,
        'method_init': method_init,
        'min_corr': min_corr,
        'min_pnr': min_pnr,
        'ssub': ssub,
        'tsub': tsub,
        'nb': nb,
        'ring_size_factor': ring_size_factor,
    })

    # Disable the 2P CNN soma classifier for OnACID-E: ring-subtracted 1P
    # footprints otherwise get rejected during initialize_online().
    opts.set('quality', {
        'use_cnn': False,
        'min_SNR': min_snr,
        'rval_thr': rval_thr,
    })

    # Spatial & Temporal Params
    opts.set('spatial', {'n_pixels_per_process': 1000})
    opts.set('temporal', {'s_min': s_min})

    # Online Streaming Params (disable online CNN screening as well)
    opts.set('online', {
        'rval_thr': rval_thr_online,
        'min_SNR': min_snr_online,
        's_min': s_min,
        'epochs': 1,
        'update_num_comps': update_num_comp,
        'init_batch': init_batch,
        'motion_correct': motion_correct,
        'use_cnn': False,
        'thresh_CNN_noisy': 0.0,
        'expected_comps': 500,
        'dist_shape_update': dist_shape_update,
        'max_comp_update_shape': max_comp_update_shape,
        'use_corr_img': False,
        'ds_factor': 1,
        'min_num_trial': 30
    })
    
    cnm = OnACID(params=opts, dview=d_view)
    # print("CaImAn version:", getattr(cm, "__version__", "unknown"))
    # print("online params:", opts.online)
    # print("gnb:", opts.online.get("gnb", "<missing>"))
    # opts.change_params({'online': {'gnb': -1}})
    # print("gnb:", opts.online.get("gnb", "<missing>"))
    

    # Pre-fix YrA if it exists and is 1D before initialize_online
    if hasattr(cnm, 'estimates') and hasattr(cnm.estimates, 'YrA'):
        if cnm.estimates.YrA is not None and getattr(cnm.estimates.YrA, 'ndim', 0) == 1:
            cnm.estimates.YrA = cnm.estimates.YrA[:, None]

    print(f"1. Initializing OnACID batch phase on first {init_batch} frames (K={K})...")
    cnm.initialize_online(T=T)

    if overseed_prune and cnm.estimates.A is not None and cnm.estimates.A.shape[1] > 0:
        n_before = cnm.estimates.A.shape[1]

        # evaluate_components() expects a sparse matrix with .tocsc()
        if not spr.issparse(cnm.estimates.A):
            cnm.estimates.A = spr.csc_matrix(np.asarray(cnm.estimates.A))

        cnm.estimates.evaluate_components(images[:init_batch], cnm.params, dview=d_view)
        cnm.estimates.select_components(use_object=True)
        n_after = cnm.estimates.A.shape[1]
        print(f"   Pruned over-seeded components: {n_before} -> {n_after} accepted neurons")

        # Rebuild OnACID's internal C_on / OASIS / sufficient-stats buffers for the pruned A
        if n_after > 0:
            if spr.issparse(cnm.estimates.A):
                cnm.estimates.A = cnm.estimates.A.toarray()
            cnm.params.set('online', {'init_method': 'seeded'})
            cnm.initialize_online(T=T)



    # Warm-up transition frame (t = init_batch): treated as offline setup,
    # excluded from online outputs and latency/drop calculations
    if init_batch < T:
        warmup_frame = Y_movie[:, :, init_batch]
        cnm.fit_next(init_batch, warmup_frame.ravel(order="F"))

    # Re-check YrA after initialize_online just in case
    if hasattr(cnm, 'estimates') and hasattr(cnm.estimates, 'YrA'):
        if cnm.estimates.YrA is not None and getattr(cnm.estimates.YrA, 'ndim', 0) == 1:
            cnm.estimates.YrA = cnm.estimates.YrA[:, None]

    elapsed = time.perf_counter() - start_time
    elapsed_minutes = int(elapsed // 60)
    elapsed_seconds = int(elapsed % 60)
    print(f"OnACID initialization complete in {elapsed_minutes} minutes and {elapsed_seconds} seconds. Initialization frames: {init_batch}.")
    print("2. Running streaming frame-by-frame loop...")
    frame_latencies = []
    # frame_latencies = [] 
    dropped_count = 0 
    frames_to_drop = 0
    
    for t in range(init_batch, T):
        t_start = time.perf_counter()
        frame = Y_movie[:, :, t]
        if drop_frames and frames_to_drop > 0:
            dropped_count += 1 
            t_elapsed = 0.0 # 0 ms spent on skipped frame 
            frames_to_drop -= 1
        else:
            cnm.fit_next(t, frame.ravel(order="F")) 
            t_elapsed = (time.perf_counter() - t_start) * 1000.0 # ms 
            if drop_frames and t_elapsed > cutoff_ms:
                # Exclude a frame arriving exactly as processing completes.
                frames_to_drop = max(0, int(np.ceil(t_elapsed / budget_ms)) - 1)
        frame_latencies.append(t_elapsed)

    # Sync final online-discovered components from Ab / C_on back into estimates.A and estimates.C
    if hasattr(cnm.estimates, 'Ab') and cnm.estimates.Ab is not None:
        nb_final = cnm.M - cnm.N
        Ab_csc = spr.csc_matrix(cnm.estimates.Ab)
        cnm.estimates.b = Ab_csc[:, :nb_final].toarray()
        cnm.estimates.A = Ab_csc[:, nb_final:]
        if hasattr(cnm.estimates, 'C_on') and cnm.estimates.C_on is not None:
            cnm.estimates.f = cnm.estimates.C_on[:nb_final, :T]
            cnm.estimates.C = cnm.estimates.C_on[nb_final:cnm.M, :T]
        if hasattr(cnm.estimates, 'noisyC') and cnm.estimates.noisyC is not None and cnm.estimates.C is not None:
            cnm.estimates.YrA = cnm.estimates.noisyC[nb_final:cnm.M, :T] - cnm.estimates.C


    # --- POST-PROCESSING & METRICS --- 
    mean_lat = np.mean(frame_latencies) 
    max_lat = np.max(frame_latencies) 
    within_budget_pct = 100.0 * np.mean(np.asarray(frame_latencies) <= budget_ms) 
    num_found = cnm.estimates.A.shape[1] 
    
    # Reconstruct S matrix 
    S_on = np.zeros_like(cnm.estimates.C_on[nb:nb + num_found, :])
    nb = cnm.params.get('init', 'nb')
    cnm.estimates.C = cnm.estimates.C_on[nb:nb + num_found, :]
    n_cols = S_on.shape[1]
    for idx, oasis_inst in zip(range(num_found), cnm.estimates.OASISinstances):
        if hasattr(oasis_inst, "s"):
            s_trace = np.asarray(oasis_inst.s).ravel()
            n_copy = min(len(s_trace), n_cols)
            S_on[idx, :n_copy] = s_trace[:n_copy] 
        
    cnm.estimates.S = S_on 
    
    # --- PRINT BENCHMARK SUMMARY --- 
    print("\n" + "=" * 55)
    print("ONACID PERFORMANCE BENCHMARK SUMMARY") 
    print("=" * 55) 
    print(f"Ground-Truth Neurons: {A_gt.shape[1]}") 
    print(f"Components Discovered: {num_found}") 
    print(f"Frame Dropping Enabled: {drop_frames} (Cutoff: {cutoff_ms:.1f} ms)") 
    
    if drop_frames: 
        total_stream_frames = T - init_batch 
        print( f"Frames Dropped: {dropped_count} / {total_stream_frames}" f" ({dropped_count/total_stream_frames*100:.1f}%)" ) 
        
    print(f"Mean Processing Time: {mean_lat:.2f} ms per frame") 
    print( f"Median Processing Time:{np.median(frame_latencies):.2f} ms per frame" ) 
    print( "95th Percentile: " f" {np.percentile(frame_latencies, 95):.2f} ms per frame" ) 
    print( "99th Percentile: " f" {np.percentile(frame_latencies, 99):.2f} ms per frame" ) 
    print(f"Max Processing Time: {max_lat:.2f} ms per frame") 
    print(f"Closed-Loop Budget: {budget_ms:.2f} ms ({fr_hz:g} Hz)") 
    print(f"Frames Within Budget: {within_budget_pct:.1f}%") 
    print("=" * 55) 

    plot_onacid_latency_distribution(frame_latencies, fr_hz)
    if check_periodicity:
        analyze_latency_periodicity(
            frame_latencies,
            fr_hz=fr_hz,
            init_batch=init_batch,
            threshold_ms=periodicity_threshold_ms,
            plot=True,
        )
    
    return cnm, cn_filter, pnr, images, frame_latencies


def plot_onacid_latency_distribution(frame_latencies, fr_hz=20.0, figsize=(7, 4), dpi=120):
    """Plot the distribution of per-frame processing times."""
    latencies = np.asarray(frame_latencies, dtype=float)
    if latencies.ndim != 1 or latencies.size == 0:
        raise ValueError("frame_latencies must be a non-empty one-dimensional sequence")
    if not np.all(np.isfinite(latencies)):
        raise ValueError("frame_latencies must contain only finite values")
    if fr_hz <= 0:
        raise ValueError("fr_hz must be positive")

    budget_ms = 1000.0 / fr_hz
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.hist(latencies, bins="auto", color="#E5BCEB", alpha=0.8, edgecolor="white")
    ax.axvline(budget_ms, color="#E08185", linestyle="--", linewidth=2,
               label=f"Frame budget ({budget_ms:.1f} ms)")
    ax.axvline(np.median(latencies), color="#32533B", linestyle=":",
               linewidth=2, label=f"Median ({np.median(latencies):.1f} ms)")
    ax.set_title("Per-frame latency distribution")
    ax.set_xlabel("Processing time (ms)")
    ax.set_ylabel("Frame count")
    ax.legend()
    fig.suptitle("OnACID Streaming Frame Latency", fontweight="bold")
    fig.tight_layout()
    return fig, ax

def analyze_latency_periodicity(frame_latencies, fr_hz=20.0, init_batch=500, threshold_ms=None, plot=True, figsize=(10, 4), dpi=120):
    """Analyzes the periodicity of slow frames exceeding `threshold_ms`."""
    latencies = np.asarray(frame_latencies, dtype=float)
    budget_ms = 1000.0 / fr_hz
    thr = budget_ms if threshold_ms is None else float(threshold_ms)

    slow_rel_idx = np.flatnonzero(latencies > thr)
    slow_abs_idx = slow_rel_idx + init_batch
    intervals = np.diff(slow_rel_idx)

    print("\n" + "-" * 55)
    print(f"LATENCY SPIKE PERIODICITY (Threshold: {thr:.2f} ms)")
    print("-" * 55)
    print(f"Slow frames count: {len(slow_rel_idx)} / {len(latencies)}")

    if len(intervals) > 0:
        unique_diffs, counts = np.unique(intervals, return_counts=True)
        modal_interval = unique_diffs[np.argmax(counts)]
        cv = np.std(intervals) / np.mean(intervals) if np.mean(intervals) > 0 else np.nan
        print(f"Mean interval:     {np.mean(intervals):.2f} frames ({np.mean(intervals) / fr_hz:.2f} s)")
        print(f"Median interval:   {np.median(intervals):.2f} frames ({np.median(intervals) / fr_hz:.2f} s)")
        print(f"Modal interval:    {modal_interval} frames (occurred {np.max(counts)}/{len(intervals)} times)")
        print(f"Min / Max gap:     {np.min(intervals)} / {np.max(intervals)} frames")
        print(f"Interval CV:       {cv:.3f}  (0 = strictly periodic, ~1 = random/Poisson)")
        print(f"First 15 intervals:{intervals[:15].tolist()}")
    else:
        print("Fewer than 2 slow frames found; cannot compute inter-spike intervals.")
    print("-" * 55)

    if plot:
        fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=dpi)

        # Left: Latency time series across frames
        frames = np.arange(init_batch, init_batch + len(latencies))
        axes[0].plot(frames, latencies, color="#32533B", lw=0.9, alpha=0.85)
        axes[0].axhline(thr, color="#E08185", linestyle="--", lw=1.5, label=f"Threshold ({thr:.1f} ms)")
        if len(slow_abs_idx) > 0:
            axes[0].scatter(slow_abs_idx, latencies[slow_rel_idx], color="#E08185", s=22, zorder=3, label="Slow frames")
        axes[0].set_title("Per-Frame Latency Over Time")
        axes[0].set_xlabel("Frame index")
        axes[0].set_ylabel("Processing time (ms)")
        axes[0].legend(fontsize=8)

        # Right: Histogram of frame intervals between slow frames
        if len(intervals) > 0:
            axes[1].hist(intervals, bins="auto", color="#E5BCEB", edgecolor="white")
            axes[1].axvline(np.median(intervals), color="#32533B", linestyle=":", lw=2,
                            label=f"Median ({np.median(intervals):.1f} frames)")
            axes[1].legend(fontsize=8)
        else:
            axes[1].text(0.5, 0.5, "Not enough spikes\nfor interval histogram",
                         ha="center", va="center", transform=axes[1].transAxes)
        axes[1].set_title("Intervals Between Slow Frames")
        axes[1].set_xlabel("Gap (frames)")
        axes[1].set_ylabel("Count")

        fig.suptitle("OnACID Slow-Frame Periodicity", fontweight="bold")
        fig.tight_layout()
        plt.show()

    return {
        "slow_frame_indices": slow_abs_idx,
        "intervals_frames": intervals,
        "threshold_ms": thr,
    }

def plot_onacid_footprints(
    bg_image,
    cnm_oa,
    figsize=(6, 6),
    dpi=150,
    title="OnACID Discovered Neurons",
    only_accepted=False,
    contour_threshold=0.2,
    show_centroids=True,
    A_gt=None,
    show_ground_truth=True,
    gt_marker_size=50,
    gt_spikes=None,
    init_batch=500,
    gt_marker_color="#A42FE7",
    late_gt_marker_color="#F135A3",
):
    """
    Plots ONLY the spatial footprints discovered by OnACID / OnACID-E
    on top of the background summary map, with optional ground-truth ROIs.

    A_gt : ndarray or sparse matrix, shape (d1*d2, n_gt), optional
        Ground-truth spatial footprints. A marker is plotted at the centroid
        (maximum-weight pixel) of each non-empty footprint.
    gt_spikes : mapping, optional
        Ground-truth spike frames keyed by neuron index. Neurons with a first
        spike at or after ``init_batch`` are plotted in ``late_gt_marker_color``.
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.imshow(bg_image, cmap="gray", origin="lower")

    # 1. Extract spatial footprints matrix A
    A_mat = None
    if hasattr(cnm_oa, "estimates") and cnm_oa.estimates is not None:
        if hasattr(cnm_oa.estimates, "A") and cnm_oa.estimates.A is not None and cnm_oa.estimates.A.size > 0:
            A_mat = cnm_oa.estimates.A
            A_mat = A_mat.toarray() if spr.issparse(A_mat) else np.asarray(A_mat)

            if only_accepted and hasattr(cnm_oa.estimates, "idx_components"):
                idx_acc = cnm_oa.estimates.idx_components
                if idx_acc is not None and len(idx_acc) > 0:
                    A_mat = A_mat[:, idx_acc]
    elif isinstance(cnm_oa, np.ndarray):
        A_mat = cnm_oa

    # 2. Plot only discovered contours (and optional center markers)
    num_found = 0
    if A_mat is not None and A_mat.ndim == 2 and A_mat.shape[1] > 0:
        d1, d2 = bg_image.shape
        num_found = A_mat.shape[1]
        print(f"Plotting {num_found} discovered footprints on background image...")
        centroids_x, centroids_y = [], []

        for k in range(num_found):
            spatial_2d = A_mat[:, k].reshape((d1, d2), order="F")
            max_val = np.max(spatial_2d)
            if max_val > 0:
                ax.contour(
                    spatial_2d,
                    levels=[contour_threshold * max_val],
                    colors="#62BE87",
                    linewidths=1.4,
                )
                if show_centroids:
                    cy, cx = np.unravel_index(np.argmax(spatial_2d), (d1, d2))
                    centroids_x.append(cx)
                    centroids_y.append(cy)

        if show_centroids and centroids_x:
            ax.scatter(
                centroids_x,
                centroids_y,
                color="#65E698",
                s=100,
                alpha=0.85,
                label=f"Discovered ROIs ({num_found})",
            )

    num_ground_truth = 0
    if A_gt is not None and show_ground_truth:
        A_gt_mat = A_gt.toarray() if spr.issparse(A_gt) else np.asarray(A_gt)
        d1, d2 = bg_image.shape

        if A_gt_mat.ndim != 2:
            raise ValueError(f"Expected 2D A_gt, got shape {A_gt_mat.shape}")
        if A_gt_mat.shape[0] != d1 * d2:
            raise ValueError(
                f"Ground-truth footprint size ({A_gt_mat.shape[0]}) does not match "
                f"background dimensions ({d1}x{d2} = {d1 * d2})."
            )

        gt_x, gt_y = [], []
        late_gt_x, late_gt_y = [], []
        num_late_ground_truth = 0
        for k in range(A_gt_mat.shape[1]):
            spatial_2d = A_gt_mat[:, k].reshape((d1, d2), order="F")
            max_val = np.max(spatial_2d)
            if max_val <= 0:
                continue

            cy, cx = np.unravel_index(np.argmax(spatial_2d), (d1, d2))
            spikes = np.asarray(gt_spikes.get(k, [])).reshape(-1) if gt_spikes is not None else np.empty(0)
            is_late = spikes.size > 0 and spikes[0] >= init_batch
            if is_late:
                late_gt_x.append(cx)
                late_gt_y.append(cy)
                num_late_ground_truth += 1
            else:
                gt_x.append(cx)
                gt_y.append(cy)
            num_ground_truth += 1
        print(f"Ground-truth ROIs: {num_ground_truth} (Late-onset: {num_late_ground_truth})")
        if gt_x:
            print(len(gt_x), "ground-truth ROIs plotted in", gt_marker_color)
            ax.scatter(
                gt_x,
                gt_y,
                color=gt_marker_color,
                marker="o",
                s=gt_marker_size,
                alpha=0.9,
                edgecolors="darkred",
                linewidths=0.8,
                label=f"Ground-truth ROIs ({len(gt_x)})",
                zorder=5,
            )
        if late_gt_x:
            print(len(late_gt_x), "late-onset ground-truth ROIs plotted in", late_gt_marker_color)
            ax.scatter(
                late_gt_x,
                late_gt_y,
                color=late_gt_marker_color,
                marker="o",
                s=gt_marker_size,
                alpha=0.95,
                edgecolors=late_gt_marker_color,
                linewidths=0.8,
                label=f"Late-onset ROIs (>= {init_batch}f) ({num_late_ground_truth})",
                zorder=5,
            )

    full_title = f"{title} ({num_found} Found"
    if show_ground_truth and A_gt is not None:
        full_title += f", {num_ground_truth} Ground Truth"
        if num_late_ground_truth > 0:
            full_title += f", {num_late_ground_truth} Late-Onset"
    full_title += ")"
    if only_accepted:
        full_title += " [Accepted]"
    ax.set_title(full_title, fontweight="bold", fontsize=12)
    if (num_found > 0 and show_centroids) or num_ground_truth > 0:
        ax.legend(loc="upper right", frameon=True, facecolor="black", labelcolor="white")

    ax.axis("off")
    plt.tight_layout()
    return fig, ax
    

def extract_matched_spatial_weights(A_gt, cnm, jaccard_thr=0.2):
    """Return normalized matched footprints and their ground-truth neuron IDs."""
    if A_gt is None:
        raise ValueError("A_gt must be provided.")
    if cnm is None or getattr(cnm, "estimates", None) is None:
        raise ValueError("cnm must contain estimates.A.")

    A_found = getattr(cnm.estimates, "A", None)
    if A_found is None:
        raise ValueError("cnm.estimates.A must be provided.")

    A_gt = A_gt.toarray() if spr.issparse(A_gt) else np.asarray(A_gt)
    A_found = A_found.toarray() if spr.issparse(A_found) else np.asarray(A_found)
    if A_gt.ndim != 2 or A_found.ndim != 2:
        raise ValueError("A_gt and cnm.estimates.A must be two-dimensional.")
    if A_gt.shape[0] != A_found.shape[0]:
        raise ValueError("A_gt and cnm.estimates.A must share the same pixels.")

    jaccard_thr = float(jaccard_thr)
    if not np.isfinite(jaccard_thr) or not 0.0 <= jaccard_thr <= 1.0:
        raise ValueError("jaccard_thr must be between 0 and 1.")

    n_pixels, n_gt = A_gt.shape
    n_found = A_found.shape[1]
    if n_gt == 0 or n_found == 0:
        empty_weights = np.empty((n_pixels, 0), dtype=np.float32)
        return empty_weights, np.empty(0, dtype=np.int64)

    gt_masks = A_gt > 0.2 * np.max(A_gt, axis=0, keepdims=True)
    found_masks = A_found > 0.2 * np.max(A_found, axis=0, keepdims=True)
    intersections = gt_masks.T.astype(np.float32) @ found_masks.astype(np.float32)
    unions = (
        gt_masks.sum(axis=0)[:, None]
        + found_masks.sum(axis=0)[None, :]
        - intersections
    )
    jaccard = np.divide(
        intersections,
        unions,
        out=np.zeros_like(intersections),
        where=unions > 0,
    )

    assignment_scores = np.where(jaccard >= jaccard_thr, jaccard, 0.0)
    gt_ids, found_ids = linear_sum_assignment(-assignment_scores)
    matched = jaccard[gt_ids, found_ids] >= jaccard_thr
    gt_ids = gt_ids[matched]
    found_ids = found_ids[matched]

    order = np.argsort(gt_ids)
    gt_ids = gt_ids[order].astype(np.int64, copy=False)
    found_ids = found_ids[order]
    W = np.maximum(A_found[:, found_ids], 0.0).astype(np.float32)
    W /= np.maximum(W.sum(axis=0, keepdims=True), 1e-8)
    return W, gt_ids


def evaluate_onacid_results(
        A_found, A_gt, C_found, C_gt = None, gt_spikes=None,
        S_found=None, fr_hz=20.0, spatial_thresh=0.4, tol_frames=1,
        spike_method='oasis', spike_thresh_std=0.5, c_thresh_std=2.0
):
    """Evaluates OnACID spatial footprints and temporal spike inference accuracy 
    against ground truth with selectable spike detection modalities. """

    if A_found is None:
        print("No discovered spatial footprints (A_found is None).")
        return None, None, None, None, None

    if spr.issparse(A_found):
        A_found = A_found.toarray()
    elif isinstance(A_found, np.matrix):
        A_found = np.asarray(A_found)
    if spr.issparse(A_gt): 
        A_gt = A_gt.toarray()
    elif isinstance(A_gt, np.matrix):
        A_gt = np.asarray(A_gt)
    n_gt = A_gt.shape[1]
    n_det = A_found.shape[1]

    if n_det == 0:
        print("No discovered components (A_found is empty).")
        return None, None, None, None, None

    # 1. Binarize spatial footprints at 20% peak intensity & compute Jaccard overlap
    mask_gt = A_gt > (0.2 * np.max(A_gt, axis=0, keepdims=True))
    mask_det = A_found > (0.2 * np.max(A_found, axis=0, keepdims=True))

    C_corrected = np.zeros_like(C_found)
    for i in range(C_found.shape[0]): 
        # Running median filter (e.g. 3-second window = 61 frames at 20 Hz) 
        baseline = medfilt(C_found[i, :], kernel_size=61) 
        C_corrected[i, :] = C_found[i, :] - baseline

    jaccard = np.zeros((n_gt, n_det))
    for i in range(n_gt):
        for j in range(n_det):
            intersection = np.logical_and(mask_gt[:, i], mask_det[:, j]).sum()
            union = np.logical_or(mask_gt[:, i], mask_det[:, j]).sum()
            jaccard[i, j] = intersection / union if union > 0 else 0.0

    #Hungarian matching
    cost = 1 - jaccard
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

    # 2. Temporal spike detection across matched neurons
    biases = []
    spk_tp, spk_fp, spk_fn = 0, 0, 0
    total_det_events = 0
    T_eval = C_corrected.shape[1] if C_corrected is not None else 0

    if gt_spikes is not None:
        for g, d in zip(matched_gt, matched_det):
            raw_true_f = np.array(
                gt_spikes.get(g, []) if isinstance(gt_spikes, dict) else gt_spikes[g]
            )
            true_f = raw_true_f[raw_true_f < T_eval]

            # Strategy A: Use OASIS Inferred Spikes (S)
            if spike_method == 'oasis' and S_found is not None:
                s_trace = S_found[d, :]
                positive = s_trace[s_trace > 0]
                thresh = np.std(positive) * spike_thresh_std if positive.size else 0.01
                det_f = np.where(s_trace > thresh)[0]

            # Strategy B: Use Calcium Trace Peaks  Thresholding (C)
            elif spike_method == 'thresholding':
                det_trace = C_corrected[d, :]
                thresh = np.mean(det_trace) + c_thresh_std * np.std(det_trace)
                #find local peaks above threshold
                det_f = (
                    np.where(
                        (det_trace[1:-1] > det_trace[:-2])
                        & (det_trace[1:-1] > det_trace[2:])
                        & (det_trace[1:-1] > thresh)
                    )[0]
                    +1
                )

            else:
                print(f"Unknown spike_method '{spike_method}'. Use 'oasis' or 'thresholding'.")
                return None, None, None, None, None

            if len(true_f) == 0:
                spk_fp += len(det_f)
                continue
            if len(det_f) == 0:
                spk_fn += len(true_f)
                continue

            total_det_events += len(det_f)

            matched_true = set()
            for df in det_f:
                diffs = df - true_f
                abs_diffs = np.abs(diffs)
                min_idx = np.argmin(abs_diffs)
                if abs_diffs[min_idx] <= tol_frames:
                    spk_tp += 1
                    matched_true.add(min_idx)
                    biases.append(diffs[min_idx] * (1000.0) / fr_hz)
                else:
                    spk_fp += 1
            spk_fn += len(true_f) - len(matched_true)

    
    spk_prec = spk_tp / (spk_tp + spk_fp) if (spk_tp + spk_fp) > 0 else 0.0 
    spk_rec = spk_tp / (spk_tp + spk_fn) if (spk_tp + spk_fn) > 0 else 0.0 
    spk_f1 = ( 2 * spk_prec * spk_rec / (spk_prec + spk_rec) if (spk_prec + spk_rec) > 0 else 0.0 ) 
    med_bias = np.median(biases) if len(biases) > 0 else 0.0 
    return { 
        'method': spike_method, 
        'spatial_f1': s_f1, 
        'spike_precision': spk_prec, 
        'spike_recall': spk_rec, 
        'spike_f1': spk_f1, 
        'bias_ms': med_bias, 
        'avg_events': total_det_events / max(1, len(matched_gt)), 
        }

def visualize_results(cnm, C_gt, gt_spikes, tol_frames, neuron_idx, figsize=(15,12), 
                      method='oasis', spike_thresh_std=0.5, c_thresh_std=2.0):

    # ------------------------------------------------------------------------- # 
    # 1. Configuration & Data Extraction 
    # ------------------------------------------------------------------------- 
    zoom_window = ( 0, 50, ) # Time window in seconds to plot (e.g., first 50s or (10, 30)) 
    C_raw = cnm.estimates.C[neuron_idx, :] 
    S_raw = cnm.estimates.S[neuron_idx, :] 
    T_total = len(C_raw) 
    time_sec = np.arange(T_total) / 20

    C_corrected = np.zeros_like(cnm.estimates.C) 
    for i in range(C_corrected.shape[0]): 
        # Running median filter (e.g. 3-second window = 61 frames at 20 Hz) 
        baseline = medfilt(cnm.estimates.C[i, :], kernel_size=61) 
        C_corrected[i, :] = cnm.estimates.C[i, :] - baseline
    time_sec = np.arange(1000) / 20.0  
    # Normalize both to [0, 1] for visual shape comparison 
    c_est = C_corrected[neuron_idx, :] 
    # c_gt = C_gt[neuron_idx, :1000] 
    norm_est = (c_est - np.min(c_est)) / (np.max(c_est) - np.min(c_est) + 1e-6) 
    # norm_gt = (c_gt - np.min(c_gt)) / (np.max(c_gt) - np.min(c_gt) + 1e-6) 

    # Ground-truth spike frames within duration 
    true_f = np.array(gt_spikes[neuron_idx]) 
    true_f = true_f[true_f < T_total] 
    # ------------------------------------------------------------------------- 
    # 2. Extract Detected Spikes (Choose OASIS or Detrended C)
    # -------------------------------------------------------------------------
    # Option A: Online OASIS spikes 
    if method == 'oasis' and np.any(S_raw > 0):
        thresh_s = np.std(S_raw[S_raw > 0]) * spike_thresh_std 
        det_f = np.where(S_raw > thresh_s)[0] 
        trace_middle = S_raw 
        middle_label = "OASIS Deconvolved ($S_t$)" 
        thresh_line = thresh_s 
    elif method == 'thresholding': 
        # Option B: Fallback to high-pass detrended C if OASIS is flat 
        baseline = medfilt(C_raw, kernel_size=61) 
        C_detrended = C_raw - baseline 
        thresh_c = np.mean(C_detrended) + c_thresh_std * np.std(C_detrended) 
        det_f = ( 
            np.where( (C_detrended[1:-1] > C_detrended[:-2]) 
            & (C_detrended[1:-1] > C_detrended[2:]) 
            & (C_detrended[1:-1] > thresh_c) )[0] + 1 ) 
        trace_middle = C_detrended 
        middle_label = "Detrended Calcium ($Delta C_t$)" 
        thresh_line = thresh_c 

    # ------------------------------------------------------------------------- 
    # 3. Classify Events into TP, FP, and FN 
    # -------------------------------------------------------------------------
    tp_detected, fp_detected = [], [] 
    matched_gt_indices = set() 
    for df in det_f: 
        if len(true_f) > 0:
            diffs = np.abs(df - true_f)
            min_idx = np.argmin(diffs) 
            if diffs[min_idx] <= tol_frames: 
                tp_detected.append(df) 
                matched_gt_indices.add(min_idx) 
            else: 
                fp_detected.append(df) 
        else: 
            fp_detected.append(df) 

    fn_true = [true_f[i] for i in range(len(true_f)) if i not in matched_gt_indices] 

    tp_detected = np.array(tp_detected) 
    fp_detected = np.array(fp_detected) 
    fn_true = np.array(fn_true) 

    # Metrics 
    precision = ( len(tp_detected) / max(1, len(det_f)) if len(det_f) > 0 else 0.0 ) 
    recall = len(tp_detected) / max(1, len(true_f)) if len(true_f) > 0 else 0.0 
    f1 = ( 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0 ) 

    # ------------------------------------------------------------------------- 
    # 4. Diagnostic Visualization 
    # ------------------------------------------------------------------------- 
    # 
    fig, axes = plt.subplots( 3, 1, figsize=figsize, sharex=True, gridspec_kw={'height_ratios': [2, 1.5, 1.5]} ) 
    # --- Top: Raw Inferred Calcium Trace --- 
    axes[0].plot( time_sec,norm_est, color="#d387db", lw=1.5, label='Inferred Calcium Trace ($C_t$)', ) 
    if len(true_f) > 0:
        axes[0].vlines( true_f / 20, ymin=0, ymax=1, color='black', 
        alpha=0.25, linestyle='--', label='Ground-Truth Timings', ) 
        axes[0].set_ylabel('Fluorescence (a.u.)', fontweight='bold') 
        axes[0].set_title( f'Neuron #{neuron_idx}: Ground Truth vs. Detected Spikes ' f'(Precision: {precision:.2f} | Recall: {recall:.2f} | F1: {f1:.2f})', fontweight='bold', fontsize=13, ) 
        axes[0].legend(loc='upper right') 
        axes[0].grid(True, alpha=0.3) 

    # --- Middle: Inferred Spike Metric / Detrended Trace ---
    axes[1].plot(time_sec, trace_middle, color="#49c1a7", lw=1.2, label=middle_label) 
    axes[1].axhline( thresh_line, color='red', linestyle=':', lw=1.5, label=f'Threshold ({thresh_line:.2f})', ) 
    axes[1].set_ylabel('Signal Level', fontweight='bold') 
    axes[1].legend(loc='upper right') 
    axes[1].grid(True, alpha=0.3) 

    # --- Bottom: Event Classification Raster --- 
    # Ground Truth ticks 
    axes[2].vlines( true_f / 20, 0.6, 0.95, color="#834d7a", lw=2, label=f'Ground Truth ({len(true_f)})', ) 
    # True Positives (Green) 
    if len(tp_detected) > 0: 
        axes[2].vlines( tp_detected / 20, 0.05, 0.4, color="#a5dba5", lw=2.5, label=f'True Positive ({len(tp_detected)})', )
    # False Positives (Red) 
    if len(fp_detected) > 0: 
        axes[2].vlines( fp_detected / 20, 0.05, 0.4, color="#cc8282", lw=2.5, linestyle='-', label=f'False Positive ({len(fp_detected)})', ) 
    # Missed Spikes / False Negatives (Gray highlight on GT row) 
    if len(fn_true) > 0: 
        axes[2].scatter( fn_true / 20, np.full_like(fn_true, 0.775, dtype=float), color='red', marker='x', s=40, zorder=3, label=f'Missed Spike ({len(fn_true)})', ) 
    axes[2].set_ylim(-0.1, 1.1) 
    axes[2].set_yticks([0.225, 0.775]) 
    axes[2].set_yticklabels(['Detected', 'Ground Truth'], fontweight='bold') 
    axes[2].set_xlabel('Time (seconds)', fontweight='bold') 
    axes[2].legend(loc='upper right', ncol=4, framealpha=0.9) 
    axes[2].grid(True, alpha=0.3) 
    # Set zoom window if desired 
    axes[2].set_xlim(zoom_window) 
    plt.tight_layout() 
    plt.show()


from scipy.optimize import linear_sum_assignment


def evaluate_staggered_discovery(A_gt, cnm_oa, gt_spikes, init_batch=500, fr_hz=20.0, jaccard_thr=0.2):
    """
    Separately evaluates spatial recovery for:
      - Initial cohort (first spike < init_batch)
      - Late-onset cohort (first spike >= init_batch)
    """
    A_gt_d = A_gt.toarray() if hasattr(A_gt, "toarray") else np.asarray(A_gt, dtype=np.float32)
    A_oa_d = cnm_oa.estimates.A.toarray() if hasattr(cnm_oa.estimates.A, "toarray") else np.asarray(cnm_oa.estimates.A, dtype=np.float32)

    gt_bin = A_gt_d > (0.2 * A_gt_d.max(axis=0, keepdims=True))
    oa_bin = A_oa_d > (0.2 * A_oa_d.max(axis=0, keepdims=True))

    inter = gt_bin.T.astype(np.float32) @ oa_bin.astype(np.float32)
    union = gt_bin.sum(axis=0)[:, None] + oa_bin.sum(axis=0)[None, :] - inter
    iou = inter / np.maximum(union, 1e-8)

    gt_idx, oa_idx = linear_sum_assignment(-iou)
    matched_gt = set(gt_idx[iou[gt_idx, oa_idx] >= jaccard_thr])

    first_spikes = np.array([gt_spikes[k][0] if len(gt_spikes[k]) > 0 else -1 for k in range(A_gt_d.shape[1])])
    init_ids = [k for k in range(len(first_spikes)) if 0 <= first_spikes[k] < init_batch]
    late_ids = [k for k in range(len(first_spikes)) if first_spikes[k] >= init_batch]

    init_found = sum(k in matched_gt for k in init_ids)
    late_found = sum(k in matched_gt for k in late_ids)
    false_pos = A_oa_d.shape[1] - len(matched_gt)

    print(f"Total Extracted ROIs:   {A_oa_d.shape[1]} (False Positives: {false_pos})")
    print(f"Initial Cohort (<{init_batch}f): {init_found}/{len(init_ids)} ({init_found/max(len(init_ids),1)*100:.1f}%)")
    print(f"Late Cohort (>={init_batch}f):   {late_found}/{len(late_ids)} ({late_found/max(len(late_ids),1)*100:.1f}%)")
    return {"init_recall": init_found / max(len(init_ids), 1), "late_recall": late_found / max(len(late_ids), 1), "fp": false_pos}