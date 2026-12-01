import os
import time
import uuid
import numpy as np
import scipy.sparse as spr
import matplotlib.pyplot as plt
import tifffile
import caiman as cm
from caiman.source_extraction.cnmf import params
from caiman.source_extraction.cnmf.online_cnmf import OnACID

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

def run_onacid_pipeline(
    Y_movie,
    fr_hz=20.0,
    init_batch=500,
    rval_thr=0.9,
    N_peaks=10,
    s_min=-2,
    lb=100,
    gSig=(6, 6),
    gSiz=(13, 13),
    K=10,
    decay_time=0.1,
    min_corr=0.6,
    min_pnr=4.0,
    min_snr=5,
    ring_size_factor=1.4,
    d_view=None,
    ssub=1,
    tsub=1,
    update_num_comp=True,
    motion_correct=True,
    is_cnmfe=True,
    drop_frames=False,
    deadline_pct=0.75,
    add_jitter=True,
    plot_latency=True,
):
    """Runs OnACID / OnACID-E streaming analysis on a real movie and benchmarks execution latency."""
    if not CAIMAN_AVAILABLE:
        print("CaImAn is not installed in the current environment.")
        print("Run this script in your local caiman conda environment (`conda activate caiman`).")
        return None, [], [], [], []

    if is_cnmfe:
        method_init = "corr_pnr"
        nb = 0
    else:
        method_init = "greedy_roi"
        nb = 1

    if Y_movie.ndim != 3:
        raise ValueError(f"Expected 3D movie array, got shape {Y_movie.shape}")

    # Assume (d1, d2, T) unless frame-first (T, d1, d2) where d1 == d2
    if Y_movie.shape[1] == Y_movie.shape[2] and Y_movie.shape[0] != Y_movie.shape[1]:
        T, d1, d2 = Y_movie.shape
        movie_frames = Y_movie.astype(np.float32, copy=True)
        Y_movie_d1d2T = np.moveaxis(movie_frames, 0, -1)
    else:
        d1, d2, T = Y_movie.shape
        Y_movie_d1d2T = Y_movie.astype(np.float32, copy=True)
        movie_frames = np.moveaxis(Y_movie_d1d2T, -1, 0)

    # # Optional tiny jitter prevents 0/0 NaNs in correlation_pnr on static black/saturated AVI borders
    # if add_jitter:
    #     rng = np.random.default_rng(0)
    #     jitter = rng.normal(0.0, 1e-4, size=movie_frames.shape).astype(np.float32)
    #     movie_frames += jitter
    #     Y_movie_d1d2T += np.moveaxis(jitter, 0, -1)

    budget_ms = 1000.0 / fr_hz
    cutoff_ms = deadline_pct * budget_ms

    # Save NumPy array to a temporary disk TIFF and convert to CaImAn memmap
    run_id = uuid.uuid4().hex
    temp_tif = os.path.abspath(f"temp_cnmfe_movie_{run_id}.tif")
    try:
        tifffile.imwrite(temp_tif, movie_frames)
        filename_raw = cm.save_memmap(
            [temp_tif],
            base_name=f"onacid_real_movie_{run_id}",
            order="C",
        )
    finally:
        if os.path.exists(temp_tif):
            os.remove(temp_tif)

    Yr, dims, T = cm.load_memmap(filename_raw)
    images = Yr.T.reshape((T,) + dims, order="F")
    images.filename = filename_raw[0] if isinstance(filename_raw, (list, tuple)) else filename_raw

    # Compute 1P Correlation & PNR Summary Maps for initialization & visualization
    print("Computing correlation and PNR summary maps for initialization...")
    cn_filter, pnr = cm.summary_images.correlation_pnr(
        images[:init_batch].transpose(1, 2, 0), gSig=gSig[0]
    )

    opts = params.CNMFParams()

    opts.set("data", {
        "fr": fr_hz,
        "decay_time": decay_time,
        "fnames": [filename_raw],
    })

    opts.set("init", {
        "K": K,
        "gSig": gSig,
        "gSiz": gSiz,
        "method_init": method_init,
        "min_corr": min_corr,
        "min_pnr": min_pnr,
        "ssub": ssub,
        "tsub": tsub,
        "nb": nb,
        "ring_size_factor": ring_size_factor,
    })

    opts.set("quality", {
        "use_cnn": False,
        "min_SNR": min_snr,
        "rval_thr": rval_thr,
    })

    opts.set("spatial", {"n_pixels_per_process": 1000})
    opts.set("temporal", {"s_min": s_min})

    opts.set("online", {
        "rval_thr": rval_thr,
        "min_SNR": min_snr,
        "s_min": s_min,
        "epochs": 1,
        "update_num_comps": update_num_comp,
        "init_batch": init_batch,
        "motion_correct": motion_correct,
        "use_cnn": False,
        "thresh_CNN_noisy": 0.0,
        "expected_comps": max(500, K * 2),
    })

    cnm = OnACID(params=opts, dview=d_view)

    if hasattr(cnm, "estimates") and hasattr(cnm.estimates, "YrA"):
        if cnm.estimates.YrA is not None and getattr(cnm.estimates.YrA, "ndim", 0) == 1:
            cnm.estimates.YrA = cnm.estimates.YrA[:, None]

    print(f"1. Initializing OnACID batch phase on first {init_batch} frames (K={K})...")
    cnm.initialize_online()

    if hasattr(cnm, "estimates") and hasattr(cnm.estimates, "YrA"):
        if cnm.estimates.YrA is not None and getattr(cnm.estimates.YrA, "ndim", 0) == 1:
            cnm.estimates.YrA = cnm.estimates.YrA[:, None]

    print("2. Running streaming frame-by-frame loop...")
    frame_latencies = []
    dropped_count = 0
    frames_to_drop = 0

    for t in range(init_batch, T):
        t_start = time.perf_counter()
        frame = Y_movie_d1d2T[:, :, t]
        if drop_frames and frames_to_drop > 0:
            dropped_count += 1
            t_elapsed = 0.0
            frames_to_drop -= 1
        else:
            cnm.fit_next(t, frame.ravel(order="F"))
            t_elapsed = (time.perf_counter() - t_start) * 1000.0
            if drop_frames and t_elapsed > cutoff_ms:
                frames_to_drop = max(0, int(np.ceil(t_elapsed / budget_ms)) - 1)
        frame_latencies.append(t_elapsed)

    # --- POST-PROCESSING & METRICS ---
    mean_lat = np.mean(frame_latencies)
    max_lat = np.max(frame_latencies)
    within_budget_pct = 100.0 * np.mean(np.asarray(frame_latencies) <= budget_ms)
    num_found = cnm.estimates.A.shape[1]

    nb = cnm.params.get("init", "nb")
    S_on = np.zeros_like(cnm.estimates.C_on[nb:nb + num_found, :])
    cnm.estimates.C = cnm.estimates.C_on[nb:nb + num_found, :]
    for idx, oasis_inst in zip(range(num_found), cnm.estimates.OASISinstances):
        if hasattr(oasis_inst, "s"):
            s_trace = np.array(oasis_inst.s)
            S_on[idx, : len(s_trace)] = s_trace
    cnm.estimates.S = S_on

    # --- PRINT BENCHMARK SUMMARY ---
    print("\n" + "=" * 55)
    print("ONACID PERFORMANCE BENCHMARK SUMMARY")
    print("=" * 55)
    print(f"Components Discovered:  {num_found}")
    print(f"Frame Dropping Enabled: {drop_frames} (Cutoff: {cutoff_ms:.1f} ms)")

    if drop_frames:
        total_stream_frames = T - init_batch
        print(
            f"Frames Dropped:         {dropped_count} / {total_stream_frames} "
            f"({dropped_count / total_stream_frames * 100:.1f}%)"
        )

    print(f"Mean Processing Time:   {mean_lat:.2f} ms per frame")
    print(f"Median Processing Time: {np.median(frame_latencies):.2f} ms per frame")
    print(f"95th Percentile:        {np.percentile(frame_latencies, 95):.2f} ms per frame")
    print(f"99th Percentile:        {np.percentile(frame_latencies, 99):.2f} ms per frame")
    print(f"Max Processing Time:    {max_lat:.2f} ms per frame")
    print(f"Closed-Loop Budget:     {budget_ms:.2f} ms ({fr_hz:g} Hz)")
    print(f"Frames Within Budget:   {within_budget_pct:.1f}%")
    print("=" * 55)

    if plot_latency:
        plot_onacid_latency_distribution(frame_latencies, fr_hz)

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
    ax.axvline(
        budget_ms,
        color="#E08185",
        linestyle="--",
        linewidth=2,
        label=f"Frame budget ({budget_ms:.1f} ms)",
    )
    ax.axvline(
        np.median(latencies),
        color="#32533B",
        linestyle=":",
        linewidth=2,
        label=f"Median ({np.median(latencies):.1f} ms)",
    )
    ax.set_title("Per-frame latency distribution")
    ax.set_xlabel("Processing time (ms)")
    ax.set_ylabel("Frame count")
    ax.legend()
    fig.suptitle("OnACID Streaming Frame Latency", fontweight="bold")
    fig.tight_layout()
    return fig, ax


def plot_onacid_footprints(
    correlation_image,
    cnm_oa,
    figsize=(6, 6),
    dpi=150,
    title="OnACID Discovered Neurons",
    only_accepted=False,
    contour_threshold=0.2,
    show_centroids=True,
    show_numbers=False,
):
    """
    Plots ONLY the spatial footprints discovered by OnACID / OnACID-E
    on top of the correlation image (no ground-truth inputs).

    Parameters
    ----------
    correlation_image : ndarray, shape (d1, d2)
        2D local correlation map (e.g., `corr_img` from `load_data` or `cn_real` from `run_onacid_pipeline`).
    cnm_oa : OnACID object, Estimates object, or ndarray
        Fitted OnACID object containing `cnm_oa.estimates.A`, or flat spatial matrix `A`.
    """
    corr_img = np.asarray(correlation_image)
    if corr_img.ndim != 2:
        raise ValueError(f"Expected 2D `correlation_image`, got shape {corr_img.shape}")

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.imshow(corr_img, cmap="gray", origin="lower")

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

    valid_found = 0
    if A_mat is not None and A_mat.ndim == 2 and A_mat.shape[1] > 0:
        d1, d2 = corr_img.shape
        if A_mat.shape[0] != d1 * d2:
            raise ValueError(
                f"Spatial footprint size ({A_mat.shape[0]}) does not match "
                f"correlation_image dimensions ({d1}x{d2} = {d1 * d2})."
            )

        centroids_x, centroids_y = [], []

        for k in range(A_mat.shape[1]):
            spatial_2d = A_mat[:, k].reshape((d1, d2), order="F")
            max_val = np.max(spatial_2d)
            if max_val > 0:
                valid_found += 1
                ax.contour(
                    spatial_2d,
                    levels=[contour_threshold * max_val],
                    colors="#00FF66",
                    linewidths=1.4,
                )
                cy, cx = np.unravel_index(np.argmax(spatial_2d), (d1, d2))
                if show_centroids:
                    centroids_x.append(cx)
                    centroids_y.append(cy)
                if show_numbers:
                    ax.text(
                        cx,
                        cy,
                        str(k),
                        color="yellow",
                        fontsize=7,
                        fontweight="bold",
                        ha="center",
                        va="center",
                    )

        if show_centroids and centroids_x:
            ax.scatter(
                centroids_x,
                centroids_y,
                color="#00FF66",
                s=18,
                alpha=0.85,
                label=f"Discovered ROIs ({valid_found})",
            )

    full_title = f"{title} ({valid_found} Found)"
    if only_accepted:
        full_title += " [Accepted]"
    ax.set_title(full_title, fontweight="bold", fontsize=12)
    if valid_found > 0 and show_centroids:
        ax.legend(loc="upper right", frameon=True, facecolor="black", labelcolor="white")

    ax.axis("off")
    plt.tight_layout()
    return fig, ax