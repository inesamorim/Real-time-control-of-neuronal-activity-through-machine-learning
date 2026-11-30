from cascade2p import cascade 
import matplotlib.pyplot as plt 
import numpy as np 
import pandas as pd
import scipy.stats as stats
from scipy.ndimage import gaussian_filter1d 
from scipy.optimize import linear_sum_assignment
from scipy.signal import medfilt 
from scipy.signal import find_peaks
import scipy.ndimage as ndimage
import seaborn as sns
from pathlib import Path
import ruamel.yaml
import torch
import time 


def _robust_dff(trace, kernel_size=61):
    trace_clean = np.nan_to_num(trace, nan=0.0, posinf=0.0, neginf=0.0)
    f0 = medfilt(trace_clean, kernel_size=kernel_size)
    pos_f0 = f0[f0 > 0]
    safe_floor = np.percentile(pos_f0, 5) if len(pos_f0) > 0 else 1.0
    f0_safe = np.maximum(f0, safe_floor)
    dff = (trace_clean - f0_safe) / f0_safe
    return np.nan_to_num(dff, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _match_footprints(A_gt, A_oa, jaccard_threshold=0.1):
    """Return one-to-one ``(OnACID index, Jaccard score)`` matches per GT neuron."""
    if A_gt.shape[0] != A_oa.shape[0]:
        raise ValueError("Ground-truth and OnACID footprints must share pixels")

    n_gt, n_oa = A_gt.shape[1], A_oa.shape[1]
    jaccard_scores = np.zeros((n_gt, n_oa), dtype=np.float64)
    gt_masks = []
    for gt_i in range(n_gt):
        footprint = A_gt[:, gt_i]
        if hasattr(footprint, "toarray"):
            footprint = footprint.toarray()
        footprint = np.asarray(footprint).reshape(-1)
        gt_masks.append(footprint > 0.2 * np.max(footprint))

    for oa_j in range(n_oa):
        footprint = A_oa[:, oa_j]
        if hasattr(footprint, "toarray"):
            footprint = footprint.toarray()
        footprint = np.asarray(footprint).reshape(-1)
        oa_mask = footprint > 0.2 * np.max(footprint)
        for gt_i, gt_mask in enumerate(gt_masks):
            union = np.logical_or(gt_mask, oa_mask).sum()
            if union:
                jaccard_scores[gt_i, oa_j] = (
                    np.logical_and(gt_mask, oa_mask).sum() / union
                )

    assignment_scores = np.where(
        jaccard_scores >= jaccard_threshold, jaccard_scores, 0.0
    )
    gt_rows, oa_columns = linear_sum_assignment(-assignment_scores)
    matches = [(None, 0.0) for _ in range(n_gt)]
    for gt_i, oa_j in zip(gt_rows, oa_columns):
        score = jaccard_scores[gt_i, oa_j]
        if score >= jaccard_threshold:
            matches[gt_i] = (int(oa_j), float(score))
    return matches


def _predict_with_before_frac(dff_matrix, model_name, models_dir, before_frac,
                              device = "cpu"):
    """Run CASCADE ensemble inference with an explicit before_frac in [0, 1]."""
    model_path = Path(models_dir) / model_name
    config_path = model_path / "config.yaml"
    cfg = cascade.config.read_config(str(config_path))
    model_paths = cascade.get_model_paths(str(model_path))

    window_size = int(cfg["windowsize"])
    noise_levels = np.asarray(cfg["noise_levels"])
    n_neurons, T_frames = dff_matrix.shape
    inference_device = torch.device(device)

    # 1. Match each neuron to its closest noise-level ensemble
    trace_noise = cascade.utils.calculate_noise_levels(dff_matrix, cfg["sampling_rate"])
    best_idx = np.argmin(np.abs(trace_noise[:, None] - noise_levels[None, :]), axis=1)

    # 2. Build sliding windows: shape (n_windows, n_neurons, window_size, 1)
    n_windows = T_frames- window_size + 1
    windows = np.stack(
        [dff_matrix[:, i : i + window_size] for i in range(n_windows)], axis=0
    ) # (n_windows, n_neurons, window_size)

    preds = np.full((n_neurons, T_frames), np.nan, dtype=np.float32)
    target_offset = int(round(before_frac * (window_size - 1)))
    target_frames = np.arange(n_windows) + target_offset

    # 3. Forward pass per noise group
    with torch.no_grad():
        for m_idx, nl in enumerate(noise_levels):
            neurons = np.flatnonzero(best_idx == m_idx)
            if neurons.size == 0:
                continue
            inp = torch.from_numpy(windows[:, neurons, :]).unsqueeze(-1).to(
                inference_device, dtype=torch.float32
            )
            n_win, n_sub, win_len, _ = inp.shape
            flat_inp = inp.reshape(n_win * n_sub, win_len, 1)

            ensemble_out = []
            for w_path in model_paths[nl]:
                net = cascade.utils.define_model(
                    filter_sizes=cfg["filter_sizes"],
                    filter_numbers=cfg["filter_numbers"],
                    dense_expansion=cfg["dense_expansion"],
                    windowsize=window_size,
                    loss_function=cfg["loss_function"],
                    optimizer=cfg["optimizer"],
                )
                net.load_state_dict(torch.load(w_path, map_location=inference_device))
                net.to(inference_device).eval()
                out = net(flat_inp).reshape(n_win, n_sub).cpu().numpy()
                ensemble_out.append(out)

            preds[neurons[:, None], target_frames[None, :]] = np.mean(ensemble_out, axis=0).T

    return preds

def _causal_rolling_dff(raw_traces: np.ndarray, window: int = 61, percentile: float = 50.0) -> np.ndarray:
    """
    Causal trailing baseline dF/F without future frame lookahead.
    raw_traces: shape (N_neurons, T_frames)
    """
    N, T = raw_traces.shape
    dff = np.zeros_like(raw_traces, dtype=np.float32)
    
    for t in range(T):
        start = max(0, t - window + 1)
        f0 = np.percentile(raw_traces[:, start : t + 1], percentile, axis=1)
        dff[:, t] = (raw_traces[:, t] - f0) / np.maximum(f0, 1e-6)
        
    return dff


def test_cascade_on_single_neuron(
    cnm, Y_movie, A_gt, gt_spikes, model_name, models_dir, gt_idx, fr_hz=20.0
):
    matches = _match_footprints(A_gt, cnm.estimates.A)
    if not 0 <= gt_idx < len(matches):
        raise IndexError(f"gt_idx {gt_idx} is outside the ground-truth footprint range")
    neuron_idx, jaccard = matches[gt_idx]
    if neuron_idx is None:
        raise ValueError(
            f"No OnACID component matched ground-truth neuron {gt_idx} "
            f"above Jaccard 0.1"
        )
    print(
        f"Matched GT neuron {gt_idx} to OnACID component {neuron_idx} "
        f"(Jaccard={jaccard:.3f})"
    )

    # --- Trace A: OnACID extracted trace (with rolling baseline correction) --- 
    c_oa = cnm.estimates.C[neuron_idx, :1000] 
    f0_oa = medfilt(c_oa, kernel_size=61) 
    f0_oa = np.maximum(f0_oa, np.percentile(f0_oa[f0_oa > 0], 5)) 
    dff_onacid = (c_oa - f0_oa) / f0_oa 

    # --- Trace B: Raw ROI Pixel Trace (Fortran-order) --- 
    d1, d2 = Y_movie.shape[0], Y_movie.shape[1] 
    mask_F = ( A_gt[:, gt_idx].reshape((d1, d2), order='F') > 0.2 * np.max(A_gt[:, gt_idx]) ) 
    raw_pixels = np.mean(Y_movie[mask_F, :1000], axis=0) 
    f0_raw = medfilt(raw_pixels, kernel_size=61) 
    f0_raw = np.maximum(f0_raw, np.percentile(f0_raw[f0_raw > 0], 5)) 
    dff_raw = (raw_pixels - f0_raw) / f0_raw 

    # Stack traces into shape (N_neurons, T_frames)
    traces_to_test = np.vstack([dff_onacid, dff_raw]) 

    # ------------------------------------------------------------------------- 
    # 2. Select Model and Run Prediction 
    # ------------------------------------------------------------------------- 

    yaml = ruamel.yaml.YAML(typ="rt")
    with (models_dir / "available_models_CascadeTorch.yaml").open() as f:
        models = list(yaml.load(f).keys())
    # Choose a 20Hz model from your printed list 
    chosen_model = ( model_name if model_name in models else models[0] )
    # Predict continuous spike rate (inferred probabilities / instantaneous rates) 
    cascade.download_model(
        chosen_model,
        model_folder=str(models_dir),
        verbose=1,
    )
    inferred_rates = cascade.predict( chosen_model, traces_to_test, model_folder=str(models_dir), verbosity=True, ) 
    # rate_onacid = inferred_rates[0, :] 
    rate_raw = inferred_rates[1, :] 
    rate_onacid = inferred_rates[0, :] 

    # ------------------------------------------------------------------------- 
    # 3. Benchmark against Ground Truth Spikes 
    # ------------------------------------------------------------------------- 
    true_spikes = np.array(gt_spikes[gt_idx]) 
    true_spikes = true_spikes[true_spikes < 1000] 

    valid_mask = ~np.isnan(rate_raw) & ~np.isnan(rate_onacid)
    print(
        f"Valid frames evaluated: {np.sum(valid_mask)} / {len(rate_raw)} (frames ""32 to 968)"
    )

    rate_onacid = rate_onacid[valid_mask]
    rate_raw = rate_raw[valid_mask]


    # Build smoothed ground-truth firing rate (Gaussian smoothing with σ = 200 ms) 
    gt_raster = np.zeros(1000) 
    gt_raster[true_spikes] = 1.0 
    sigma_frames = int(round(0.200 * fr_hz)) 
    # 4 frames at 20 Hz 
    gt_smoothed = gaussian_filter1d(gt_raster, sigma=sigma_frames) 
    gt_smoothed = gt_smoothed[valid_mask]
    corr_oa = np.corrcoef(gt_smoothed, rate_onacid)[0, 1] 
    corr_raw = np.corrcoef(gt_smoothed, rate_raw)[0, 1]

    print('=' * 60) 
    print('CASCADE SPIKE INFERENCE BENCHMARK')
    print('=' * 60) 
    print(f'Pearson Correlation (OnACID C vs Ground Truth): r = {corr_oa:.3f}') 
    print(f'Pearson Correlation (Raw ROI vs Ground Truth): r = {corr_raw:.3f}') 
    print('=' * 60) 

    # ------------------------------------------------------------------------- 
    # 4. Diagnostic Visualization 
    # ------------------------------------------------------------------------- 
    t_sec = np.arange(1000) / fr_hz 
    plt.figure(figsize=(15, 6)) 
    t_sec = np.arange(1000)[valid_mask] / fr_hz
    plt.figure(figsize=(15, 6)) 
    plt.subplot(2, 1, 1) 
    t_sec = np.arange(1000)[valid_mask] / fr_hz
    plt.plot( t_sec, gt_smoothed * (np.max(rate_onacid) / (np.max(gt_smoothed) + 1e-6)), 
            color='orange', alpha=0.6, lw=2, label='Smoothed Ground Truth', ) 
    plt.plot( t_sec, rate_onacid, color='#1f77b4', lw=1.5, label=f'CASCADE on OnACID C (r = {corr_oa:.3f})', ) 
    plt.ylabel('Inferred Rate (Hz)') 
    plt.legend(loc='upper right')
    plt.title( f'Neuron #{neuron_idx} (GT #{gt_idx}): CASCADE Inferred Firing Rates', fontweight='bold', ) 
    plt.subplot(2, 1, 2)
    plt.plot( t_sec, gt_smoothed * (np.max(rate_raw) / (np.max(gt_smoothed) + 1e-6)), 
            color='orange', alpha=0.6, lw=2, label='Smoothed Ground Truth', ) 
    plt.plot( t_sec, rate_raw, color='#2ca02c', 
        lw=1.5, label=f'CASCADE on Raw ROI (r = {corr_raw:.3f})', ) 
    plt.xlabel('Time (seconds)', fontweight='bold') 

    plt.ylabel('Inferred Rate (Hz)') 
    plt.legend(loc='upper right') 
    plt.tight_layout()
    plt.show()


def benchmark_population_trace_inference(
        Y_movie, A_gt, gt_spikes, cnm,
        models_dir, model_name="Global_EXC_20Hz_smoothing100ms_causalkernel", fr_hz=20.0,
        T_frames=1000, min_spikes=3, download_model_if_missing=True,
        before_frac=None,
):
    """
    Batches calcium trace extraction, spatial footprint matching, causal CASCADE inference,
    and statistical comparison against ground truth for all neurons.

    Parameters
    ----------
    Y_movie : np.ndarray
        The calcium imaging movie data.
    A_gt : np.ndarray
        The ground truth spatial footprints of neurons.
    gt_spikes : list of np.ndarray
        The ground truth spike times for each neuron.
    cnm : CNMF object
        The CNMF object containing the extracted calcium traces.
    models_dir : Path
        The directory containing the pretrained CASCADE models.
    model_name : str, optional
        The name of the CASCADE model to use for inference. Default is "Global_EXC_20Hz_smoothing100ms_causalkernel".
    fr_hz : float, optional
        The frame rate of the calcium imaging data in Hz. Default is 20.0.
    T_frames : int, optional
        The number of frames to consider for analysis. Default is 1000.
    min_spikes : int, optional
        The minimum number of spikes required for a neuron to be included in the analysis. Default is 3.
    download_model_if_missing : bool, optional
        If True, download the model when its config.yaml is missing from models_dir. Default is False.
    
    Returns
    -------
    df_results : pd.DataFrame
        Per-neuron performance metrics ( Pearson r across pipelines)
    stats_dict : dict
        Summary statistics and paired Wilcoxon test results
    """

    d1, d2 = Y_movie.shape[0], Y_movie.shape[1] 
    n_gt = A_gt.shape[1] 
    A_oa = cnm.estimates.A 
    C_oa = cnm.estimates.C 
    raw_dff_matrix = np.zeros((n_gt, T_frames), dtype=np.float32) 
    
    onacid_dff_matrix = np.zeros((n_gt, T_frames), dtype=np.float32) 
    matched_oa_indices = _match_footprints(A_gt, A_oa)
    print( f"Extracting traces & matching footprints across {n_gt} Ground-Truth" " neurons..." ) 
    for gt_i in range(n_gt): 
        # 1. Raw ROI pixel fluorescence (Fortran reshape to match CaImAn convention) 
        spatial_gt = A_gt[:, gt_i].reshape((d1, d2), order="F") 
        mask_gt = spatial_gt > 0.2 * np.max(spatial_gt) 
        
        if np.sum(mask_gt) > 0: 
            raw_pixels = np.mean(Y_movie[mask_gt, :T_frames], axis=0) 
            raw_dff_matrix[gt_i, :] = _robust_dff(raw_pixels) 
            
        # 2. Use the shared one-to-one footprint match.
        best_oa_idx, best_jaccard = matched_oa_indices[gt_i]
        if best_oa_idx is not None:
            onacid_dff_matrix[gt_i, :] = _robust_dff(C_oa[best_oa_idx, :T_frames]) 
            
    # 3. Batch CASCADE forward pass 
    print(f"Running batch CASCADE inference with '{model_name}'...") 
    model_config = Path(models_dir) / model_name / "config.yaml"
    if not model_config.is_file() and download_model_if_missing:
        cascade.download_model(
            model_name,
            model_folder=str(models_dir),
            verbose=1,
        )
        if not model_config.is_file():
            raise FileNotFoundError(
                f"CASCADE model download completed without creating {model_config}"
            )

    original_config_text = model_config.read_text()
    try:
        if before_frac is None:
            # Standard CASCADE inference (uses before_frac from config.yaml)
            rates_raw = cascade.predict(
                model_name, raw_dff_matrix, model_folder=str(models_dir), verbosity=False
            )
            rates_oa = cascade.predict(
                model_name, onacid_dff_matrix, model_folder=str(models_dir), verbosity=False
            )
        else:
            # Custom window alignment (e.g., before_frac=1.0 for zero future lookahead)
            if not 0.0 <= before_frac <= 1.0:
                raise ValueError("before_frac must be between 0.0 and 1.0")
            rates_raw = _predict_with_before_frac(
                raw_dff_matrix, model_name, models_dir, before_frac=before_frac
            )
            rates_oa = _predict_with_before_frac(
                onacid_dff_matrix, model_name, models_dir, before_frac=before_frac
            )

    finally:
        if before_frac is not None:
            model_config.write_text(original_config_text) 
    
    # Mask receptive field boundary padding 
    valid_mask = ~np.isnan(rates_raw[0, :]) 
    sigma_frames = int(round(0.100 * fr_hz)) # 100 ms smoothing 
    
    # 4. Correlation benchmarks against ground truth 
    results = [] 
    for gt_i in range(n_gt): 
        spikes = np.array(gt_spikes[gt_i]) 
        spikes = spikes[spikes < T_frames] 
        
        if len(spikes) <  min_spikes: 
            continue 
        
        gt_raster = np.zeros(T_frames) 
        gt_raster[spikes] = 1.0 
        gt_smoothed = gaussian_filter1d(gt_raster, sigma=sigma_frames)[valid_mask] 
        
        # Raw ROI prediction correlation 
        rate_raw_valid = rates_raw[gt_i, valid_mask] 
        r_raw = ( np.corrcoef(gt_smoothed, rate_raw_valid)[0, 1] if np.std(rate_raw_valid) > 0 else 0.0 ) 
        
        # OnACID prediction correlation 
        best_oa_idx, jaccard = matched_oa_indices[gt_i] 
        if best_oa_idx is not None:
            rate_oa_valid = rates_oa[gt_i, valid_mask] 
            r_oa = ( np.corrcoef(gt_smoothed, rate_oa_valid)[0, 1] if np.std(rate_oa_valid) > 0 else 0.0 ) 
            c_oa_valid = onacid_dff_matrix[gt_i, valid_mask] 
            r_c_direct = ( np.corrcoef(gt_smoothed, c_oa_valid)[0, 1] if np.std(c_oa_valid) > 0 else 0.0 ) 
        else: 
            r_oa, r_c_direct = np.nan, np.nan 

        results.append({ 
            "Neuron_ID": gt_i, 
            "Spike_Count": len(spikes), 
            "Jaccard": jaccard, 
            "r_OnACID_C": r_c_direct, 
            "r_CASCADE_OnACID": r_oa, 
            "r_CASCADE_RawROI": r_raw, 
        }) 

    df_results = pd.DataFrame(results) 

    # 5. Paired Statistical Test 
    df_paired = df_results.dropna( subset=["r_CASCADE_OnACID", "r_CASCADE_RawROI"] ) 
    w_stat, p_val = stats.wilcoxon( df_paired["r_CASCADE_RawROI"], df_paired["r_CASCADE_OnACID"] ) 

    stats_dict = { 
        "n_active": len(df_results), 
        "n_paired": len(df_paired), 
        "mean_r_OnACID_C": df_results["r_OnACID_C"].mean(), 
        "median_r_OnACID_C": df_results["r_OnACID_C"].median(), 
        "mean_r_CASCADE_OnACID": df_results["r_CASCADE_OnACID"].mean(), 
        "median_r_CASCADE_OnACID": df_results["r_CASCADE_OnACID"].median(), 
        "mean_r_CASCADE_RawROI": df_results["r_CASCADE_RawROI"].mean(), 
        "median_r_CASCADE_RawROI": df_results["r_CASCADE_RawROI"].median(), 
        "wilcoxon_stat": w_stat, 
        "p_value": p_val, 
    } 

    print("n" + "=" * 60) 
    print(f"BENCHMARK SUMMARY (N = {stats_dict['n_active']} Active Neurons)") 
    print("=" * 60) 
    print( f"OnACID Continuous Trace (C): Median r = {stats_dict['median_r_OnACID_C']:.3f} (Mean: {stats_dict['mean_r_OnACID_C']:.3f})" ) 
    print( f"CASCADE on OnACID (C): Median r = {stats_dict['median_r_CASCADE_OnACID']:.3f} (Mean: {stats_dict['mean_r_CASCADE_OnACID']:.3f})" ) 
    print( f"CASCADE on Raw ROI (Causal): Median r = {stats_dict['median_r_CASCADE_RawROI']:.3f} (Mean: {stats_dict['mean_r_CASCADE_RawROI']:.3f})" ) 
    print( f"Paired Wilcoxon test: W = {w_stat:.1f}, p = {p_val:.2e} (***)" ) 
    print("=" * 60) 

    return df_results, stats_dict, rates_raw, rates_oa, raw_dff_matrix


def plot_population_benchmark_violin( df_results, p_value=None, save_path=None, dpi=300 ): 
    """Renders a publication-quality violin + box plot with paired individual neuron trajectories connecting each pipeline. 
    
    Parameters 
    ---------- 
    df_results : pd.DataFrame 
        Output DataFrame from `benchmark_population_spike_inference`. 
    p_value : float, optional 
        Wilcoxon p-value for significance bracket annotation. 
    save_path : str, optional 
        If provided, saves the figure to disk. 
    dpi : int 
        Resolution for rendering or saving. 
        
    Returns 
    ------- 
    fig, ax : matplotlib Figure and Axes handles. """ 
    
    # Melt into long-form for Seaborn 
    df_plot = df_results.melt( id_vars=["Neuron_ID"], value_vars=["r_OnACID_C", "r_CASCADE_OnACID", "r_CASCADE_RawROI"], 
                              var_name="Pipeline", value_name="Pearson_r", ).dropna() 
    pipeline_labels = { "r_OnACID_C": "OnACID Continuous $C$", 
                       "r_CASCADE_OnACID": "CASCADE on OnACID $C$", 
                       "r_CASCADE_RawROI": "CASCADE on Raw ROI (Causal)", } 
    df_plot["Pipeline_Label"] = df_plot["Pipeline"].map(pipeline_labels) 
    palette = ["#b6ec91", "#b6ec91", "#b6ec91"] 
    fig, ax = plt.subplots(figsize=(8, 5), dpi=dpi) 
    
    # 1. Violin Plot (Density & Distribution) 
    sns.violinplot( data=df_plot, x="Pipeline_Label", y="Pearson_r", palette=palette, inner=None, cut=0, alpha=0.32, ax=ax, hue="Pipeline_Label", legend=False) 
    
    # 2. Box Plot (Quartiles, Median line, Mean diamond) 
    sns.boxplot( data=df_plot, x="Pipeline_Label", y="Pearson_r", width=0.22, boxprops=dict(alpha=0.85), 
                color="#b6e7ee",
                showcaps=True, showmeans=True, meanprops=dict( marker="D", markeredgecolor="black", markerfacecolor="white", 
                                                              markersize=5,), medianprops=dict(color="black", lw=1.5), ax=ax, ) 
    
    # 3. Individual Paired Points & Connecting Trajectories 
    np.random.seed(42) 
    for _, row in df_results.iterrows(): 
        if not np.isnan(row["r_CASCADE_OnACID"]): 
            jitter = np.random.normal(0, 0.035) 
            y_vals = [ row["r_OnACID_C"], row["r_CASCADE_OnACID"], row["r_CASCADE_RawROI"], ] 
            x_vals = [0 + jitter, 1 + jitter, 2 + jitter] 
            # ax.plot( x_vals, y_vals, color="#bde9ec", alpha=0.3, lw=0.9, zorder=2 ) 
            ax.scatter( x_vals, y_vals, color=["#f578cb", "#f578cb", "#f578cb"], s=20, alpha=0.65, zorder=3, ) 
            
    # 4. Significance Bracket Annotation 
    if p_value is not None: 
        y_max = df_results["r_CASCADE_RawROI"].max() + 0.06 
        ax.plot( [1, 1, 2, 2], [y_max, y_max + 0.02, y_max + 0.02, y_max], color="black", lw=1.2, ) 
        sig_label = ( f"*** ($p = {p_value:.1e}$)" 
                    if p_value < 0.001 
                    else f"** ($p = {p_value:.2e}$)" 
                    if p_value < 0.01 
                    else f"* ($p = {p_value:.3f}$)" ) 
        
        ax.text( 1.5, y_max + 0.028, sig_label, ha="center", va="bottom", fontweight="bold", fontsize=10, ) 
        
    # 5. Formatting & Typography 
    ax.axhline(0, color="black", linestyle="--", lw=1, alpha=0.5) 
    ax.set_ylabel( "Pearson Correlation ($r$) with Ground Truth", fontweight="bold", fontsize=11, ) 
    ax.set_xlabel("") 
    ax.set_title( f"Population Spike Rate Inference Benchmark (N = {len(df_results)}" " Active Neurons)", 
                 fontweight="bold", fontsize=13, pad=16, ) 
    ax.set_ylim(-0.35, 1.05) 
    sns.despine(top=True, right=True) 
    plt.tight_layout() 
    if save_path: 
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight") 
        print(f"Figure successfully saved to: {save_path}") 
    plt.show() 
    return fig, ax


def plot_single_neuron_discretization(
    trace_dff,
    inferred_rate,
    gt_spikes,
    neuron_idx,
    gt_idx,
    fr_hz=20.0,
    valid_slice=slice(32, 968),
    peak_sigma=0.5,
    integration_sigma=0.2,
    peak_distance_sec=0.10,
    figsize=(14, 8),
    dpi=200,
    use_baseline=False,
):
    """Plot fluorescence, inferred rate, and discretized events for one neuron.

    Returns the figure, axes, peak-event frame indices, and integrated-event
    frame indices. When ``use_baseline`` is true, the median valid rate is
    added to both sigma-scaled thresholds.
    """
    trace_dff = np.asarray(trace_dff)
    inferred_rate = np.asarray(inferred_rate)
    gt_spikes = np.asarray(gt_spikes)

    if trace_dff.ndim != 1 or inferred_rate.ndim != 1:
        raise ValueError("trace_dff and inferred_rate must be one-dimensional")
    if trace_dff.shape != inferred_rate.shape:
        raise ValueError("trace_dff and inferred_rate must have the same length")
    if gt_spikes.ndim != 1:
        raise ValueError("gt_spikes must be one-dimensional")
    if fr_hz <= 0:
        raise ValueError("fr_hz must be greater than zero")

    valid_frames = np.flatnonzero(~np.isnan(inferred_rate))
    if valid_frames.size == 0:
        raise ValueError("inferred_rate contains no valid frames")
    valid_slice = slice(int(valid_frames[0]), int(valid_frames[-1]) + 1)
    
    start, stop, step = valid_slice.indices(len(inferred_rate))
    if step != 1:
        raise ValueError("valid_slice must have a step of 1")
    if start >= stop:
        raise ValueError("valid_slice must select at least one frame")

    rate_valid = inferred_rate[start:stop]
    dff_valid = trace_dff[start:stop]
    if not np.isfinite(rate_valid).all():
        raise ValueError("inferred_rate contains non-finite values in valid_slice")

    dt = 1.0 / fr_hz
    t_valid = np.arange(start, stop) / fr_hz
    gt_spikes_valid = gt_spikes[(gt_spikes >= start) & (gt_spikes < stop)]

    sigma = np.std(rate_valid)
    baseline = np.median(rate_valid) if use_baseline else 0.0

    peak_thr = baseline + peak_sigma * sigma
    peak_distance_frames = max(1, int(round(peak_distance_sec * fr_hz)))
    peaks_rel, _ = find_peaks(
        rate_valid,
        height=peak_thr,
        distance=peak_distance_frames,
    )
    peaks_detected = peaks_rel + start

    integ_thr = baseline + integration_sigma * sigma
    labeled_transients, num_features = ndimage.label(rate_valid > integ_thr)
    integrated_detected = []
    for feat_id in range(1, num_features + 1):
        indices = np.where(labeled_transients == feat_id)[0]
        area = np.sum(rate_valid[indices]) * dt
        num_spikes = max(1, int(np.round(area)))

        if num_spikes == 1:
            max_loc = indices[np.argmax(rate_valid[indices])]
            integrated_detected.append(max_loc + start)
        else:
            burst_locs = np.linspace(
                indices[0], indices[-1], num_spikes + 2
            )[1:-1]
            integrated_detected.extend(
                int(round(loc)) + start for loc in burst_locs
            )
    integrated_detected = np.array(sorted(integrated_detected), dtype=int)

    fig, axes = plt.subplots(
        3,
        1,
        figsize=figsize,
        dpi=dpi,
        sharex=True,
        height_ratios=[1.2, 1.3, 1.1],
    )

    axes[0].plot(
        t_valid, dff_valid, color="#9bd6b3", lw=1.2, label="Raw ROI $Delta F/F$"
    )
    axes[0].set_ylabel("$Delta F/F$", fontweight="bold", fontsize=11)
    axes[0].set_title(
        f"Single-Neuron Dynamic Pipeline (Neuron #{neuron_idx} / GT #{gt_idx})",
        fontweight="bold",
        fontsize=13,
        pad=10,
    )
    axes[0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    axes[0].grid(True, linestyle=":", alpha=0.5)

    axes[1].plot(
        t_valid,
        rate_valid,
        color="#357cda",
        lw=1.5,
        label="Causal Inferred Rate $hat{r}(t)$",
    )
    axes[1].axhline(
        integ_thr,
        color="#e67e22",
        linestyle="--",
        lw=1.2,
        label=f"Integration Floor ({integ_thr:.2f} Hz)",
    )
    axes[1].axhline(
        peak_thr,
        color="#9b59b6",
        linestyle=":",
        lw=1.2,
        label=f"Peak Threshold ({peak_thr:.2f} Hz)",
    )
    axes[1].fill_between(
        t_valid,
        rate_valid,
        integ_thr,
        where=rate_valid > integ_thr,
        color="#86acdd",
        alpha=0.25,
        label="Quantized Transient Area",
    )
    axes[1].set_ylabel("Inferred Rate (Hz)", fontweight="bold", fontsize=11)
    axes[1].legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        ncol=2,
        fontsize=9,
    )
    axes[1].grid(True, linestyle=":", alpha=0.5)

    axes[2].eventplot(
        gt_spikes_valid * dt,
        lineoffsets=3,
        linelengths=0.6,
        color="black",
        lw=1.5,
        label="Ground Truth Spikes",
    )
    axes[2].eventplot(
        integrated_detected * dt,
        lineoffsets=2,
        linelengths=0.6,
        color="#e67e22",
        lw=1.5,
        label="Temporal Integration",
    )
    axes[2].eventplot(
        peaks_detected * dt,
        lineoffsets=1,
        linelengths=0.6,
        color="#9b59b6",
        lw=1.5,
        label="Peak Detection",
    )
    axes[2].set_yticks([1, 2, 3])
    axes[2].set_yticklabels(
        ["Peak Det.", "Temp. Integ.", "Ground Truth"], fontweight="bold"
    )
    axes[2].set_ylim(0.4, 3.6)
    axes[2].set_xlabel("Time (seconds)", fontweight="bold", fontsize=11)
    axes[2].set_ylabel("Discretization", fontweight="bold", fontsize=11)
    axes[2].legend(
        loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=9
    )
    axes[2].grid(True, linestyle=":", alpha=0.5)
    axes[2].set_xlim(t_valid[0], t_valid[-1])

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.show()

    return fig, axes, peaks_detected, integrated_detected


def benchmark_discretization_methods( inferred_rates_matrix, gt_spikes_dict, 
                                     fr_hz=20.0, tolerance_frames=2,
                                      peak_det_thr= 1.2, integ_thr=0.5, integ_min_spikes=1,
                                      valid_slice=None, use_baseline=False,
                                      model_name=None, model_folder=None,
                                      peak_distance=1, peak_prominence=0.0):
    """Compare discretizers, optionally running and scoring Monte Carlo estimates.

    Per-neuron detection runtimes for peak detection and temporal integration
    are returned in milliseconds. When model details are provided, Monte Carlo
    estimates are scored on the same valid frames and against the same ground
    truth.
    Parameters 
    ---------- 
    inferred_rates_matrix : 
        np.ndarray Array of shape (N_neurons, T_frames) containing continuous inferred rates (Hz). 
    gt_spikes_dict : list or dict 
        Ground truth action potential frame indices. 
    fr_hz : float 
        Sampling frame rate in Hz. 
    tolerance_frames : int 
        Matching tolerance window (+/- frames, default +/-2 frames = +/-100 ms). 
    peak_det_thr : float 
        Height threshold for peak detection in standard deviations above baseline.
    peak_distance : int, default=1
        Minimum distance between detected peaks, in frames.
    peak_prominence : float, default=0.0
        Minimum peak prominence in standard deviations. Zero disables the
        prominence filter.
    integ_thr : float 
        Threshold for temporal integration (standard deviations above baseline). 
    integ_min_spikes : int 
        Minimum number of spikes required for a transient segment to be considered active. 
    valid_slice : slice, optional
        Frame range to evaluate. If omitted, infer it from the non-NaN frames.
    use_baseline : bool, default=False
        Add the median valid rate to each sigma-scaled threshold.
    model_name : str, optional
        CASCADE model name. If provided with ``model_folder``, run
        ``infer_discrete_spikes`` inside this function and score its estimates.
    model_folder : str or path-like, optional
        Folder containing the CASCADE model.
    """ 
    dt = 1.0 / fr_hz 
    results = [] 
    n_neurons = inferred_rates_matrix.shape[0] 
    if (model_name is None) != (model_folder is None):
        raise ValueError(
            "model_name and model_folder must be provided together"
        )
    if not np.isfinite(peak_distance) or peak_distance < 1:
        raise ValueError("peak_distance must be a finite value of at least 1")
    if not np.isfinite(peak_prominence) or peak_prominence < 0:
        raise ValueError("peak_prominence must be finite and non-negative")

    
    if valid_slice is None:
        valid_frames = np.flatnonzero(~np.isnan(inferred_rates_matrix[0]))
        if valid_frames.size == 0:
            raise ValueError("inferred_rates_matrix[0] contains no valid frames")
        valid_slice = slice(int(valid_frames[0]), int(valid_frames[-1]) + 1)
    valid_start, valid_stop, valid_step = valid_slice.indices(
        inferred_rates_matrix.shape[1]
    )
    if valid_step != 1:
        raise ValueError("valid_slice must have a step of 1")
    valid_slice = slice(valid_start, valid_stop)

    mc_spike_time_estimates = None
    mc_runtime_ms = None
    if model_name is not None:
        from cascade2p import utils_discrete_spikes

        mc_start = time.perf_counter()
        _, mc_spike_time_estimates = utils_discrete_spikes.infer_discrete_spikes(
            inferred_rates_matrix,
            model_name=model_name,
            model_folder=str(model_folder),
            verbosity=False,
        )
        mc_runtime_ms = (time.perf_counter() - mc_start) * 1000.0
        if len(mc_spike_time_estimates) != n_neurons:
            raise ValueError(
                "infer_discrete_spikes must return one estimate array per neuron"
            )
    
            
    for i in range(n_neurons): 
        rate = inferred_rates_matrix[i, :] 
        if np.isnan(rate[valid_slice]).any() or np.std(rate[valid_slice]) == 0:
            print(f"Skipping neuron {i} due to NaNs or zero std in valid slice.")
            continue 
        
        # Ground-truth spikes within the valid evaluation window 
        true_spikes = np.array(gt_spikes_dict[i]) 
        true_spikes = true_spikes[(true_spikes >= valid_slice.start) & (true_spikes < valid_slice.stop)] 
        
        if len(true_spikes) < integ_min_spikes: 
            continue # Exclude quiescent neurons 
        
        # --------------------------------------------------------------------- 
        # Strategy 1: Local Peak Detection 
        # --------------------------------------------------------------------- 
        rate_valid = rate[valid_slice] 
        mu = np.mean(rate_valid) 
        sigma = np.std(rate_valid) 
        baseline = np.median(rate_valid) if use_baseline else 0.0
        # Adaptive threshold: 1.2 standard deviations above baseline activity 
        peak_start = time.perf_counter()
        peak_threshold = baseline + peak_det_thr * sigma
        prominence = peak_prominence * sigma if peak_prominence > 0 else None
        peaks_rel, _ = find_peaks(
            rate_valid,
            height=peak_threshold,
            distance=peak_distance,
            prominence=prominence,
        )
        peaks_detected = peaks_rel + valid_slice.start 
        peak_runtime_ms = (time.perf_counter() - peak_start) * 1000.0
        # --------------------------------------------------------------------- 
        # Strategy 2: Temporal Integration (Event Area Quantization) 
        # --------------------------------------------------------------------- 
        # Active transient segments above a modest baseline floor 
        integration_start = time.perf_counter()
        active_mask = rate_valid > (baseline + integ_thr * sigma)
        labeled_transients, num_features = ndimage.label(active_mask) 
        integrated_spikes = [] 
        for feat_id in range(1, num_features + 1): 
            feat_idx = np.where(labeled_transients == feat_id)[0] 
            # Integrate rate over the transient: sum(r(t) * dt) 
            area = np.sum(rate_valid[feat_idx]) * dt 
            num_spikes = max(1, int(np.round(area))) 
            # Distribute spikes uniformly across transient if burst, or place at center of mass 
            if num_spikes == 1: 
                # Place at maximum rate within transient 
                max_loc = feat_idx[np.argmax(rate_valid[feat_idx])] 
                integrated_spikes.append(max_loc + valid_slice.start) 
            else: 
                # Interpolate across the burst 
                burst_locs = np.linspace(feat_idx[0], feat_idx[-1], num_spikes + 2)[1:-1] 
                for b_loc in burst_locs: 
                    integrated_spikes.append(int(round(b_loc)) + valid_slice.start) 
        integrated_detected = np.array(sorted(integrated_spikes)) 
        integration_runtime_ms = (
            time.perf_counter() - integration_start
        ) * 1000.0
        # --------------------------------------------------------------------- 
        # Helper: Compute TP, FP, FN, Precision, Recall, F1 
        # --------------------------------------------------------------------- 
        def eval_detections(pred_events, gt_events, tol): 
            if len(pred_events) == 0: 
                return 0.0, 0.0, 0.0 

            matched_gt = set() 
            tp = 0 
            fp = 0 

            for ev in pred_events: 
                diffs = np.abs(gt_events - ev) 

                if len(diffs) > 0 and np.min(diffs) <= tol: 
                    closest_idx = np.argmin(diffs) 

                    if closest_idx not in matched_gt: 
                        tp += 1 
                        matched_gt.add(closest_idx) 
                    else: 
                        # Multiple detections for one GT spike count as false positives 
                        fp += 1 
                else: 
                    fp += 1 

            fn = len(gt_events) - len(matched_gt) 
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0 
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0 
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0 

            return prec, rec, f1 

        prec_peak, rec_peak, f1_peak = eval_detections(peaks_detected, true_spikes, tolerance_frames) 
        prec_integ, rec_integ, f1_integ = eval_detections(integrated_detected, true_spikes, tolerance_frames) 

        result = {
            'Neuron_ID': i,
            'GT_Spike_Count': len(true_spikes),
            'Peaks_Detected': len(peaks_detected),
            'Integ_Detected': len(integrated_detected),
            'Precision_Peak': prec_peak,
            'Recall_Peak': rec_peak,
            'F1_Peak': f1_peak,
            'Precision_Integ': prec_integ,
            'Recall_Integ': rec_integ,
            'F1_Integ': f1_integ,
            'Peak_Runtime_ms': peak_runtime_ms,
            'Integration_Runtime_ms': integration_runtime_ms,
        }
        if mc_spike_time_estimates is not None:
            mc_detected = np.asarray(mc_spike_time_estimates[i], dtype=int)
            mc_detected = mc_detected[
                (mc_detected >= valid_slice.start)
                & (mc_detected < valid_slice.stop)
            ]
            prec_mc, rec_mc, f1_mc = eval_detections(
                mc_detected, true_spikes, tolerance_frames
            )
            result.update(
                {
                    'CascadeMC_Detected': len(mc_detected),
                    'Precision_CascadeMC': prec_mc,
                    'Recall_CascadeMC': rec_mc,
                    'F1_CascadeMC': f1_mc,
                }
            )
        results.append(result)

    df_disc = pd.DataFrame(results) 
    if mc_runtime_ms is not None:
        df_disc.attrs["CascadeMC_Runtime_ms"] = mc_runtime_ms
        df_disc.attrs["CascadeMC_Neuron_Count"] = n_neurons

    return df_disc


def discretize_cascade_result(
    inferred_rates_matrix,
    gt_spikes_dict,
    method,
    fr_hz=20.0,
    tolerance_frames=2,
    valid_slice=slice(32, 968),
    peak_det_thr=1.2,
    integ_thr=0.5,
    integ_min_spikes=1,
    use_baseline=False,
    peak_prominence=0.0,
    peak_distance=None,
):
    """Benchmark one CASCADE rate-discretization method against ground truth.

    Args:
        inferred_rates_matrix: Array shaped ``(N_neurons, T_frames)`` of
            inferred rates in Hz.
        gt_spikes_dict: Ground-truth spike frame indices, indexed by neuron.
        method: Either ``"peak_detection"`` or ``"temporal_integration"``.
        fr_hz: Sampling frame rate in Hz.
        tolerance_frames: Matching tolerance in frames.
        valid_slice: Frame range used for evaluation, excluding padded edges.
        peak_det_thr: Peak-height threshold in standard deviations.
        integ_thr: Temporal-integration activity threshold in standard
            deviations.
        integ_min_spikes: Minimum ground-truth spikes required to include a
            neuron in the benchmark.
        use_baseline: Add the median valid rate to each sigma-scaled threshold.
        peak_prominence: Minimum peak prominence in standard deviations.
        peak_distance: Minimum peak spacing in frames. Defaults to 150 ms.

    Returns:
        DataFrame with one row per evaluated neuron and metrics for the
        selected method.
    """
    if method not in {"peak_detection", "temporal_integration"}:
        raise ValueError(
            "method must be 'peak_detection' or 'temporal_integration'"
        )

    dt = 1.0 / fr_hz
    results = []

    for i in range(inferred_rates_matrix.shape[0]):
        rate = inferred_rates_matrix[i, :]
        rate_valid = rate[valid_slice]
        if not np.isfinite(rate_valid).all():
            print(f"Skipping neuron {i} due to non-finite rates in valid slice.")
            continue

        # rate = _robust_dff(rate)
        rate_valid = rate[valid_slice]
        if np.std(rate_valid) == 0:
            print(f"Skipping neuron {i} due to zero std in valid slice.")
            continue

        true_spikes = np.asarray(gt_spikes_dict[i])
        true_spikes = true_spikes[
            (true_spikes >= valid_slice.start)
            & (true_spikes < valid_slice.stop)
        ]
        if len(true_spikes) < integ_min_spikes:
            continue

        mu = np.mean(rate_valid)
        sigma = np.std(rate_valid)
        baseline = np.median(rate_valid) if use_baseline else 0.0
        if method == "peak_detection":
            peak_threshold = baseline + peak_det_thr * sigma
            prominence = peak_prominence * sigma if peak_prominence > 0 else None
            distance = (
                int(0.15 * fr_hz) if peak_distance is None else peak_distance
            )
            peaks_rel, _ = find_peaks(
                rate_valid,
                height=peak_threshold,
                prominence=prominence,
                distance=distance,
            )
            detected = peaks_rel + valid_slice.start
        else:
            active_mask = rate_valid > (baseline + integ_thr * sigma)
            labeled_transients, num_features = ndimage.label(active_mask)
            integrated_spikes = []
            for feat_id in range(1, num_features + 1):
                feat_idx = np.where(labeled_transients == feat_id)[0]
                area = np.sum(rate_valid[feat_idx]) * dt
                num_spikes = max(1, int(np.round(area)))
                if num_spikes == 1:
                    max_loc = feat_idx[np.argmax(rate_valid[feat_idx])]
                    integrated_spikes.append(max_loc + valid_slice.start)
                else:
                    burst_locs = np.linspace(
                        feat_idx[0], feat_idx[-1], num_spikes + 2
                    )[1:-1]
                    integrated_spikes.extend(
                        int(round(b_loc)) + valid_slice.start
                        for b_loc in burst_locs
                    )
            detected = np.array(sorted(integrated_spikes))

        matched_gt = set()
        tp = 0
        fp = 0
        for event in detected:
            diffs = np.abs(true_spikes - event)
            if len(diffs) > 0 and np.min(diffs) <= tolerance_frames:
                closest_idx = np.argmin(diffs)
                if closest_idx not in matched_gt:
                    tp += 1
                    matched_gt.add(closest_idx)
                else:
                    fp += 1
            else:
                fp += 1

        fn = len(true_spikes) - len(matched_gt)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )
        results.append(
            {
                "Neuron_ID": i,
                "Method": method,
                "GT_Spike_Count": len(true_spikes),
                "Detected_Count": len(detected),
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
            }
        )

    return pd.DataFrame(
        results,
        columns=[
            "Neuron_ID",
            "Method",
            "GT_Spike_Count",
            "Detected_Count",
            "Precision",
            "Recall",
            "F1",
        ],
    )


def sweep_discretization_parameter(
    inferred_rates_matrix,
    gt_spikes_dict,
    peak_det_thr_values=None,
    integ_thr_values=None,
    fr_hz=20.0,
    tolerance_frames=2,
    peak_det_thr=1.2,
    integ_thr=0.5,
    integ_min_spikes=1,
    use_baseline=False,
):
    """Sweep either peak-detection or temporal-integration thresholds.

    Pass exactly one list: ``peak_det_thr_values`` or ``integ_thr_values``.
    Returns one row per evaluated neuron and threshold value. ``use_baseline``
    controls whether the median valid rate is added to the thresholds.
    """
    if (peak_det_thr_values is None) == (integ_thr_values is None):
        raise ValueError(
            "Provide exactly one of peak_det_thr_values or integ_thr_values."
        )

    if peak_det_thr_values is not None:
        method = "peak_detection"
        parameter = "peak_det_thr"
        values = peak_det_thr_values
    else:
        method = "temporal_integration"
        parameter = "integ_thr"
        values = integ_thr_values

    if len(values) == 0:
        raise ValueError(f"{parameter}_values must contain at least one value")

    valid_frames = np.flatnonzero(~np.isnan(inferred_rates_matrix[0]))
    if valid_frames.size == 0:
        raise ValueError("inferred_rates_matrix[0] contains no valid frames")
    valid_slice = slice(int(valid_frames[0]), int(valid_frames[-1]) + 1)

        
    result_frames = []
    for value in values:
        result = discretize_cascade_result(
            inferred_rates_matrix,
            gt_spikes_dict,
            method=method,
            fr_hz=fr_hz,
            tolerance_frames=tolerance_frames,
            valid_slice=valid_slice,
            peak_det_thr=value if method == "peak_detection" else peak_det_thr,
            integ_thr=value if method == "temporal_integration" else integ_thr,
            integ_min_spikes=integ_min_spikes,
            use_baseline=use_baseline,
        )
        result.insert(2, "Parameter", parameter)
        result.insert(3, "Parameter_Value", value)
        result_frames.append(result)

    return pd.concat(result_frames, ignore_index=True)


def sweep_and_compare_find_peaks(
    rates_matrix,
    gt_spikes_dict,
    tolerance_frames=3,
    use_baseline_grid=(False, True),
    k_height_grid=None,
    k_prom_grid=(0.0, 0.2, 0.4, 0.6),
    distance_grid=(1, 2),
    A_gt=None,
    A_oa=None,
    fr_hz=20
):
    """Sweep find_peaks settings across all eligible neurons.

    ``rates_matrix`` and ``gt_spikes_dict`` are indexed by the same neuron IDs
    unless both footprint matrices are provided. With ``A_gt`` and ``A_oa``,
    rates are assumed to be indexed by OnACID component and are aligned to
    ground-truth neuron IDs using :func:`_match_footprints`. Rates returned as
    ``rates_raw`` by ``benchmark_population_trace_inference`` are already
    ground-truth indexed and should not be passed with footprint matrices.

    Returns the full sweep and a comparison of the best configuration for
    each baseline mode, scored on the same eligible neurons.
    """
    rates_matrix = np.asarray(rates_matrix)
    if rates_matrix.ndim != 2:
        raise ValueError("rates_matrix must be two-dimensional")
    if (A_gt is None) != (A_oa is None):
        raise ValueError("A_gt and A_oa must be provided together")

    if A_gt is not None:
        if rates_matrix.shape[0] != A_oa.shape[1]:
            raise ValueError(
                "rates_matrix rows must match the OnACID footprint count"
            )
        if A_gt.shape[1] != len(gt_spikes_dict):
            raise ValueError(
                "Ground-truth footprint count must match gt_spikes_dict"
            )
        matches = _match_footprints(A_gt, A_oa)
        aligned_rates = np.full(
            (A_gt.shape[1], rates_matrix.shape[1]), np.nan, dtype=float
        )
        for gt_id, (oa_id, _) in enumerate(matches):
            if oa_id is not None:
                aligned_rates[gt_id] = rates_matrix[oa_id]
        rates_matrix = aligned_rates
    elif rates_matrix.shape[0] != len(gt_spikes_dict):
        raise ValueError(
            "rates_matrix rows must match the number of ground-truth neurons"
        )

    if k_height_grid is None:
        k_height_grid = np.round(np.linspace(0.1, 1.6, 16), 2)
    k_height_grid = list(k_height_grid)
    k_prom_grid = list(k_prom_grid)
    distance_grid = list(distance_grid)
    use_baseline_grid = list(use_baseline_grid)
    if not k_height_grid or not k_prom_grid or not distance_grid:
        raise ValueError("Parameter grids must each contain at least one value")
    if not use_baseline_grid:
        raise ValueError("use_baseline_grid must contain at least one value")
    if any(distance < 1 for distance in distance_grid):
        raise ValueError("distance_grid values must be at least 1")

    valid_frames = np.flatnonzero(np.isfinite(rates_matrix).any(axis=0))
    if valid_frames.size == 0:
        raise ValueError("rates_matrix contains no valid frames")
    valid_slice = slice(int(valid_frames[0]), int(valid_frames[-1]) + 1)

    rows = []
    n_eligible = 0
    for use_baseline in use_baseline_grid:
        for distance in distance_grid:
            for k_prom in k_prom_grid:
                for k_height in k_height_grid:
                    scores = discretize_cascade_result(
                        rates_matrix,
                        gt_spikes_dict,
                        method="peak_detection",
                        tolerance_frames=tolerance_frames,
                        valid_slice=valid_slice,
                        peak_det_thr=k_height,
                        use_baseline=use_baseline,
                        peak_prominence=k_prom,
                        peak_distance=distance,
                        fr_hz=fr_hz
                    )
                    if scores.empty:
                        raise ValueError(
                            "No neurons are eligible for the parameter sweep"
                        )
                    n_eligible = len(scores)
                    rows.append(
                        {
                            "use_baseline": bool(use_baseline),
                            "k_height": float(k_height),
                            "k_prom": float(k_prom),
                            "distance": int(distance),
                            "Mean_Prec": scores["Precision"].mean(),
                            "Mean_Rec": scores["Recall"].mean(),
                            "Mean_F1": scores["F1"].mean(),
                        }
                    )

    df_grid = (
        pd.DataFrame(rows)
        .sort_values(["Mean_F1", "Mean_Prec"], ascending=False)
        .reset_index(drop=True)
    )

    summary_rows = []
    f1_by_mode = {}
    for use_baseline in use_baseline_grid:
        subset = df_grid[df_grid["use_baseline"] == bool(use_baseline)]
        if subset.empty:
            continue
        best = subset.iloc[0]
        best_scores = discretize_cascade_result(
            rates_matrix,
            gt_spikes_dict,
            method="peak_detection",
            tolerance_frames=tolerance_frames,
            valid_slice=valid_slice,
            peak_det_thr=float(best["k_height"]),
            use_baseline=bool(best["use_baseline"]),
            peak_prominence=float(best["k_prom"]),
            peak_distance=int(best["distance"]),
            fr_hz=fr_hz,
        )
        scores = best_scores.set_index("Neuron_ID")
        f1_by_mode[bool(use_baseline)] = scores["F1"]
        summary_rows.append(
            {
                "use_baseline": bool(best["use_baseline"]),
                "best_k_height": float(best["k_height"]),
                "best_k_prom": float(best["k_prom"]),
                "best_distance": int(best["distance"]),
                "Mean_Prec": float(scores["Precision"].mean()),
                "Mean_Rec": float(scores["Recall"].mean()),
                "Mean_F1": float(scores["F1"].mean()),
                "Prec": (
                    f"{scores['Precision'].mean():.3f} "
                    f"± {scores['Precision'].std():.3f}"
                ),
                "Rec": (
                    f"{scores['Recall'].mean():.3f} "
                    f"± {scores['Recall'].std():.3f}"
                ),
                "F1": (
                    f"{scores['F1'].mean():.3f} "
                    f"± {scores['F1'].std():.3f}"
                ),
            }
        )

    df_comparison = pd.DataFrame(summary_rows)
    print("=" * 72)
    print(f"FIND_PEAKS SWEEP (n={n_eligible} eligible neurons)")
    print("=" * 72)
    for _, row in df_comparison.iterrows():
        print(
            f"use_baseline={str(row['use_baseline']):<5} | "
            f"k_h={row['best_k_height']:.2f}, "
            f"k_p={row['best_k_prom']:.2f}, dist={row['best_distance']} | "
            f"F1={row['F1']} (P={row['Prec']}, R={row['Rec']})"
        )

    if False in f1_by_mode and True in f1_by_mode:
        differences = f1_by_mode[True] - f1_by_mode[False]
        if np.allclose(differences, 0):
            print(
                "Paired Wilcoxon (F1, baseline=True vs False): "
                "identical results (p = 1.0)"
            )
        else:
            statistic, p_value = stats.wilcoxon(
                f1_by_mode[True],
                f1_by_mode[False],
            )
            winner = (
                "use_baseline=True"
                if differences.mean() > 0
                else "use_baseline=False"
            )
            print(
                "Paired Wilcoxon on all-neuron F1 (True vs False): "
                f"W = {statistic:.1f}, p = {p_value:.3e} ({winner}, "
                f"mean ΔF1 = {differences.mean():+.3f})"
            )
    print("=" * 72)

    return df_grid, df_comparison


def plot_discretization_sweep(df_sweep, figsize=(15, 4), dpi=120):
    """Plot mean Precision, Recall, and F1 across the swept threshold values.

    Error bars show the standard error across evaluated neurons.
    """
    required = {"Parameter", "Parameter_Value", "Precision", "Recall", "F1"}
    missing = required.difference(df_sweep.columns)
    if missing:
        raise ValueError(f"df_sweep is missing required columns: {sorted(missing)}")
    if df_sweep.empty:
        raise ValueError("df_sweep must contain at least one result")
    if df_sweep["Parameter"].nunique() != 1:
        raise ValueError("df_sweep must contain results for exactly one parameter")

    parameter = df_sweep["Parameter"].iloc[0]
    grouped = df_sweep.groupby("Parameter_Value", sort=True)
    means = grouped[["Precision", "Recall", "F1"]].mean()
    errors = grouped[["Precision", "Recall", "F1"]].sem().fillna(0)

    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=dpi, sharey=True)
    for ax, metric in zip(axes, ("Precision", "Recall", "F1")):
        ax.errorbar(
            means.index,
            means[metric],
            yerr=errors[metric],
            marker="o",
            linewidth=2,
            capsize=4,
            color="#df1fbf",
        )
        ax.set_title(metric, fontweight="bold")
        ax.set_xlabel(parameter)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, linestyle=":", alpha=0.5)
    axes[0].set_ylabel("Mean score ± SE across neurons")
    fig.suptitle(f"Discretization Performance Sweep: {parameter}", fontweight="bold")
    fig.tight_layout()
    return fig, axes


def plot_discretization_comparison(
    df_disc, save_path=None, mc_comparable_f1_margin=0.05
): 
    """Plot and summarize discretization metrics, including Monte Carlo if present."""
    if mc_comparable_f1_margin < 0:
        raise ValueError("mc_comparable_f1_margin must be non-negative")
    
    # Summary Table 
    print("\n" + "="*68) 
    print("DISCRETIZATION BENCHMARK SUMMARY (N = %d Neurons)" % len(df_disc)) 
    print("="*68) 
    print("Accuracy Metrics:")
    print(f"Peak Detection: Precision = {df_disc['Precision_Peak'].mean():.3f} ± {df_disc['Precision_Peak'].std():.3f} | Recall = {df_disc['Recall_Peak'].mean():.3f} ± {df_disc['Recall_Peak'].std():.3f} | F1 = {df_disc['F1_Peak'].mean():.3f} ± {df_disc['F1_Peak'].std():.3f}") 
    print(f"Temporal Integration: Precision = {df_disc['Precision_Integ'].mean():.3f} ± {df_disc['Precision_Integ'].std():.3f} | Recall = {df_disc['Recall_Integ'].mean():.3f} ± {df_disc['Recall_Integ'].std():.3f} | F1 = {df_disc['F1_Integ'].mean():.3f} ± {df_disc['F1_Integ'].std():.3f}") 
    
    if "F1_CascadeMC" in df_disc.columns:
        print(f"Offline Monte Carlo: Precision = {df_disc['Precision_CascadeMC'].mean():.3f} ± {df_disc['Precision_CascadeMC'].std():.3f} | Recall = {df_disc['Recall_CascadeMC'].mean():.3f} ± {df_disc['Recall_CascadeMC'].std():.3f} | F1 = {df_disc['F1_CascadeMC'].mean():.3f} ± {df_disc['F1_CascadeMC'].std():.3f}")
        mc_f1 = df_disc["F1_CascadeMC"].mean()
        peak_f1_gap = abs(df_disc["F1_Peak"].mean() - mc_f1)
        integration_f1_gap = abs(df_disc["F1_Integ"].mean() - mc_f1)
        print(
            "Comparable to offline Monte Carlo by mean F1?? "
            f"(absolute difference <= {mc_comparable_f1_margin:.2f}): \n"
            f"Peak Detection = {'YES' if peak_f1_gap <= mc_comparable_f1_margin else 'NO'} "
            f"(difference {peak_f1_gap:.3f}); \n"
            f"Temporal Integration = "
            f"{'YES' if integration_f1_gap <= mc_comparable_f1_margin else 'NO'} "
            f"(difference {integration_f1_gap:.3f})"
        )
        paired_comparisons = [
            ("Peak Detection", "F1_Peak"),
            ("Temporal Integration", "F1_Integ"),
        ]
        raw_p_values = []
        comparison_means = []
        for method_name, metric_column in paired_comparisons:
            paired_scores = df_disc[
                [metric_column, "F1_CascadeMC"]
            ].dropna()
            if paired_scores.empty:
                raw_p_values.append(np.nan)
                comparison_means.append((np.nan, 0))
                continue

            differences = (
                paired_scores[metric_column] - paired_scores["F1_CascadeMC"]
            )
            p_value = (
                1.0
                if np.all(differences == 0)
                else stats.wilcoxon(
                    paired_scores[metric_column],
                    paired_scores["F1_CascadeMC"],
                    alternative="two-sided",
                ).pvalue
            )
            raw_p_values.append(p_value)
            comparison_means.append(
                (differences.mean(), len(paired_scores))
            )

        valid_test_indices = [
            index for index, p_value in enumerate(raw_p_values)
            if not np.isnan(p_value)
        ]
        adjusted_p_values = [np.nan] * len(raw_p_values)
        ordered_indices = sorted(
            valid_test_indices, key=lambda index: raw_p_values[index]
        )
        running_adjusted_p = 0.0
        comparison_count = len(ordered_indices)
        for rank, index in enumerate(ordered_indices):
            running_adjusted_p = max(
                running_adjusted_p,
                (comparison_count - rank) * raw_p_values[index],
            )
            adjusted_p_values[index] = min(running_adjusted_p, 1.0)

        print(
            "Paired per-neuron F1 significance "
            "(Wilcoxon signed-rank, Holm-adjusted, alpha=0.05):"
        )
        for index, (method_name, _) in enumerate(paired_comparisons):
            mean_difference, paired_count = comparison_means[index]
            adjusted_p = adjusted_p_values[index]
            if np.isnan(adjusted_p):
                print(f"  {method_name} vs Monte Carlo: no paired scores")
            elif adjusted_p < 0.05:
                winner = (
                    method_name
                    if mean_difference > 0
                    else "Offline Monte Carlo"
                )
                print(
                    f"  {method_name} vs Monte Carlo: {winner} is "
                    f"significantly better "
                    f"(adjusted p={adjusted_p:.4g}, n={paired_count})"
                )
            else:
                print(
                    f"  {method_name} vs Monte Carlo: no significant "
                    f"difference (adjusted p={adjusted_p:.4g}, "
                    f"n={paired_count})"
                )
    print("="*68) 
    # print("Temporal Metrics:")
    if {"Peak_Runtime_ms", "Integration_Runtime_ms"}.issubset(df_disc.columns):
        evaluated_neurons = len(df_disc)
        peak_runtime_ms = df_disc["Peak_Runtime_ms"].sum()
        integration_runtime_ms = df_disc["Integration_Runtime_ms"].sum()
        print(
            "Runtime comparison: \n"
            f"find_peaks = {peak_runtime_ms:.3f} ms "
            f"(sum across {evaluated_neurons} evaluated neurons);\n"
            f"temporal integration = {integration_runtime_ms:.3f} ms "
            f"(sum across {evaluated_neurons} evaluated neurons)"
        )
        if "CascadeMC_Runtime_ms" in df_disc.attrs:
            mc_runtime_ms = df_disc.attrs["CascadeMC_Runtime_ms"]
            mc_neuron_count = df_disc.attrs["CascadeMC_Neuron_Count"]
            print(
                f"offline infer_discrete_spikes = {mc_runtime_ms:.3f} ms "
                f"(all {mc_neuron_count} neurons; "
                f"{mc_runtime_ms / mc_neuron_count:.3f} ms/neuron)"
            )
    print("="*68) 
    # Reshape for Seaborn grouped bar plot 
    comparison_metrics = [
        'Precision_Peak', 'Recall_Peak', 'F1_Peak',
        'Precision_Integ', 'Recall_Integ', 'F1_Integ',
    ]
    if "F1_CascadeMC" in df_disc.columns:
        comparison_metrics.extend(
            ['Precision_CascadeMC', 'Recall_CascadeMC', 'F1_CascadeMC']
        )
    df_melt = pd.melt( 
        df_disc, 
        id_vars=['Neuron_ID'], 
        value_vars=comparison_metrics, 
        var_name='Metric_Method', 
        value_name='Score' 
    ) 
    df_melt['Metric'] = df_melt['Metric_Method'].apply(lambda x: x.split('_')[0]) 
    df_melt['Method'] = df_melt['Metric_Method'].apply(
        lambda x: (
            'Offline Monte Carlo' if 'CascadeMC' in x
            else 'Peak Detection' if 'Peak' in x
            else 'Temporal Integration'
        )
    )
    palette = {
        "Peak Detection": "#e28cc6",
        "Temporal Integration": "#a2f3a2",
    }
    if "Offline Monte Carlo" in df_melt["Method"].values:
        palette["Offline Monte Carlo"] = "#7ca6d8"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150) 
    # Left: Grouped Barplot of Precision, Recall, and F1 
    sns.barplot( 
        data=df_melt, 
        x='Metric', 
        y='Score', 
        hue='Method', 
        palette=palette,
        errorbar='se', 
        capsize=0.08, 
        err_kws={'linewidth': 1.5}, 
        ax=axes[0] 
    ) 
    axes[0].set_title("Population Metric Comparison (Mean ± SE)", fontweight='bold') 
    axes[0].set_ylim(0, 1.05) 
    axes[0].set_ylabel("Score", fontweight='bold') 
    axes[0].set_xlabel("") 
    axes[0].legend(frameon=True, facecolor='white', framealpha=0.9) 
    sns.despine(ax=axes[0], top=True, right=True) 
    # Right: Direct F1 Paired Scatter 
    axes[1].scatter(df_disc['F1_Peak'], df_disc['F1_Integ'], color="#e28cc6", alpha=0.7, edgecolors='w', s=55) 
    axes[1].plot([0, 1], [0, 1], linestyle="--", lw=1.5, alpha=0.7, label='Identity (Equal F1)', color="#406840") 
    axes[1].set_xlabel("F1 Score (Peak Detection)", fontweight='bold') 
    axes[1].set_ylabel("F1 Score (Temporal Integration)", fontweight='bold') 
    axes[1].set_title("Paired Neuron F1 Comparison", fontweight='bold') 
    axes[1].set_xlim(0, 1.02) 
    axes[1].set_ylim(0, 1.02) 
    axes[1].legend(loc='lower right') 
    sns.despine(ax=axes[1], top=True, right=True) 
    plt.tight_layout() 
    if save_path: 
        plt.savefig(save_path, dpi=300, bbox_inches='tight') 
    plt.show()



def run_cascade_find_peaks_pipeline(
        cnm_obj, gt_spikes_dict, A_gt, model_name, model_dir, fr_hz=20.0,
        peak_thr_k=0.2, tol_frames=2, init_batch=500, device="cpu",
        Y_movie=None, stream_input="onacid_c", use_baseline=False,
):
    """Run streaming CASCADE inference and score spatially matched neurons.

    Trace normalization, noise-level model selection, and ensemble averaging
    follow ``cascade.predict``. Detection times are model target-frame indices.
    ``stream_input`` selects OnACID-C or Raw ROI traces from OnACID footprints.
    Raw ROI mode requires ``Y_movie``. When a movie is provided, GT-footprint
    Raw ROI results are also reported as an offline reference. Streaming peaks
    are confirmed one frame after their timestamp. ``use_baseline`` adds the
    calibration median rate to the sigma-scaled peak threshold.
    """

    #download model selected if not yet
    model_dir = Path(model_dir)
    model_path = model_dir / model_name
    config_path = model_path / "config.yaml"
    if not config_path.is_file():
        cascade.download_model(
            model_name,
            model_folder=str(model_dir),
            verbose=1,
        )
    if not config_path.is_file():
        raise FileNotFoundError(
            f"CASCADE model download completed without creating {config_path}"
        )

    # print(model_name)

    model_config = cascade.config.read_config(str(config_path))
    model_paths = cascade.get_model_paths(str(model_path))
    model_noise_levels = model_config["noise_levels"]
    window_size = int(model_config["windowsize"])
    before_frac = 1.0
    inference_device = torch.device(device)
    
    # 1. Extract DFF traces from OnACID object (K_neurons x T_frames) 
    C_oa = np.asarray(cnm_obj.estimates.C)
    K_neurons = C_oa.shape[0]
    T_total = C_oa.shape[1]
    print(T_total)
    print(C_oa.shape)
    if not 0 <= init_batch < T_total:
        raise ValueError("init_batch must be within the trace's frame range")
    if T_total < window_size:
        raise ValueError(
            f"Traces must contain at least {window_size} frames for this model"
        )
    if fr_hz <= 0:
        raise ValueError("fr_hz must be positive")
    if stream_input not in {"onacid_c", "raw_roi"}:
        raise ValueError("stream_input must be 'onacid_c' or 'raw_roi'")

    A_oa = cnm_obj.estimates.A
    if A_oa.shape[1] != K_neurons:
        raise ValueError("OnACID footprint count must match the trace count")
    matched_oa_indices = _match_footprints(A_gt, A_oa)
    matched_pairs = [
        (gt_i, oa_j)
        for gt_i, (oa_j, _) in enumerate(matched_oa_indices)
        if oa_j is not None
    ]
    if not matched_pairs:
        raise ValueError("No one-to-one footprint matches exceeded Jaccard 0.1")

    if stream_input == "raw_roi":
        if Y_movie is None:
            raise ValueError("Y_movie is required when stream_input='raw_roi'")
        if Y_movie.ndim != 3 or Y_movie.shape[2] < T_total:
            raise ValueError(
                "Y_movie must have shape (height, width, frames) and contain "
                "all OnACID trace frames"
            )
        d1, d2 = Y_movie.shape[:2]
        if A_oa.shape[0] != d1 * d2:
            raise ValueError(
                "OnACID footprints must match the Y_movie spatial dimensions"
            )

        raw_roi_traces = []
        for oa_j in range(K_neurons):
            footprint = A_oa[:, oa_j]
            if hasattr(footprint, "toarray"):
                footprint = footprint.toarray()
            footprint = np.asarray(footprint).reshape(-1)
            footprint_image = footprint.reshape((d1, d2), order="F")
            roi_mask = footprint_image > 0.2 * np.max(footprint_image)
            if not np.any(roi_mask):
                raise ValueError(
                    f"OnACID footprint {oa_j} has no pixels for Raw ROI extraction"
                )
            raw_pixels = np.mean(Y_movie[roi_mask, :T_total], axis=0)
            raw_roi_traces.append(_robust_dff(raw_pixels))
        dff_traces = np.vstack(raw_roi_traces)
        stream_name = "Raw ROI (OnACID footprints)"
    else:
        dff_traces = np.vstack([_robust_dff(trace) for trace in C_oa])
        stream_name = "OnACID-C"
    sigmas = np.maximum(np.std(dff_traces[:, :init_batch], axis=1), 1e-4)

    trace_noise_levels = cascade.utils.calculate_noise_levels(
        dff_traces[:, :init_batch], model_config["sampling_rate"]
    )
    noise_differences = (
        trace_noise_levels[:, None] - np.asarray(model_noise_levels)[None, :]
    )
    best_model_indices = np.argmin(np.abs(noise_differences), axis=1)

    model_groups = []
    for model_idx, noise_level in enumerate(model_noise_levels):
        neuron_indices = np.flatnonzero(best_model_indices == model_idx)
        if neuron_indices.size == 0:
            continue
        weight_paths = model_paths.get(noise_level, [])
        if not weight_paths:
            raise FileNotFoundError(
                f"No CASCADE weights found for noise level {noise_level} "
                f"in {model_path}"
            )
        models = []
        for weight_path in weight_paths:
            model = cascade.utils.define_model(
                filter_sizes=model_config["filter_sizes"],
                filter_numbers=model_config["filter_numbers"],
                dense_expansion=model_config["dense_expansion"],
                windowsize=model_config["windowsize"],
                loss_function=model_config["loss_function"],
                optimizer=model_config["optimizer"],
            )
            model.load_state_dict(
                torch.load(weight_path, map_location=inference_device)
            )
            models.append(model.to(inference_device).eval())
        model_groups.append((neuron_indices, models))

    streaming_frames = T_total - init_batch
    
    budget_ms = 1000.0 / fr_hz # e.g., 50.0 ms for 20 Hz 
    
    frame_latencies = []
    predicted_rates = np.full(
        (K_neurons, streaming_frames), np.nan, dtype=np.float32
    )
    all_predicted_rates = np.full((K_neurons, T_total), np.nan, dtype=np.float32)
    detected_spikes = {i: [] for i in range(K_neurons)}

    target_offset = int(before_frac * window_size - 1)
    prediction_delay = window_size - 1 - target_offset
    first_valid_target = int(before_frac * window_size)
    last_valid_target = T_total - int((1.0 - before_frac) * window_size)
    stream_start = window_size - 1
    rate_thresholds = None

    print(
        f"Running CASCADE + find_peaks pipeline across {streaming_frames} frames..."
    )
    print(
        f"CASCADE target-frame delay: {prediction_delay} frames "
        f"(before_frac={before_frac:g})"
    )
    print(f"CASCADE noise levels selected using frames 0:{init_batch}.")

    for t in range(stream_start, T_total):
        t_start = time.perf_counter()
        window_start = t - window_size + 1
        window_stop = t + 1
        window_data = dff_traces[:, window_start:window_stop]
        if window_data.shape[1] != window_size:
            raise ValueError(
                "CASCADE window length mismatch: "
                f"t={t}, slice={window_start}:{window_stop}, "
                f"trace_frames={dff_traces.shape[1]}, "
                f"expected={window_size}, actual={window_data.shape[1]}. "
                "Check whether the input traces include the init_batch prefix."
            )
        window_tensor = torch.from_numpy(window_data).unsqueeze(-1).to(
            inference_device, dtype=torch.float32
        )
        curr_rate = np.zeros(K_neurons, dtype=np.float32)
        with torch.no_grad():
            for neuron_indices, models in model_groups:
                group_input = window_tensor[neuron_indices]
                ensemble_rates = [
                    model(group_input).reshape(-1).cpu().numpy()
                    for model in models
                ]
                curr_rate[neuron_indices] = np.mean(
                    ensemble_rates, axis=0
                )
        curr_rate = np.maximum(curr_rate, 0.0)

        target_frame = t - prediction_delay
        if first_valid_target <= target_frame < last_valid_target:
            all_predicted_rates[:, target_frame] = curr_rate
            if target_frame >= init_batch:
                predicted_rates[:, target_frame - init_batch] = curr_rate

            if target_frame == init_batch:
                calibration_rates = all_predicted_rates[
                    :, first_valid_target:init_batch
                ]
                rate_thresholds = peak_thr_k * np.std(calibration_rates, axis=1)
                if use_baseline:
                    rate_thresholds += np.median(calibration_rates, axis=1)

            if (
                target_frame > init_batch
                and rate_thresholds is not None
            ):
                for k in range(K_neurons):
                    if rate_thresholds[k] <= 0:
                        continue
                    local_rates = all_predicted_rates[
                        k, target_frame - 2 : target_frame + 1
                    ]
                    peak_indices, _ = find_peaks(
                        local_rates,
                        height=rate_thresholds[k],
                        distance=1,
                    )
                    if 1 in peak_indices:
                        detected_spikes[k].append(target_frame - 1)

            if target_frame >= init_batch:
                frame_latencies.append(
                    (time.perf_counter() - t_start) * 1000.0
                )
        
    # 3. Compare rates with the benchmark's smoothed-spike correlation metric.
    correlation_sigma = int(round(0.100 * fr_hz))
    correlation_list = []
    for gt_i, oa_j in matched_pairs:
        spikes = np.asarray(gt_spikes_dict[gt_i])
        spikes = spikes[(spikes >= 0) & (spikes < T_total)]
        if len(spikes) < 3:
            continue

        gt_raster = np.zeros(T_total, dtype=np.float32)
        gt_raster[spikes.astype(int)] = 1.0
        gt_smoothed = gaussian_filter1d(gt_raster, sigma=correlation_sigma)
        rate = predicted_rates[oa_j]
        valid_mask = np.isfinite(rate)
        if np.count_nonzero(valid_mask) < 2:
            continue

        gt_valid = gt_smoothed[init_batch:][valid_mask]
        rate_valid = rate[valid_mask]
        corr = (
            np.corrcoef(gt_valid, rate_valid)[0, 1]
            if np.std(gt_valid) > 0 and np.std(rate_valid) > 0
            else 0.0
        )
        correlation_list.append(corr)
        # print(
            # f"GT neuron {gt_i} / OnACID component {oa_j}: "
            # f"Pearson r = {corr:.4f}"
        # )

    if correlation_list:
        print(
            f"CASCADE {stream_name} streaming rate correlation "
            f"(100 ms-smoothed GT spikes, "
            f"{len(correlation_list)} neurons; valid streaming frames): "
            f"mean r = {np.mean(correlation_list):.4f}, "
            f"median r = {np.median(correlation_list):.4f}"
        )
    else:
        print(
            "Cascade rate correlation not available: no matched neurons "
            "had at least 3 GT spikes and enough valid rate frames."
        )

    if Y_movie is not None:
        d1, d2 = Y_movie.shape[:2]
        raw_roi_dff = np.zeros((len(gt_spikes_dict), T_total), dtype=np.float32)
        for gt_i in range(raw_roi_dff.shape[0]):
            footprint = A_gt[:, gt_i]
            if hasattr(footprint, "toarray"):
                footprint = footprint.toarray()
            footprint = np.asarray(footprint).reshape(-1)
            footprint_image = footprint.reshape((d1, d2), order="F")
            roi_mask = footprint_image > 0.2 * np.max(footprint_image)
            if np.any(roi_mask):
                raw_pixels = np.mean(Y_movie[roi_mask, :T_total], axis=0)
                raw_roi_dff[gt_i] = _robust_dff(raw_pixels)

        raw_roi_rates = cascade.predict(
            model_name,
            raw_roi_dff,
            model_folder=str(model_dir),
            verbosity=False,
            device=inference_device,
        )
        raw_valid_mask = ~np.isnan(raw_roi_rates[0, :])
        raw_roi_correlations = []
        for gt_i in range(raw_roi_rates.shape[0]):
            spikes = np.asarray(gt_spikes_dict[gt_i])
            spikes = spikes[spikes < T_total]
            if len(spikes) < 3:
                continue

            gt_raster = np.zeros(T_total)
            gt_raster[spikes.astype(int)] = 1.0
            gt_smoothed = gaussian_filter1d(
                gt_raster, sigma=int(round(0.100 * fr_hz))
            )[raw_valid_mask]
            rate = raw_roi_rates[gt_i, raw_valid_mask]
            corr = (
                np.corrcoef(gt_smoothed, rate)[0, 1]
                if np.std(rate) > 0
                else 0.0
            )
            raw_roi_correlations.append(corr)

        if raw_roi_correlations:
            print(
                "CASCADE on Raw ROI (Causal): "
                f"Median r = {np.median(raw_roi_correlations):.3f} "
                f"(Mean: {np.mean(raw_roi_correlations):.3f}; "
                f"N = {len(raw_roi_correlations)})"
            )
        else:
            print(
                "CASCADE on Raw ROI (Causal): correlation not available; "
                "no neurons had at least 3 GT spikes."
            )

        benchmark_peaks = benchmark_discretization_methods(
            inferred_rates_matrix=raw_roi_rates,
            gt_spikes_dict=gt_spikes_dict,
            fr_hz=fr_hz,
            tolerance_frames=tol_frames,
            valid_slice=slice(first_valid_target, last_valid_target),
            peak_det_thr=peak_thr_k,
            integ_thr=0.2,
            integ_min_spikes=0,
            use_baseline=use_baseline,
        )
        if not benchmark_peaks.empty:
            print(
                "Offline Raw ROI find_peaks benchmark "
                f"(valid frames {first_valid_target}:{last_valid_target}): "
                f"Precision = {benchmark_peaks['Precision_Peak'].mean():.3f} "
                f"± {benchmark_peaks['Precision_Peak'].std():.3f} | "
                f"Recall = {benchmark_peaks['Recall_Peak'].mean():.3f} "
                f"± {benchmark_peaks['Recall_Peak'].std():.3f} | "
                f"F1 = {benchmark_peaks['F1_Peak'].mean():.3f} "
                f"± {benchmark_peaks['F1_Peak'].std():.3f}"
            )
        else:
            print("Offline Raw ROI find_peaks benchmark: no neurons evaluated.")

        streaming_window_peaks = benchmark_discretization_methods(
            inferred_rates_matrix=raw_roi_rates,
            gt_spikes_dict=gt_spikes_dict,
            fr_hz=fr_hz,
            tolerance_frames=tol_frames,
            valid_slice=slice(init_batch, last_valid_target),
            peak_det_thr=peak_thr_k,
            integ_thr=0.2,
            integ_min_spikes=0,
            use_baseline=use_baseline,
        )
        if not streaming_window_peaks.empty:
            print(
                "Offline Raw ROI find_peaks benchmark "
                f"(streaming window {init_batch}:{last_valid_target}): "
                f"Precision = "
                f"{streaming_window_peaks['Precision_Peak'].mean():.3f} "
                f"± {streaming_window_peaks['Precision_Peak'].std():.3f} | "
                f"Recall = "
                f"{streaming_window_peaks['Recall_Peak'].mean():.3f} "
                f"± {streaming_window_peaks['Recall_Peak'].std():.3f} | "
                f"F1 = {streaming_window_peaks['F1_Peak'].mean():.3f} "
                f"± {streaming_window_peaks['F1_Peak'].std():.3f}"
            )
        else:
            print(
                "Offline Raw ROI find_peaks benchmark "
                f"(streaming window {init_batch}:{last_valid_target}): "
                "no neurons evaluated."
            )

        comparison_stop = min(T_total, last_valid_target)
        comparison_frames = np.arange(init_batch, comparison_stop)
        paired_correlations = []
        for gt_i, oa_j in matched_pairs:
            spikes = np.asarray(gt_spikes_dict[gt_i])
            spikes = spikes[(spikes >= 0) & (spikes < T_total)]
            if len(spikes) < 3:
                continue

            gt_raster = np.zeros(T_total, dtype=np.float32)
            gt_raster[spikes.astype(int)] = 1.0
            gt_smoothed = gaussian_filter1d(
                gt_raster, sigma=int(round(0.100 * fr_hz))
            )[comparison_frames]
            raw_rate = raw_roi_rates[gt_i, comparison_frames]
            stream_rate = predicted_rates[
                oa_j, comparison_frames - init_batch
            ]
            valid = np.isfinite(raw_rate) & np.isfinite(stream_rate)
            if np.count_nonzero(valid) < 2:
                continue

            gt_valid = gt_smoothed[valid]
            raw_valid = raw_rate[valid]
            stream_valid = stream_rate[valid]
            raw_corr = (
                np.corrcoef(gt_valid, raw_valid)[0, 1]
                if np.std(gt_valid) > 0 and np.std(raw_valid) > 0
                else 0.0
            )
            stream_corr = (
                np.corrcoef(gt_valid, stream_valid)[0, 1]
                if np.std(gt_valid) > 0 and np.std(stream_valid) > 0
                else 0.0
            )
            paired_correlations.append(
                (
                    gt_i,
                    oa_j,
                    raw_corr,
                    stream_corr,
                    comparison_frames[valid],
                    gt_valid,
                    raw_valid,
                    stream_valid,
                )
            )

        if paired_correlations:
            raw_corrs = np.asarray([row[2] for row in paired_correlations])
            stream_corrs = np.asarray([row[3] for row in paired_correlations])
            print(
                "Same-window matched rate correlations "
                f"(frames {init_batch}:{comparison_stop}): "
                f"GT-footprint Raw ROI median r = {np.median(raw_corrs):.3f}, "
                f"{stream_name} median r = {np.median(stream_corrs):.3f}"
            )

            representative = paired_correlations[
                np.argsort(stream_corrs)[len(stream_corrs) // 2]
            ]
            (
                gt_i,
                oa_j,
                raw_corr,
                stream_corr,
                representative_frames,
                gt_values,
                raw_values,
                stream_values,
            ) = representative


    # 4. Evaluate matched OnACID components against their GT neurons.
    prec_list, rec_list, f1_list = [], [], []
    evaluation_stop = min(T_total, last_valid_target)
    evaluation_frames = evaluation_stop - init_batch
    if evaluation_frames > 0:
        matched_component_rates = np.vstack(
            [
                predicted_rates[oa_j, :evaluation_frames]
                for _, oa_j in matched_pairs
            ]
        )
        matched_gt_spikes = {
            match_i: np.asarray(gt_spikes_dict[gt_i]) - init_batch
            for match_i, (gt_i, _) in enumerate(matched_pairs)
        }
        same_rates_offline_peaks = benchmark_discretization_methods(
            inferred_rates_matrix=matched_component_rates,
            gt_spikes_dict=matched_gt_spikes,
            fr_hz=fr_hz,
            tolerance_frames=tol_frames,
            valid_slice=slice(0, evaluation_frames),
            peak_det_thr=peak_thr_k,
            integ_thr=0.2,
            integ_min_spikes=0,
            use_baseline=use_baseline,
        )
        if not same_rates_offline_peaks.empty:
            print(
                f"Offline find_peaks on the same {stream_name} rates "
                f"(matched neurons; frames {init_batch}:{evaluation_stop}): "
                f"Precision = "
                f"{same_rates_offline_peaks['Precision_Peak'].mean():.3f} "
                f"± {same_rates_offline_peaks['Precision_Peak'].std():.3f} | "
                f"Recall = "
                f"{same_rates_offline_peaks['Recall_Peak'].mean():.3f} "
                f"± {same_rates_offline_peaks['Recall_Peak'].std():.3f} | "
                f"F1 = {same_rates_offline_peaks['F1_Peak'].mean():.3f} "
                f"± {same_rates_offline_peaks['F1_Peak'].std():.3f}"
            )
        else:
            print(
                f"Offline find_peaks on the same {stream_name} rates: "
                "no neurons evaluated."
            )

    for gt_i, oa_j in matched_pairs:
        gt = np.asarray(gt_spikes_dict[gt_i])
        gt_valid = gt[(gt >= init_batch) & (gt < evaluation_stop)]
        if gt_valid.size == 0:
            continue

        detections = np.asarray(detected_spikes[oa_j])
        detections = detections[
            (detections >= init_batch) & (detections < evaluation_stop)
        ]
        matched_gt = set()
        tp = 0
        fp = 0

        for detection in detections:
            differences = np.abs(gt_valid - detection)
            if differences.size and np.min(differences) <= tol_frames:
                best_idx = int(np.argmin(differences))
                if best_idx not in matched_gt:
                    tp += 1
                    matched_gt.add(best_idx)
                else:
                    fp += 1
            else:
                fp += 1

        fn = len(gt_valid) - len(matched_gt)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        prec_list.append(precision)
        rec_list.append(recall)
        f1_list.append(f1)

    if not f1_list:
        raise ValueError("No matched ground-truth neurons had spikes to evaluate")
    if not frame_latencies:
        raise ValueError("No streaming frames were processed")
        
    # 5. Print Summary Report 
    mean_lat = np.mean(frame_latencies) 
    max_lat = np.max(frame_latencies) 
    within_budget_pct = 100.0 * np.mean(np.asarray(frame_latencies) <= budget_ms) 
    
    print("=" * 60)
    print(f"STREAMING REPLAY {stream_name} + FIND_PEAKS PERFORMANCE")
    print("=" * 60) 
    print(f"One-to-one footprint matches: {len(matched_pairs)}")
    print(f"Neurons Evaluated: {len(f1_list)}")
    if correlation_list:
        print(
            f"Rate correlation mean/median: {np.mean(correlation_list):.4f} / "
            f"{np.median(correlation_list):.4f}"
        )
    print(f"Discretization Method: find_peaks (k = {peak_thr_k} * sigma)") 
    print( f"Precision: {np.mean(prec_list):.4f} ±" f" {np.std(prec_list):.4f}" ) 
    print( f"Recall: {np.mean(rec_list):.4f} ±" f" {np.std(rec_list):.4f}" ) 
    print( f"F1-Score: {np.mean(f1_list):.4f} ±" f" {np.std(f1_list):.4f}" ) 
    print("-" * 60) 
    print(f"Mean Model/Detector Time: {mean_lat:.2f} ms per frame")
    print(
        "Median Model/Detector Time: "
        f"{np.median(frame_latencies):.2f} ms per frame"
    )
    print( "95th Percentile: " f" {np.percentile(frame_latencies, 95):.2f} ms per frame" ) 
    print( "99th Percentile: " f" {np.percentile(frame_latencies, 99):.2f} ms per frame" ) 
    print(f"Max Processing Time: {max_lat:.2f} ms per frame") 
    print(f"Frame Budget: {budget_ms:.2f} ms ({fr_hz:g} Hz)")
    print(f"Model/Detector Frames Within Budget: {within_budget_pct:.1f}%")
    print(
        "Timing excludes full-recording ROI extraction, dF/F preprocessing, "
        "and noise-level model selection."
    )
    print("=" * 60) 
    
    reported_spikes = {
        k: [frame for frame in spikes if frame >= init_batch]
        for k, spikes in detected_spikes.items()
    }
    return predicted_rates, reported_spikes, frame_latencies


import time
from collections import deque
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
from cascade2p import cascade


class CausalCascadeStreamer:
    """
    Strictly causal frame-by-frame movie-to-spike streamer:
      1. Extracts spatial footprints W from `cnm.estimates.A` (or `A_gt`) during `calibrate()`.
      2. On each incoming 2D camera frame `frame_2d` in `step()`, projects pixels onto W
         (`W.T @ frame_flat`), updates causal rolling-median dF/F, runs CASCADE, and emits
         discrete spike triggers at `target_idx - 1` (total lag = F_future + 1 frames).
    """

    def __init__(
        self,
        model_name: str,
        models_dir: str | Path,
        fr_hz: float,
        k_height: float = 0.35,
        k_prom: float = 0.20,
        distance: int = 1,
        dff_window: int = 61,
        rate_history_len: int = 15,
        jaccard_thr: float = 0.2,
        device: str = "cpu",
    ):
        self.fr_hz = float(fr_hz)
        self.k_height = float(k_height)
        self.k_prom = float(k_prom)
        self.distance = int(distance)
        self.dff_window = int(dff_window)
        self.rate_history_len = int(rate_history_len)
        self.jaccard_thr = float(jaccard_thr)
        self.device = torch.device(device)

        model_path = Path(models_dir) / model_name
        self.cfg = cascade.config.read_config(str(model_path / "config.yaml"))
        self.model_paths = cascade.get_model_paths(str(model_path))

        self.window_size = int(self.cfg["windowsize"]) # model dependent
        self.before_frac = float(self.cfg["before_frac"]) # model dependent
        self.target_offset = int(round(self.before_frac * (self.window_size - 1))) # position 0 to start prediction
        self.future_frames = (self.window_size - 1) - self.target_offset #how many frames to look after t
        self.noise_levels = np.asarray(self.cfg["noise_levels"], dtype=float) # model dependent

        # Runtime state populated in calibrate()
        self.W = None
        self.matched_gt_ids = None
        self.n_neurons = None
        self.raw_buf = None
        self.dff_buf = None
        self.rate_buf = None
        self.noise_groups = {}
        self.rate_sigmas = None
        self.last_spike_target = None
        self.calibrated = False

    def _build_spatial_weights(self, cnm=None, A_gt=None):
        """
        Builds normalized spatial projection matrix W of shape (n_pixels, n_active)
        from `cnm.estimates.A` (matched to `A_gt` if provided) or directly from `A_gt`.
        """
        if cnm is None and A_gt is None:
            raise ValueError("Provide at least one of `cnm` or `A_gt`.")

        A_gt_dense = None
        if A_gt is not None:
            A_gt_dense = A_gt.toarray() if hasattr(A_gt, "toarray") else np.asarray(A_gt, dtype=np.float32)

        if cnm is None:
            W = np.maximum(A_gt_dense, 0.0).astype(np.float32)
            W /= np.maximum(W.sum(axis=0, keepdims=True), 1e-8)
            return W, np.arange(W.shape[1])

        A_oa = cnm.estimates.A.toarray() if hasattr(cnm.estimates.A, "toarray") else np.asarray(cnm.estimates.A, dtype=np.float32)

        if A_gt_dense is None:
            W = np.maximum(A_oa, 0.0).astype(np.float32)
            W /= np.maximum(W.sum(axis=0, keepdims=True), 1e-8)
            return W, np.arange(W.shape[1])

        matches = _match_footprints(
            A_gt_dense,
            A_oa,
            jaccard_threshold=self.jaccard_thr,
        )
        gt_matched = np.asarray(
            [gt_i for gt_i, (oa_i, _) in enumerate(matches) if oa_i is not None],
            dtype=np.int64,
        )
        oa_matched = np.asarray(
            [oa_i for oa_i, _ in matches if oa_i is not None],
            dtype=np.int64,
        )

        if len(gt_matched) == 0:
            raise RuntimeError(f"No spatial footprints matched with Jaccard >= {self.jaccard_thr}.")

        W = np.maximum(A_oa[:, oa_matched], 0.0).astype(np.float32)
        W /= np.maximum(W.sum(axis=0, keepdims=True), 1e-8)
        return W, gt_matched

    def calibrate(self, init_movie: np.ndarray, cnm=None, A_gt=None):
        """
        Calibrate spatial footprints, noise-level ensembles, and rate thresholds
        on an initial movie block `init_movie` of shape (H, W, T_init).
        """
        if init_movie.ndim != 3:
            raise ValueError(f"Expected 3D movie (H, W, T_init), got {init_movie.shape}.")
        H, W_dim, t_init = init_movie.shape
        if t_init < self.window_size + 10:
            raise ValueError(f"Need at least {self.window_size + 10} calibration frames.")

        # 1. Build spatial projection matrix W and extract initial raw ROI traces
        self.W, self.matched_gt_ids = self._build_spatial_weights(cnm=cnm, A_gt=A_gt)
        self.n_neurons = self.W.shape[1]

        Y_init_flat = init_movie.reshape(H * W_dim, t_init, order="F").astype(np.float32)
        init_raw_traces = self.W.T @ Y_init_flat  # (N_neurons, t_init)

        # 2. Causal rolling-median dF/F over calibration block
        dff_init = np.zeros_like(init_raw_traces, dtype=np.float32)
        for t in range(t_init):
            start = max(0, t - self.dff_window + 1)
            f0 = np.median(init_raw_traces[:, start : t + 1], axis=1)
            dff_init[:, t] = (init_raw_traces[:, t] - f0) / np.maximum(f0, 1e-6)

        # 3. Match standardized noise levels and load PyTorch ensembles once
        trace_noise = cascade.utils.calculate_noise_levels(dff_init, self.fr_hz)
        best_idx = np.argmin(np.abs(trace_noise[:, None] - self.noise_levels[None, :]), axis=1)

        self.noise_groups.clear()
        for m_idx, nl in enumerate(self.noise_levels):
            neurons = np.flatnonzero(best_idx == m_idx)
            if neurons.size == 0:
                continue
            nets = []
            for w_path in self.model_paths[nl]:
                net = cascade.utils.define_model(
                    filter_sizes=self.cfg["filter_sizes"],
                    filter_numbers=self.cfg["filter_numbers"],
                    dense_expansion=self.cfg["dense_expansion"],
                    windowsize=self.window_size,
                    loss_function=self.cfg["loss_function"],
                    optimizer=self.cfg["optimizer"],
                )
                net.load_state_dict(torch.load(w_path, map_location=self.device))
                net.to(self.device).eval()
                nets.append(net)
            self.noise_groups[nl] = (neurons, nets)

        # 4. Warm up rate statistics on calibration windows
        n_win = t_init - self.window_size + 1
        windows = np.stack([dff_init[:, i : i + self.window_size] for i in range(n_win)], axis=0)
        calib_rates = np.zeros((self.n_neurons, n_win), dtype=np.float32)

        with torch.no_grad():
            for nl, (neurons, nets) in self.noise_groups.items():
                inp = torch.from_numpy(windows[:, neurons, :]).unsqueeze(-1).to(self.device)
                flat_inp = inp.reshape(n_win * len(neurons), self.window_size, 1)
                preds = [net(flat_inp).reshape(n_win, len(neurons)).cpu().numpy() for net in nets]
                calib_rates[neurons, :] = np.maximum(np.mean(preds, axis=0).T, 0.0)

        self.rate_sigmas = np.maximum(np.std(calib_rates, axis=1), 1e-4)

        # 5. Seed causal ring buffers with the end of the calibration block
        self.raw_buf = deque(
            [init_raw_traces[:, t].copy() for t in range(max(0, t_init - self.dff_window), t_init)],
            maxlen=self.dff_window,
        )
        self.dff_buf = deque(
            [dff_init[:, t].copy() for t in range(t_init - self.window_size, t_init)],
            maxlen=self.window_size,
        )
        self.rate_buf = deque(
            [calib_rates[:, k].copy() for k in range(max(0, n_win - self.rate_history_len), n_win)],
            maxlen=self.rate_history_len,
        )
        self.last_spike_target = np.full(self.n_neurons, -10_000, dtype=int)
        self.calibrated = True

    def step(self, frame_2d: np.ndarray, current_frame_idx: int):
        """
        Process 1 incoming 2D camera frame `frame_2d` (H, W) at `current_frame_idx`.
        Includes spatial ROI dot-product, causal dF/F, CASCADE inference, and peak detection.
        """
        t0 = time.perf_counter()

        # 1. Spatial ROI fluorescence extraction from 2D camera frame
        y_flat = frame_2d.ravel(order="F").astype(np.float32)
        raw_frame_vec = self.W.T @ y_flat  # (N_neurons,)

        # 2. Causal rolling-median dF/F update
        self.raw_buf.append(raw_frame_vec)
        raw_hist = np.stack(self.raw_buf, axis=1)
        f0 = np.median(raw_hist, axis=1)
        dff_t = (raw_frame_vec - f0) / np.maximum(f0, 1e-6)
        self.dff_buf.append(dff_t)

        # 3. Single-step CASCADE ensemble forward pass
        win = np.stack(self.dff_buf, axis=1).astype(np.float32)
        rate_vec = np.zeros(self.n_neurons, dtype=np.float32)
        target_idx = current_frame_idx - self.future_frames

        with torch.no_grad():
            for nl, (neurons, nets) in self.noise_groups.items():
                inp = torch.from_numpy(win[neurons, :]).unsqueeze(-1).to(self.device)
                preds = [net(inp).squeeze(-1).cpu().numpy() for net in nets]
                rate_vec[neurons] = np.maximum(np.mean(preds, axis=0), 0.0)

        self.rate_buf.append(rate_vec)

        # 4. Online peak confirmation at `target_idx - 1`
        confirmed_spikes = []
        confirmed_idx = target_idx - 1
        if len(self.rate_buf) >= 3:
            hist = np.stack(self.rate_buf, axis=1)
            candidate_pos = hist.shape[1] - 2

            for i in range(self.n_neurons):
                if (confirmed_idx - self.last_spike_target[i]) < self.distance:
                    continue
                sig = self.rate_sigmas[i]
                peaks, _ = find_peaks(
                    hist[i],
                    height=self.k_height * sig,
                    prominence=self.k_prom * sig if self.k_prom > 0 else None,
                )
                if candidate_pos in peaks:
                    confirmed_spikes.append(i)
                    self.last_spike_target[i] = confirmed_idx

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return target_idx, rate_vec, confirmed_spikes, elapsed_ms


def evaluate_movie_streaming_replay(
    streamer: CausalCascadeStreamer,
    Y_movie: np.ndarray,
    gt_spikes_dict: dict,
    cnm=None,
    A_gt=None,
    init_frames: int = 500,
    tolerance_frames: int = 3,
    smooth_sigma_ms: float = 25.0,
):
    """
    Runs end-to-end causal movie-to-spike streaming replay using `Y_movie` (H, W, T)
    and spatial footprints from `cnm` (or `A_gt`), then prints accuracy & latency metrics.
    """
    total_frames = Y_movie.shape[2]
    if init_frames >= total_frames - 10:
        raise ValueError("init_frames must be smaller than total_frames.")

    # 1. Calibrate on initial movie block
    t_cal0 = time.perf_counter()
    streamer.calibrate(Y_movie[:, :, :init_frames], cnm=cnm, A_gt=A_gt)
    calib_ms = (time.perf_counter() - t_cal0) * 1000.0

    n_neurons = streamer.n_neurons
    matched_gt_ids = streamer.matched_gt_ids

    # 2. Stream remaining 2D movie frames one by one
    streamed_rates = np.full((n_neurons, total_frames), np.nan, dtype=np.float32)
    detected_spikes = [[] for _ in range(n_neurons)]
    step_times_ms = []

    for t in range(init_frames, total_frames):
        target_idx, rate_vec, confirmed_neurons, elapsed_ms = streamer.step(Y_movie[:, :, t], t)
        step_times_ms.append(elapsed_ms)

        if 0 <= target_idx < total_frames:
            streamed_rates[:, target_idx] = rate_vec

        confirmed_idx = target_idx - 1
        if 0 <= confirmed_idx < total_frames:
            for nid in confirmed_neurons:
                detected_spikes[nid].append(confirmed_idx)

    step_times_ms = np.asarray(step_times_ms, dtype=float)

    # 3. Score against matched ground-truth neurons
    eval_start = init_frames - streamer.future_frames
    eval_end = total_frames - streamer.future_frames - 1
    sigma_frames = (smooth_sigma_ms / 1000.0) * streamer.fr_hz

    per_neuron_rows = []
    for local_i, gt_id in enumerate(matched_gt_ids):
        gt_all = np.asarray(gt_spikes_dict[int(gt_id)], dtype=int)
        gt_eval = gt_all[(gt_all >= eval_start) & (gt_all < eval_end)]
        if len(gt_eval) == 0:
            continue

        gt_bin = np.zeros(total_frames, dtype=np.float32)
        gt_bin[gt_all[(gt_all >= 0) & (gt_all < total_frames)]] = 1.0
        gt_smooth = gaussian_filter1d(gt_bin, sigma=sigma_frames) * streamer.fr_hz

        r_pred = streamed_rates[local_i, eval_start:eval_end]
        r_true = gt_smooth[eval_start:eval_end]
        corr = float(np.corrcoef(r_pred, r_true)[0, 1]) if np.std(r_pred) > 0 and np.std(r_true) > 0 else 0.0

        preds = np.asarray(detected_spikes[local_i], dtype=int)
        preds = preds[(preds >= eval_start) & (preds < eval_end)]

        matched = set()
        tp, fp = 0, 0
        for ev in preds:
            diffs = np.abs(gt_eval - ev)
            if len(diffs) > 0 and np.min(diffs) <= tolerance_frames:
                idx = int(np.argmin(diffs))
                if idx not in matched:
                    tp += 1
                    matched.add(idx)
                else:
                    fp += 1
            else:
                fp += 1
        fn = len(gt_eval) - len(matched)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        per_neuron_rows.append({
            "Matched_Idx": local_i,
            "GT_Neuron_ID": int(gt_id),
            "Corr_r": corr,
            "GT_Spikes": len(gt_eval),
            "Detected_Spikes": len(preds),
            "Precision": prec,
            "Recall": rec,
            "F1": f1,
        })

    df_metrics = pd.DataFrame(per_neuron_rows)

    # 4. Print performance & end-to-end latency breakdown
    frame_period_ms = 1000.0 / streamer.fr_hz
    rate_lag_ms = streamer.future_frames * frame_period_ms
    discrete_lag_ms = (streamer.future_frames + 1) * frame_period_ms

    mean_compute = float(np.mean(step_times_ms))
    med_compute = float(np.median(step_times_ms))
    p95_compute = float(np.percentile(step_times_ms, 95))
    p99_compute = float(np.percentile(step_times_ms, 99))
    max_compute = float(np.max(step_times_ms))
    source_label = "cnm.estimates.A" if cnm is not None else "A_gt"

    print("=" * 76)
    print(f"END-TO-END MOVIE STREAMING REPORT ({source_label} | N={len(df_metrics)} Matched Neurons @ {streamer.fr_hz:.1f} Hz)")
    print("=" * 76)
    print("1. Detection & Rate Performance:")
    print(f"   Continuous Rate Corr (r): {df_metrics['Corr_r'].mean():.3f} ± {df_metrics['Corr_r'].std():.3f} "
          f"(Median: {df_metrics['Corr_r'].median():.3f})")
    print(f"   Discrete Precision:       {df_metrics['Precision'].mean():.3f} ± {df_metrics['Precision'].std():.3f}")
    print(f"   Discrete Recall:          {df_metrics['Recall'].mean():.3f} ± {df_metrics['Recall'].std():.3f}")
    print(f"   Discrete F1-Score:        {df_metrics['F1'].mean():.3f} ± {df_metrics['F1'].std():.3f}")
    print("-" * 76)
    print("2. Per-Frame Compute Latency (Spatial ROI Extraction + dF/F + CASCADE + Peaks):")
    print(f"   One-Time Calibration:     {calib_ms:.1f} ms ({init_frames} frames)")
    print(f"   Mean / Median per Frame:  {mean_compute:.2f} ms / {med_compute:.2f} ms")
    print(f"   95th / 99th Percentile:   {p95_compute:.2f} ms / {p99_compute:.2f} ms")
    print(f"   Max Step Time:            {max_compute:.2f} ms")
    print(f"   Frames < Frame Period ({frame_period_ms:.2f} ms): {np.mean(step_times_ms < frame_period_ms) * 100.0:.1f}%")
    print("-" * 76)
    print("3. End-to-End Closed-Loop Latency (Algorithmic Lag + Per-Frame Compute):")
    print(f"   Continuous Rate Lag:      {streamer.future_frames} frame(s) = {rate_lag_ms:.2f} ms")
    print(f"   Discrete Trigger Lag:     {streamer.future_frames + 1} frame(s) = {discrete_lag_ms:.2f} ms")
    print(f"   Total E2E Latency (Mean): {discrete_lag_ms + mean_compute:.2f} ms  "
          f"(95th pct: {discrete_lag_ms + p95_compute:.2f} ms)")
    print(f"   Events Within <100 ms Closed-Loop Budget: "
          f"{np.mean((discrete_lag_ms + step_times_ms) < 100.0) * 100.0:.1f}%")
    print("=" * 76)

    return df_metrics, streamed_rates, detected_spikes, step_times_ms

