from collections import deque
from pathlib import Path
import time
import numpy as np
import pandas as pd
import ruamel.yaml
import scipy.ndimage as ndimage
from scipy.signal import find_peaks, medfilt
import seaborn as sns
import matplotlib.pyplot as plt
import torch
from cascade2p import cascade


# =============================================================================
# 1. Core Preprocessing & Movie/Footprint Helpers (No Ground Truth)
# =============================================================================

def _robust_dff(trace, kernel_size=61):
    """Offline rolling-median dF/F normalization for 1D fluorescence traces."""
    trace_clean = np.nan_to_num(trace, nan=0.0, posinf=0.0, neginf=0.0)
    f0 = medfilt(trace_clean, kernel_size=kernel_size)
    pos_f0 = f0[f0 > 0]
    safe_floor = np.percentile(pos_f0, 5) if len(pos_f0) > 0 else 1.0
    f0_safe = np.maximum(f0, safe_floor)
    dff = (trace_clean - f0_safe) / f0_safe
    return np.nan_to_num(dff, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _causal_rolling_dff(raw_traces: np.ndarray, window: int = 61, percentile: float = 50.0) -> np.ndarray:
    """Causal trailing-window dF/F without future frame lookahead. Shape: (N, T)."""
    N, T = raw_traces.shape
    dff = np.zeros_like(raw_traces, dtype=np.float32)
    for t in range(T):
        start = max(0, t - window + 1)
        f0 = np.percentile(raw_traces[:, start : t + 1], percentile, axis=1)
        dff[:, t] = (raw_traces[:, t] - f0) / np.maximum(f0, 1e-6)
    return dff

def _rate_noise_scale(rate_1d: np.ndarray, min_sigma_hz: float = 0.12) -> tuple[float, float]:
    """Return (median_baseline, robust_noise_sigma) in Hz for a 1D inferred rate trace."""
    clean = rate_1d[np.isfinite(rate_1d)]
    if clean.size == 0:
        return 0.0, min_sigma_hz
    base = float(np.median(clean))
    mad_sigma = 1.4826 * float(np.median(np.abs(clean - base)))
    return base, max(mad_sigma, min_sigma_hz)


def _normalize_movie_HWT(Y_movie: np.ndarray, expected_pixels: int | None = None) -> np.ndarray:
    """Ensure movie array has shape (H, W, T)."""
    if Y_movie.ndim != 3:
        raise ValueError(f"Expected 3D movie array, got shape {Y_movie.shape}")
    if expected_pixels is not None:
        if Y_movie.shape[0] * Y_movie.shape[1] == expected_pixels:
            return Y_movie
        if Y_movie.shape[1] * Y_movie.shape[2] == expected_pixels:
            return np.moveaxis(Y_movie, 0, -1)
    # Fallback heuristic: (T, H, W) if H == W and T != H
    if Y_movie.shape[1] == Y_movie.shape[2] and Y_movie.shape[0] != Y_movie.shape[1]:
        return np.moveaxis(Y_movie, 0, -1)
    return Y_movie


def _extract_onacid_footprints(cnm, only_accepted: bool = False):
    """Return dense spatial matrix A (n_pixels, K) and original component IDs."""
    A_raw = cnm.estimates.A
    A_dense = A_raw.toarray() if hasattr(A_raw, "toarray") else np.asarray(A_raw, dtype=np.float32)
    comp_ids = np.arange(A_dense.shape[1], dtype=int)

    if only_accepted and hasattr(cnm.estimates, "idx_components"):
        idx_acc = cnm.estimates.idx_components
        if idx_acc is not None and len(idx_acc) > 0:
            A_dense = A_dense[:, idx_acc]
            comp_ids = np.asarray(idx_acc, dtype=int)

    return A_dense, comp_ids


def extract_real_traces(
    Y_movie: np.ndarray,
    cnm,
    T_frames: int | None = None,
    only_accepted: bool = False,
    causal_dff: bool = False,
    dff_window: int = 61,
):
    """
    Extract both OnACID demixed dF/F traces and Raw ROI pixel dF/F traces
    for every discovered component in `cnm.estimates.A`.
    """
    A_oa, comp_ids = _extract_onacid_footprints(cnm, only_accepted=only_accepted)
    Y_hwt = _normalize_movie_HWT(Y_movie, expected_pixels=A_oa.shape[0])
    d1, d2, T_movie = Y_hwt.shape

    if A_oa.shape[0] != d1 * d2:
        raise ValueError(
            f"Footprint pixel count ({A_oa.shape[0]}) does not match movie "
            f"dimensions ({d1}x{d2}={d1 * d2})."
        )

    C_oa = np.asarray(cnm.estimates.C)[comp_ids]
    T_use = min(T_movie, C_oa.shape[1]) if T_frames is None else min(T_frames, T_movie, C_oa.shape[1])
    K = len(comp_ids)

    raw_traces = np.zeros((K, T_use), dtype=np.float32)
    for k in range(K):
        spatial_2d = A_oa[:, k].reshape((d1, d2), order="F")
        max_val = np.max(spatial_2d)
        if max_val > 0:
            mask = spatial_2d > 0.2 * max_val
            raw_traces[k, :] = np.mean(Y_hwt[mask, :T_use], axis=0)

    if causal_dff:
        raw_dff = _causal_rolling_dff(raw_traces, window=dff_window)
        oa_dff = _causal_rolling_dff(C_oa[:, :T_use], window=dff_window)
    else:
        raw_dff = np.vstack([_robust_dff(tr, kernel_size=dff_window) for tr in raw_traces])
        oa_dff = np.vstack([_robust_dff(tr, kernel_size=dff_window) for tr in C_oa[:, :T_use]])

    return raw_dff, oa_dff, raw_traces, comp_ids


def _predict_with_before_frac(dff_matrix, model_name, models_dir, before_frac, device="cpu"):
    """Run CASCADE ensemble inference with an explicit before_frac in [0, 1]."""
    model_path = Path(models_dir) / model_name
    config_path = model_path / "config.yaml"
    cfg = cascade.config.read_config(str(config_path))
    model_paths = cascade.get_model_paths(str(model_path))

    window_size = int(cfg["windowsize"])
    noise_levels = np.asarray(cfg["noise_levels"])
    n_neurons, T_frames = dff_matrix.shape
    inference_device = torch.device(device)

    trace_noise = cascade.utils.calculate_noise_levels(dff_matrix, cfg["sampling_rate"])
    best_idx = np.argmin(np.abs(trace_noise[:, None] - noise_levels[None, :]), axis=1)

    n_windows = T_frames - window_size + 1
    windows = np.stack([dff_matrix[:, i : i + window_size] for i in range(n_windows)], axis=0)

    preds = np.full((n_neurons, T_frames), np.nan, dtype=np.float32)
    target_offset = int(round(before_frac * (window_size - 1)))
    target_frames = np.arange(n_windows) + target_offset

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

    return np.maximum(preds, 0.0)


# =============================================================================
# 2. Single-Neuron & Population Real-Video Inference
# =============================================================================

def inspect_cascade_on_single_neuron(
    cnm,
    Y_movie,
    model_name,
    models_dir,
    neuron_idx,
    fr_hz=20.0,
    max_frames=1000,
    peak_sigma=2.5,          # Changed from 0.35 (now scales MAD noise, not global std)
    peak_prominence=2.0,     # Changed from 0.20 (suppresses decay-tail wiggles)
    peak_distance=3,         # New: enforces ~100-150 ms refractory spacing
    use_baseline=True,       # Changed from False (anchors to median ~0.15 Hz floor)
):  
    """
    Runs CASCADE on both OnACID C and Raw ROI dF/F for a single discovered
    component `neuron_idx` and visualizes traces, inferred rates, and detected spikes.
    """
    models_dir = Path(models_dir)
    model_path = models_dir / model_name
    if not (model_path / "config.yaml").is_file():
        cascade.download_model(model_name, model_folder=str(models_dir), verbose=1)

    raw_dff_all, oa_dff_all, _, comp_ids = extract_real_traces(
        Y_movie, cnm, T_frames=max_frames, only_accepted=False
    )
    if not 0 <= neuron_idx < len(comp_ids):
        raise IndexError(f"neuron_idx {neuron_idx} out of range [0, {len(comp_ids) - 1}]")

    dff_raw = raw_dff_all[neuron_idx]
    dff_oa = oa_dff_all[neuron_idx]
    traces_to_test = np.vstack([dff_oa, dff_raw])

    inferred_rates = cascade.predict(
        model_name, traces_to_test, model_folder=str(models_dir), verbosity=True
    )
    rate_oa = np.maximum(inferred_rates[0, :], 0.0)
    rate_raw = np.maximum(inferred_rates[1, :], 0.0)

    valid_mask = ~np.isnan(rate_raw) & ~np.isnan(rate_oa)
    valid_idx = np.flatnonzero(valid_mask)
    r_agree = (
        np.corrcoef(rate_oa[valid_mask], rate_raw[valid_mask])[0, 1]
        if np.std(rate_oa[valid_mask]) > 0 and np.std(rate_raw[valid_mask]) > 0
        else 0.0
    )

    # Discretize Raw ROI rate via find_peaks
    r_val = rate_raw[valid_mask]
    med_base, sig = _rate_noise_scale(r_val)
    base = med_base if use_baseline else 0.0
    peaks_rel, _ = find_peaks(
        r_val,
        height=base + peak_sigma * sig,
        prominence=peak_prominence * sig if peak_prominence > 0 else None,
        distance=peak_distance,
    )
    spike_frames = valid_idx[peaks_rel]

    print("=" * 60)
    print(f"REAL VIDEO CASCADE INSPECTION — Component #{neuron_idx}")
    print("=" * 60)
    print(f"Valid frames evaluated: {len(valid_idx)} / {len(rate_raw)}")
    print(f"Rate agreement (OnACID C vs. Raw ROI): r = {r_agree:.3f}")
    print(f"Detected Events (Raw ROI): {len(spike_frames)} ({len(spike_frames) / (len(valid_idx) / fr_hz):.2f} Hz)")
    print("=" * 60)

    t_sec = valid_idx / fr_hz
    fig, axes = plt.subplots(3, 1, figsize=(14, 7.5), sharex=True, dpi=150)

    axes[0].plot(t_sec, dff_raw[valid_mask], color="#2ca02c", lw=1.1, label="Raw ROI ΔF/F")
    axes[0].plot(t_sec, dff_oa[valid_mask], color="#1f77b4", lw=1.0, alpha=0.75, label="OnACID C ΔF/F")
    axes[0].set_ylabel("ΔF/F", fontweight="bold")
    axes[0].set_title(f"Component #{neuron_idx}: Real-Video Fluorescence & Inferred Spike Rate", fontweight="bold")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, linestyle=":", alpha=0.4)

    axes[1].plot(t_sec, rate_raw[valid_mask], color="#2ca02c", lw=1.4, label="CASCADE Rate (Raw ROI)")
    axes[1].plot(t_sec, rate_oa[valid_mask], color="#1f77b4", lw=1.1, alpha=0.75, label=f"CASCADE Rate (OnACID C, r={r_agree:.2f})")
    axes[1].axhline(base + peak_sigma * sig, color="#9b59b6", linestyle="--", lw=1.0, label="Peak Threshold")
    axes[1].set_ylabel("Inferred Rate (Hz)", fontweight="bold")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, linestyle=":", alpha=0.4)

    axes[2].eventplot(spike_frames / fr_hz, lineoffsets=1, linelengths=0.6, color="crimson", lw=1.5, label=f"Detected Events ({len(spike_frames)})")
    axes[2].set_yticks([1])
    axes[2].set_yticklabels(["Events"], fontweight="bold")
    axes[2].set_xlabel("Time (seconds)", fontweight="bold")
    axes[2].legend(loc="upper right")
    axes[2].grid(True, linestyle=":", alpha=0.4)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.show()
    return fig, axes, rate_raw, rate_oa, spike_frames


def analyze_population_trace_inference(
    Y_movie,
    cnm,
    models_dir,
    model_name="Online_model_30Hz_integration_100ms_smoothing_25ms_GCaMP8",
    fr_hz=30.0,
    T_frames=None,
    only_accepted=False,
    download_model_if_missing=True,
    before_frac=None,
):
    """
    Runs batch CASCADE inference on both Raw ROI dF/F and OnACID C dF/F across all
    discovered components in `cnm` (no ground truth required), returning per-neuron
    summary metrics, rates, and dF/F matrices.
    """
    models_dir = Path(models_dir)
    model_config = models_dir / model_name / "config.yaml"
    if not model_config.is_file() and download_model_if_missing:
        cascade.download_model(model_name, model_folder=str(models_dir), verbose=1)

    raw_dff_matrix, onacid_dff_matrix, _, comp_ids = extract_real_traces(
        Y_movie=Y_movie,
        cnm=cnm,
        T_frames=T_frames,
        only_accepted=only_accepted,
        causal_dff=False,
    )

    print(f"Running batch CASCADE inference across {len(comp_ids)} components with '{model_name}'...")
    if before_frac is None:
        rates_raw = np.maximum(
            cascade.predict(model_name, raw_dff_matrix, model_folder=str(models_dir), verbosity=False),
            0.0,
        )
        rates_oa = np.maximum(
            cascade.predict(model_name, onacid_dff_matrix, model_folder=str(models_dir), verbosity=False),
            0.0,
        )
    else:
        if not 0.0 <= before_frac <= 1.0:
            raise ValueError("before_frac must be between 0.0 and 1.0")
        rates_raw = _predict_with_before_frac(raw_dff_matrix, model_name, models_dir, before_frac=before_frac)
        rates_oa = _predict_with_before_frac(onacid_dff_matrix, model_name, models_dir, before_frac=before_frac)

    valid_mask = ~np.isnan(rates_raw[0, :]) & ~np.isnan(rates_oa[0, :])
    rows = []
    for k, orig_id in enumerate(comp_ids):
        r_raw = rates_raw[k, valid_mask]
        r_oa = rates_oa[k, valid_mask]
        dff_r = raw_dff_matrix[k, valid_mask]
        dff_o = onacid_dff_matrix[k, valid_mask]

        corr_rates = (
            float(np.corrcoef(r_raw, r_oa)[0, 1])
            if np.std(r_raw) > 0 and np.std(r_oa) > 0
            else np.nan
        )
        corr_dff = (
            float(np.corrcoef(dff_r, dff_o)[0, 1])
            if np.std(dff_r) > 0 and np.std(dff_o) > 0
            else np.nan
        )
        rows.append({
            "Component_ID": int(orig_id),
            "Peak_DFF_RawROI": float(np.max(dff_r)),
            "Mean_Rate_RawROI_Hz": float(np.mean(r_raw)),
            "Peak_Rate_RawROI_Hz": float(np.max(r_raw)),
            "Mean_Rate_OnACID_Hz": float(np.mean(r_oa)),
            "r_DFF_Raw_vs_OnACID": corr_dff,
            "r_Rate_Raw_vs_OnACID": corr_rates,
        })

    df_results = pd.DataFrame(rows)
    summary = {
        "n_components": len(df_results),
        "median_mean_rate_raw_hz": float(df_results["Mean_Rate_RawROI_Hz"].median()),
        "median_peak_rate_raw_hz": float(df_results["Peak_Rate_RawROI_Hz"].median()),
        "median_r_dff_agreement": float(df_results["r_DFF_Raw_vs_OnACID"].median()),
        "median_r_rate_agreement": float(df_results["r_Rate_Raw_vs_OnACID"].median()),
    }

    print("\n" + "=" * 64)
    print(f"REAL-VIDEO POPULATION INFERENCE SUMMARY (N = {len(df_results)} Components)")
    print("=" * 64)
    print(f"Raw ROI Peak ΔF/F (Median):           {df_results['Peak_DFF_RawROI'].median():.3f}")
    print(f"Raw ROI Inferred Rate (Median Mean):  {summary['median_mean_rate_raw_hz']:.3f} Hz")
    print(f"Raw ROI Peak Rate (Median Max):       {summary['median_peak_rate_raw_hz']:.3f} Hz")
    print(f"OnACID C vs. Raw ROI ΔF/F Corr (r):   {summary['median_r_dff_agreement']:.3f}")
    print(f"OnACID C vs. Raw ROI Rate Corr (r):   {summary['median_r_rate_agreement']:.3f}")
    print("=" * 64)

    return df_results, summary, rates_raw, rates_oa, raw_dff_matrix, onacid_dff_matrix


def plot_population_rate_summary(df_results, save_path=None, dpi=300):
    """Visualize inferred event rates and OnACID-vs-RawROI agreement across real neurons."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=dpi)

    sns.histplot(df_results["Mean_Rate_RawROI_Hz"], bins="auto", kde=True, color="#2ca02c", ax=axes[0])
    axes[0].axvline(df_results["Mean_Rate_RawROI_Hz"].median(), color="black", linestyle="--", lw=1.3,
                    label=f"Median ({df_results['Mean_Rate_RawROI_Hz'].median():.2f} Hz)")
    axes[0].set_xlabel("Mean Inferred Firing Rate (Hz)", fontweight="bold")
    axes[0].set_ylabel("Component Count", fontweight="bold")
    axes[0].set_title("Population Inferred Firing Rate (Raw ROI)", fontweight="bold")
    axes[0].legend()
    sns.despine(ax=axes[0], top=True, right=True)

    valid_r = df_results["r_Rate_Raw_vs_OnACID"].dropna()
    sns.histplot(valid_r, bins="auto", kde=True, color="#357cda", ax=axes[1])
    axes[1].axvline(valid_r.median(), color="black", linestyle="--", lw=1.3,
                    label=f"Median r ({valid_r.median():.2f})")
    axes[1].set_xlabel("Pearson Correlation (Raw ROI Rate vs. OnACID C Rate)", fontweight="bold")
    axes[1].set_ylabel("Component Count", fontweight="bold")
    axes[1].set_title("Trace Extraction Consistency", fontweight="bold")
    axes[1].legend()
    sns.despine(ax=axes[1], top=True, right=True)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.show()
    return fig, axes


# =============================================================================
# 3. Offline Discretization & Inter-Method Agreement (No Ground Truth)
# =============================================================================

def discretize_real_rates(
    inferred_rates_matrix,
    fr_hz=30.0,
    tolerance_frames=3,
    peak_det_thr=0.35,
    peak_distance=1,
    peak_prominence=0.20,
    integ_thr=0.4,
    valid_slice=None,
    use_baseline=False,
    model_name=None,
    model_folder=None,
):
    """
    Runs Peak Detection, Temporal Integration, and (optionally) CASCADE's offline
    Monte Carlo discretizer on real-video inferred rates, reporting detected event
    counts, firing rates (Hz), runtimes, and inter-method agreement (F1).
    """
    if (model_name is None) != (model_folder is None):
        raise ValueError("model_name and model_folder must be provided together")

    dt = 1.0 / fr_hz
    n_neurons, T_total = inferred_rates_matrix.shape

    if valid_slice is None:
        valid_frames = np.flatnonzero(~np.isnan(inferred_rates_matrix[0]))
        if valid_frames.size == 0:
            raise ValueError("inferred_rates_matrix[0] contains no valid frames")
        valid_slice = slice(int(valid_frames[0]), int(valid_frames[-1]) + 1)

    valid_start, valid_stop, _ = valid_slice.indices(T_total)
    dur_s = (valid_stop - valid_start) * dt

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

    def _pair_agreement_f1(events_a, events_b, tol):
        if len(events_a) == 0 and len(events_b) == 0:
            return 1.0
        if len(events_a) == 0 or len(events_b) == 0:
            return 0.0
        matched_b = set()
        tp = 0
        for ev in events_a:
            diffs = np.abs(events_b - ev)
            if np.min(diffs) <= tol:
                idx = int(np.argmin(diffs))
                if idx not in matched_b:
                    tp += 1
                    matched_b.add(idx)
        prec = tp / len(events_a)
        rec = tp / len(events_b)
        return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    rows = []
    events_dict = {"peak": {}, "integ": {}, "mc": {}}

    for i in range(n_neurons):
        rate_valid = inferred_rates_matrix[i, valid_start:valid_stop]
        if np.isnan(rate_valid).any() or np.std(rate_valid) == 0:
            continue

        sigma = np.std(rate_valid)
        baseline = np.median(rate_valid) if use_baseline else 0.0

        # 1. Peak Detection
        t0 = time.perf_counter()
        peaks_rel, _ = find_peaks(
            rate_valid,
            height=baseline + peak_det_thr * sigma,
            distance=peak_distance,
            prominence=peak_prominence * sigma if peak_prominence > 0 else None,
        )
        peaks_detected = peaks_rel + valid_start
        peak_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Temporal Integration
        t0 = time.perf_counter()
        active_mask = rate_valid > (baseline + integ_thr * sigma)
        labeled, num_feat = ndimage.label(active_mask)
        integ_spikes = []
        for fid in range(1, num_feat + 1):
            idx = np.where(labeled == fid)[0]
            area = np.sum(rate_valid[idx]) * dt
            n_spk = max(1, int(np.round(area)))
            if n_spk == 1:
                integ_spikes.append(idx[np.argmax(rate_valid[idx])] + valid_start)
            else:
                locs = np.linspace(idx[0], idx[-1], n_spk + 2)[1:-1]
                integ_spikes.extend(int(round(loc)) + valid_start for loc in locs)
        integ_detected = np.array(sorted(integ_spikes), dtype=int)
        integ_ms = (time.perf_counter() - t0) * 1000.0

        events_dict["peak"][i] = peaks_detected
        events_dict["integ"][i] = integ_detected

        row = {
            "Neuron_ID": i,
            "Peaks_Detected": len(peaks_detected),
            "Peak_Rate_Hz": len(peaks_detected) / dur_s,
            "Integ_Detected": len(integ_detected),
            "Integ_Rate_Hz": len(integ_detected) / dur_s,
            "Agreement_F1_Peak_vs_Integ": _pair_agreement_f1(peaks_detected, integ_detected, tolerance_frames),
            "Peak_Runtime_ms": peak_ms,
            "Integration_Runtime_ms": integ_ms,
        }

        if mc_spike_time_estimates is not None:
            mc_det = np.asarray(mc_spike_time_estimates[i], dtype=int)
            mc_det = mc_det[(mc_det >= valid_start) & (mc_det < valid_stop)]
            events_dict["mc"][i] = mc_det
            row["CascadeMC_Detected"] = len(mc_det)
            row["CascadeMC_Rate_Hz"] = len(mc_det) / dur_s
            row["Agreement_F1_Peak_vs_MC"] = _pair_agreement_f1(peaks_detected, mc_det, tolerance_frames)
            row["Agreement_F1_Integ_vs_MC"] = _pair_agreement_f1(integ_detected, mc_det, tolerance_frames)

        rows.append(row)

    df_disc = pd.DataFrame(rows)
    if mc_runtime_ms is not None:
        df_disc.attrs["CascadeMC_Runtime_ms"] = mc_runtime_ms
        df_disc.attrs["CascadeMC_Neuron_Count"] = n_neurons

    print("\n" + "=" * 68)
    print(f"REAL-VIDEO DISCRETIZATION SUMMARY (N = {len(df_disc)} Active Components)")
    print("=" * 68)
    print(f"Peak Detection Rate:        {df_disc['Peak_Rate_Hz'].mean():.2f} ± {df_disc['Peak_Rate_Hz'].std():.2f} Hz")
    print(f"Temporal Integration Rate:  {df_disc['Integ_Rate_Hz'].mean():.2f} ± {df_disc['Integ_Rate_Hz'].std():.2f} Hz")
    print(f"Peak vs. Integ Agreement:   F1 = {df_disc['Agreement_F1_Peak_vs_Integ'].mean():.3f} ± {df_disc['Agreement_F1_Peak_vs_Integ'].std():.3f}")
    if "CascadeMC_Rate_Hz" in df_disc.columns:
        print(f"Offline Monte Carlo Rate:   {df_disc['CascadeMC_Rate_Hz'].mean():.2f} ± {df_disc['CascadeMC_Rate_Hz'].std():.2f} Hz")
        print(f"Peak vs. MC Agreement:      F1 = {df_disc['Agreement_F1_Peak_vs_MC'].mean():.3f} ± {df_disc['Agreement_F1_Peak_vs_MC'].std():.3f}")
    print(f"Runtime (find_peaks sum):   {df_disc['Peak_Runtime_ms'].sum():.3f} ms")
    print(f"Runtime (Temp. Integ sum):  {df_disc['Integration_Runtime_ms'].sum():.3f} ms")
    if mc_runtime_ms is not None:
        print(f"Runtime (Offline MC total): {mc_runtime_ms:.3f} ms")
    print("=" * 68)

    return df_disc, events_dict


def plot_single_neuron_real_discretization(
    trace_dff,
    inferred_rate,
    neuron_idx,
    fr_hz=30.0,
    peak_sigma=0.35,
    peak_prominence=0.20,
    integration_sigma=0.4,
    peak_distance_sec=0.05,
    figsize=(14, 7.5),
    dpi=180,
    use_baseline=False,
):
    """Visualize dF/F, inferred rate, and discretized events for one real neuron."""
    trace_dff = np.asarray(trace_dff)
    inferred_rate = np.asarray(inferred_rate)
    valid_frames = np.flatnonzero(~np.isnan(inferred_rate))
    if valid_frames.size == 0:
        raise ValueError("inferred_rate contains no valid frames")
    start, stop = int(valid_frames[0]), int(valid_frames[-1]) + 1

    rate_valid = inferred_rate[start:stop]
    dff_valid = trace_dff[start:stop]
    dt = 1.0 / fr_hz
    t_valid = np.arange(start, stop) / fr_hz

    sigma = np.std(rate_valid)
    baseline = np.median(rate_valid) if use_baseline else 0.0
    peak_thr = baseline + peak_sigma * sigma
    integ_thr = baseline + integration_sigma * sigma

    peaks_rel, _ = find_peaks(
        rate_valid,
        height=peak_thr,
        prominence=peak_prominence * sigma if peak_prominence > 0 else None,
        distance=max(1, int(round(peak_distance_sec * fr_hz))),
    )
    peaks_detected = peaks_rel + start

    labeled, num_feat = ndimage.label(rate_valid > integ_thr)
    integrated_detected = []
    for fid in range(1, num_feat + 1):
        idx = np.where(labeled == fid)[0]
        n_spk = max(1, int(np.round(np.sum(rate_valid[idx]) * dt)))
        if n_spk == 1:
            integrated_detected.append(idx[np.argmax(rate_valid[idx])] + start)
        else:
            locs = np.linspace(idx[0], idx[-1], n_spk + 2)[1:-1]
            integrated_detected.extend(int(round(loc)) + start for loc in locs)
    integrated_detected = np.array(sorted(integrated_detected), dtype=int)

    fig, axes = plt.subplots(3, 1, figsize=figsize, dpi=dpi, sharex=True, height_ratios=[1.2, 1.3, 1.0])

    axes[0].plot(t_valid, dff_valid, color="#2ca02c", lw=1.2, label="Raw ROI $\\Delta F/F$")
    axes[0].set_ylabel("$\\Delta F/F$", fontweight="bold")
    axes[0].set_title(f"Real-Video Single-Neuron Pipeline (Component #{neuron_idx})", fontweight="bold", fontsize=13)
    axes[0].legend(loc="upper right")
    axes[0].grid(True, linestyle=":", alpha=0.5)

    axes[1].plot(t_valid, rate_valid, color="#357cda", lw=1.5, label="Inferred Rate $\\hat{r}(t)$")
    axes[1].axhline(integ_thr, color="#e67e22", linestyle="--", lw=1.2, label=f"Integration Floor ({integ_thr:.2f} Hz)")
    axes[1].axhline(peak_thr, color="#9b59b6", linestyle=":", lw=1.2, label=f"Peak Threshold ({peak_thr:.2f} Hz)")
    axes[1].fill_between(t_valid, rate_valid, integ_thr, where=rate_valid > integ_thr, color="#86acdd", alpha=0.25)
    axes[1].set_ylabel("Inferred Rate (Hz)", fontweight="bold")
    axes[1].legend(loc="upper right", ncol=2, fontsize=9)
    axes[1].grid(True, linestyle=":", alpha=0.5)

    axes[2].eventplot(integrated_detected * dt, lineoffsets=2, linelengths=0.6, color="#e67e22", lw=1.5, label=f"Temporal Integration ({len(integrated_detected)})")
    axes[2].eventplot(peaks_detected * dt, lineoffsets=1, linelengths=0.6, color="#9b59b6", lw=1.5, label=f"Peak Detection ({len(peaks_detected)})")
    axes[2].set_yticks([1, 2])
    axes[2].set_yticklabels(["Peak Det.", "Temp. Integ."], fontweight="bold")
    axes[2].set_ylim(0.4, 2.6)
    axes[2].set_xlabel("Time (seconds)", fontweight="bold")
    axes[2].set_ylabel("Events", fontweight="bold")
    axes[2].legend(loc="upper right", fontsize=9)
    axes[2].grid(True, linestyle=":", alpha=0.5)
    axes[2].set_xlim(t_valid[0], t_valid[-1])

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.show()
    return fig, axes, peaks_detected, integrated_detected


# =============================================================================
# 4. Real-Time Causal Streaming Class & Replay Evaluator (No Ground Truth)
# =============================================================================

class CausalCascadeStreamer:
    """
    Strictly causal frame-by-frame movie-to-spike streamer for real recordings:
      1. Extracts spatial footprints W directly from `cnm.estimates.A` during `calibrate()`.
      2. On each incoming 2D camera frame `frame_2d` in `step()`, projects pixels onto W
         (`W.T @ frame_flat`), updates causal rolling-median dF/F, runs CASCADE, and emits
         discrete spike triggers at `target_idx - 1` (total lag = F_future + 1 frames).
    """

    def __init__(
        self,
        model_name: str,
        models_dir: str | Path,
        fr_hz: float,
        k_height: float = 2.5,       # Changed from 0.35
        k_prom: float = 2.0,         # Changed from 0.20
        distance: int = 3,           # Changed from 1
        dff_window: int = 61,
        rate_history_len: int = 15,
        only_accepted: bool = True,  # Changed from False to skip rejected background ROIs
        use_baseline: bool = True,   # Changed from False
        device: str = "cpu",
    ):
        self.fr_hz = float(fr_hz)
        self.k_height = float(k_height)
        self.k_prom = float(k_prom)
        self.distance = int(distance)
        self.dff_window = int(dff_window)
        self.rate_history_len = int(rate_history_len)
        self.only_accepted = bool(only_accepted)
        self.use_baseline = bool(use_baseline)
        self.device = torch.device(device)

        model_path = Path(models_dir) / model_name
        if not (model_path / "config.yaml").is_file():
            cascade.download_model(model_name, model_folder=str(models_dir), verbose=1)

        self.cfg = cascade.config.read_config(str(model_path / "config.yaml"))
        self.model_paths = cascade.get_model_paths(str(model_path))

        self.window_size = int(self.cfg["windowsize"])
        self.before_frac = float(self.cfg["before_frac"])
        self.target_offset = int(round(self.before_frac * (self.window_size - 1)))
        self.future_frames = (self.window_size - 1) - self.target_offset
        self.noise_levels = np.asarray(self.cfg["noise_levels"], dtype=float)

        # Runtime state populated in calibrate()
        self.W = None
        self.component_ids = None
        self.n_neurons = None
        self.raw_buf = None
        self.dff_buf = None
        self.rate_buf = None
        self.noise_groups = {}
        self.rate_sigmas = None
        self.rate_medians = None
        self.last_spike_target = None
        self.calibrated = False

    def _build_spatial_weights(self, cnm):
        """Builds normalized spatial projection matrix W of shape (n_pixels, K) from `cnm.estimates.A`."""
        if cnm is None or not hasattr(cnm, "estimates") or cnm.estimates.A is None:
            raise ValueError("Provide a fitted `cnm` object with `cnm.estimates.A`.")

        A_oa, comp_ids = _extract_onacid_footprints(cnm, only_accepted=self.only_accepted)
        W = np.maximum(A_oa, 0.0).astype(np.float32)
        col_sums = W.sum(axis=0, keepdims=True)
        valid_cols = col_sums.ravel() > 0
        W = W[:, valid_cols] / np.maximum(col_sums[:, valid_cols], 1e-8)
        comp_ids = comp_ids[valid_cols]

        if W.shape[1] == 0:
            raise RuntimeError("No non-empty spatial footprints found in `cnm.estimates.A`.")
        return W, comp_ids

    def calibrate(self, init_movie: np.ndarray, cnm):
        """
        Calibrate spatial footprints, noise-level ensembles, and rate thresholds
        on an initial movie block `init_movie` (H, W, T_init) or (T_init, H, W).
        """
        self.W, self.component_ids = self._build_spatial_weights(cnm)
        self.n_neurons = self.W.shape[1]

        init_hwt = _normalize_movie_HWT(init_movie, expected_pixels=self.W.shape[0])
        H, W_dim, t_init = init_hwt.shape
        if H * W_dim != self.W.shape[0]:
            raise ValueError(
                f"Movie dimensions ({H}x{W_dim}={H * W_dim}) do not match "
                f"cnm.estimates.A pixels ({self.W.shape[0]})."
            )
        if t_init < self.window_size + 10:
            raise ValueError(f"Need at least {self.window_size + 10} calibration frames.")

        # 1. Extract initial raw ROI traces from calibration block
        Y_init_flat = init_hwt.reshape(H * W_dim, t_init, order="F").astype(np.float32)
        init_raw_traces = self.W.T @ Y_init_flat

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
                calib_rates[neurons, :] = (
                    np.maximum(np.mean(preds, axis=0).T, 0.0) * self.fr_hz
                )

        self.rate_medians = np.zeros(self.n_neurons, dtype=np.float32)
        self.rate_sigmas = np.zeros(self.n_neurons, dtype=np.float32)
        for i in range(self.n_neurons):
            med_i, sig_i = _rate_noise_scale(calib_rates[i])
            self.rate_medians[i] = med_i if self.use_baseline else 0.0
            self.rate_sigmas[i] = sig_i

            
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
        Returns (target_idx, rate_vec in Hz, confirmed_local_indices, elapsed_ms).
        """
        if not self.calibrated:
            raise RuntimeError("Call `calibrate(init_movie, cnm)` before `step()`.")
        t0 = time.perf_counter()

        # 1. Spatial ROI fluorescence extraction from 2D camera frame
        y_flat = frame_2d.ravel(order="F").astype(np.float32)
        raw_frame_vec = self.W.T @ y_flat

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
                rate_vec[neurons] = (
                    np.maximum(np.mean(preds, axis=0), 0.0) * self.fr_hz
                )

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
                base = float(np.median(hist[i])) if self.use_baseline else 0.0
                sig = self.rate_sigmas[i]
                peaks, _ = find_peaks(
                    hist[i],
                    height=base + self.k_height * sig,
                    prominence=self.k_prom * sig if self.k_prom > 0 else None,
                )
                if candidate_pos in peaks:
                    confirmed_spikes.append(i)
                    self.last_spike_target[i] = confirmed_idx

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return target_idx, rate_vec, confirmed_spikes, elapsed_ms


def run_movie_streaming_replay(
    streamer: CausalCascadeStreamer,
    Y_movie: np.ndarray,
    cnm,
    init_frames: int = 300,
):
    """
    Runs end-to-end causal movie-to-spike streaming replay on a real recording
    `Y_movie` using spatial footprints from `cnm`, reporting activity statistics
    and closed-loop compute latency (no ground truth required).
    """
    A_raw = cnm.estimates.A
    Y_hwt = _normalize_movie_HWT(Y_movie, expected_pixels=A_raw.shape[0])
    total_frames = Y_hwt.shape[2]
    if init_frames >= total_frames - 10:
        raise ValueError("init_frames must be smaller than total_frames.")

    # 1. Calibrate on initial movie block
    t_cal0 = time.perf_counter()
    streamer.calibrate(Y_hwt[:, :, :init_frames], cnm=cnm)
    calib_ms = (time.perf_counter() - t_cal0) * 1000.0

    n_neurons = streamer.n_neurons
    comp_ids = streamer.component_ids

    # 2. Stream remaining 2D movie frames one by one
    streamed_rates = np.full((n_neurons, total_frames), np.nan, dtype=np.float32)
    detected_spikes = {int(cid): [] for cid in comp_ids}
    step_times_ms = []

    for t in range(init_frames, total_frames):
        target_idx, rate_vec, confirmed_local_ids, elapsed_ms = streamer.step(Y_hwt[:, :, t], t)
        step_times_ms.append(elapsed_ms)

        if 0 <= target_idx < total_frames:
            streamed_rates[:, target_idx] = rate_vec

        confirmed_idx = target_idx - 1
        if 0 <= confirmed_idx < total_frames:
            for local_id in confirmed_local_ids:
                detected_spikes[int(comp_ids[local_id])].append(confirmed_idx)

    step_times_ms = np.asarray(step_times_ms, dtype=float)

    # 3. Summarize per-component streaming activity
    eval_start = max(0, init_frames - streamer.future_frames)
    eval_end = max(eval_start + 1, total_frames - streamer.future_frames - 1)
    eval_dur_s = (eval_end - eval_start) / streamer.fr_hz

    rows = []
    for local_i, cid in enumerate(comp_ids):
        r_seg = streamed_rates[local_i, eval_start:eval_end]
        valid_r = r_seg[np.isfinite(r_seg)]
        spk = np.asarray(detected_spikes[int(cid)], dtype=int)
        spk = spk[(spk >= eval_start) & (spk < eval_end)]
        rows.append({
            "Component_ID": int(cid),
            "Mean_Inferred_Rate_Hz": float(np.mean(valid_r)) if len(valid_r) else 0.0,
            "Max_Inferred_Rate_Hz": float(np.max(valid_r)) if len(valid_r) else 0.0,
            "Detected_Spikes": len(spk),
            "Detected_Event_Rate_Hz": len(spk) / eval_dur_s,
        })

    df_summary = pd.DataFrame(rows)

    # 4. Print performance & end-to-end latency breakdown
    frame_period_ms = 1000.0 / streamer.fr_hz
    rate_lag_ms = streamer.future_frames * frame_period_ms
    discrete_lag_ms = (streamer.future_frames + 1) * frame_period_ms

    mean_compute = float(np.mean(step_times_ms))
    med_compute = float(np.median(step_times_ms))
    p95_compute = float(np.percentile(step_times_ms, 95))
    p99_compute = float(np.percentile(step_times_ms, 99))
    max_compute = float(np.max(step_times_ms))

    print("=" * 76)
    print(f"END-TO-END REAL-VIDEO STREAMING REPORT (N = {n_neurons} Components @ {streamer.fr_hz:.1f} Hz)")
    print("=" * 76)
    print("1. Streaming Population Activity Summary:")
    print(f"   Active Components (>=1 event): {int((df_summary['Detected_Spikes'] > 0).sum())} / {n_neurons}")
    print(f"   Median Mean Inferred Rate:     {df_summary['Mean_Inferred_Rate_Hz'].median():.3f} Hz")
    print(f"   Median Detected Event Rate:    {df_summary['Detected_Event_Rate_Hz'].median():.3f} Hz")
    print(f"   Total Population Events:       {int(df_summary['Detected_Spikes'].sum())}")
    print("-" * 76)
    print("2. Per-Frame Compute Latency (Spatial ROI Extraction + dF/F + CASCADE + Peaks):")
    print(f"   One-Time Calibration:          {calib_ms:.1f} ms ({init_frames} frames)")
    print(f"   Mean / Median per Frame:       {mean_compute:.2f} ms / {med_compute:.2f} ms")
    print(f"   95th / 99th Percentile:        {p95_compute:.2f} ms / {p99_compute:.2f} ms")
    print(f"   Max Step Time:                 {max_compute:.2f} ms")
    print(f"   Frames < Frame Period ({frame_period_ms:.2f} ms): {np.mean(step_times_ms < frame_period_ms) * 100.0:.1f}%")
    print("-" * 76)
    print("3. End-to-End Closed-Loop Latency (Algorithmic Lag + Per-Frame Compute):")
    print(f"   Continuous Rate Lag:           {streamer.future_frames} frame(s) = {rate_lag_ms:.2f} ms")
    print(f"   Discrete Trigger Lag:          {streamer.future_frames + 1} frame(s) = {discrete_lag_ms:.2f} ms")
    print(f"   Total E2E Latency (Mean):      {discrete_lag_ms + mean_compute:.2f} ms  "
          f"(95th pct: {discrete_lag_ms + p95_compute:.2f} ms)")
    print(f"   Events Within <100 ms Budget:  "
          f"{np.mean((discrete_lag_ms + step_times_ms) < 100.0) * 100.0:.1f}%")
    print("=" * 76)

    return df_summary, streamed_rates, detected_spikes, step_times_ms