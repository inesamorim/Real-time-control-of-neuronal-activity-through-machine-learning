"""1D baseline evaluation of temporal spike deconvolution (OASIS).

Tests how well ``constrained_foopsi`` (the deconvolution used inside CaImAn)
recovers known spikes from single synthetic traces, before any spatial
extraction is involved.

Sections:
    1. Detection: turn the deconvolved signal into event frames.
    2. Evaluation: match detections to the truth (precision, recall, timing).
    3. Experiments: sweeps over SNR, ``s_min``, tolerance, firing rate, ``p``.
    4. Plots of the experiment results.

Traces are simulated with ``trace_construction``.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import find_peaks
from caiman.source_extraction.cnmf.deconvolution import constrained_foopsi

from .trace_construction import make_case


# ================================= Detection ==================================

def detect(trace, p=1, s_min=-3, g=None, thr_method = 'automatic', height_k=0.5, prom=None):
    """Run OASIS on one trace. Returns event frames (indices), plus g and sp."""
    c, bl, c1, g_est, sn, sp, lam = constrained_foopsi(trace, p=p, g=g, s_min=s_min)
    # mu, sigma = np.mean(trace), np.std(trace)
    if s_min is None or s_min == 0:
        return np.where(sp > 0.5*sn)[0], g_est, sp # Filters small L1 / non-negativity residuals
    if thr_method == 'automatic':
        return np.where(sp > 0)[0], g_est, sp # OASIS already hard-thresholded at |s_min| * sn
    elif thr_method == 'peak_detection':
        # Local peak detection prevents multi-frame double-counting
        peaks, _ = find_peaks(sp, height=(height_k*sn), prominence = prom)
        return peaks, g_est, sp
    else:
        raise ValueError("Choose an available thresholding method: 'automatic' or 'peak_detection'")

# ================================= Evaluation =================================

def score(true_frames, detected_frames, tol=1, fr_hz=20):
    """Compare detected events with the true events of a simulated trace.

    Events are matched one-to-one, greedily. For each true event, in time
    order, the closest still-unused detection within ``tol`` frames is paired
    with it. Unpaired true events are misses (false negatives), and unpaired
    detections are false positives.

    Both inputs must be **frame indices** (e.g. ``[10, 26, 55, 70]``, meaning
    events at those frames), not per-frame arrays of 0/1 or of signal values.
    Convert first, e.g. ``np.where(S > thr)[0]``.

    Args:
        true_frames (array-like of int): Frames containing at least one true
            spike (e.g. from ``spike_frames``). Repeated frames are collapsed,
            since two spikes in the same frame cannot be told apart.
        detected_frames (array-like of int): Frames where the detector found
            an event. May be empty.
        tol (int): Maximum distance, in frames, between a true event and a
            detection for them to count as a match. ``tol=0`` requires the
            exact frame.
        fr_hz (float): Frame rate, in Hz, used to convert timing errors to ms.

    Returns:
        dict with:
            tp, fp, fn (int): True positives, false positives, false negatives.
            precision (float): tp / (tp + fp); NaN if nothing was detected.
            recall (float): tp / (tp + fn); NaN if there were no true events.
            bias_ms (float): Median of (detected - true) over matched pairs,
                in ms. Positive means detections come late. NaN if no pairs.
            iqr_ms (float): Interquartile range of the same timing errors,
                in ms, as a measure of spread. NaN if no pairs.

    Notes:
        - The matching is greedy and not guaranteed to be optimal when events
          are packed closer than ``tol``; at low firing rates this rarely
          matters.
        - True negatives are not computed, since most frames contain no
          event and the count would not be informative.
        - Events near the start and end of the recording are not excluded;
          filter both lists beforehand if needed.
        - Timing errors are measured in whole frames, so the finest
          resolution of ``bias_ms`` and ``iqr_ms`` is one frame period
          (50 ms at 20 Hz).
    """
    true_frames = np.unique(true_frames)
    detected = np.sort(np.asarray(detected_frames))
    used = np.zeros(len(detected), dtype=bool)
    errors = []
    tp = 0

    for t in true_frames:
        best = None
        for j in range(len(detected)):
            if used[j] or abs(detected[j] - t) > tol:
                continue
            if best is None or abs(detected[j] - t) < abs(detected[best] - t):
                best = j
        if best is not None:
            used[best] = True
            tp += 1
            errors.append(detected[best] - t)

    fn = len(true_frames) - tp
    fp = len(detected) - tp
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    recall = tp / (tp + fn) if (tp + fn) else np.nan
    f1 = 2 * (precision * recall ) / (precision + recall)
    err_ms = np.array(errors) * 1000 / fr_hz
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision, 'recall': recall,
            'f1_score': f1,
            'bias_ms': np.median(err_ms) if len(err_ms) else np.nan,
            'iqr_ms': np.subtract(*np.percentile(err_ms, [75, 25])) if len(err_ms) else np.nan}


def distance_to_tp(true_frames, detected_frames, tol=1):
    """Return signed offsets for unmatched detections, in frames.

    Matches detections to true events one-to-one within `tol`, using the
    scorer's greedy nearest-match rule. Positive offsets mean a detection
    occurred after its nearest true event.

    example: 
        - suppose true_frames = [10,20,30] and detected_frames = [9,21,22,40]
        - then, it returns [2,10]
    """
    true_frames = np.unique(np.asarray(true_frames, dtype=int)) # where the spikes act7ually ocurred
    detected_frames = np.sort(np.asarray(detected_frames, dtype=int)) # frames where the detector (constrained_foopsi) inferred an event
    matched = np.zeros(len(detected_frames), dtype=bool)

    for true_frame in true_frames:
        candidates = np.flatnonzero(
            (~matched) & (np.abs(detected_frames - true_frame) <= tol)
        ) #returns the indices of eligible detections
        if len(candidates):
            best = candidates[
                np.argmin(np.abs(detected_frames[candidates] - true_frame))
            ] #if distance is the same, the first to happen is chosen
            matched[best] = True

    false_positives = detected_frames[~matched] #detected but not matched to any true event
    if not len(true_frames) or not len(false_positives):
        return np.array([], dtype=int)

    nearest_true = true_frames[
        np.abs(true_frames[:, None] - false_positives).argmin(axis=0)
    ]
    return false_positives - nearest_true


def merge_consecutive_detections(detected_frames, sp, strategy='margin', margin_fraction=0.5):
    """Collapse each consecutive detection run to one representative frame.

    strategy='onset' keeps the first frame; 'peak' keeps the largest sp;
    'margin' keeps the peak only when it exceeds onset sp by the given
    fraction of their mean. This always merges each run into one event.
    sp is only needed for 'peak' and 'margin'.
    """
    if strategy not in {'onset', 'peak', 'margin'}:
        raise ValueError("strategy must be 'onset', 'peak', or 'margin'")
    if margin_fraction < 0:
        raise ValueError('margin_fraction must be non-negative')

    frames = np.sort(np.asarray(detected_frames, dtype=int))
    if not len(frames):
        return frames
    if frames[0] < 0:
        raise ValueError('detected frames must be non-negative')

    amplitudes = None
    if strategy in {'peak', 'margin'}:
        if sp is None:
            raise ValueError(f"sp is required for strategy '{strategy}'")
        amplitudes = np.asarray(sp)
        if frames[-1] >= len(amplitudes):
            raise ValueError('detected frames must be valid indices into sp')

    runs = np.split(frames, np.flatnonzero(np.diff(frames) > 1) + 1)
    kept = []
    for run in runs:
        onset = run[0]
        if strategy == 'onset':
            kept.append(onset)
            continue
        peak = run[np.argmax(amplitudes[run])]
        if strategy == 'peak':
            kept.append(peak)
        else:  # margin
            onset_sp, peak_sp = amplitudes[onset], amplitudes[peak]
            margin = margin_fraction * (onset_sp + peak_sp) / 2
            kept.append(peak if peak_sp - onset_sp > margin else onset)
    return np.asarray(kept, dtype=int)

# ================================ Experiments =================================

def grid_search_snr_smin(snr_values, merge_options, seeds, h, s_min_values, fr=20):
    """Grid search over SNR, ``s_min`` and consecutive-detection merging.

    For every (SNR, ``s_min``, seed) it simulates one neuron (1 Hz, 300 s),
    runs OASIS once, and scores each merging strategy on the same detections
    (tolerance of one frame).

    Args:
        snr_values (list of float): SNR values to simulate.
        merge_options (dict): Label -> ``None`` (no merging) or
            ``(strategy, margin_fraction)`` for ``merge_consecutive_detections``.
        seeds (iterable of int): One simulated neuron per seed.
        h (np.ndarray): Kernel from ``make_kernel``.
        s_min_values (list of float): Values of OASIS ``s_min`` to test.
        fr (float): Frame rate, in Hz.

    Returns:
        pandas.DataFrame: Mean and standard deviation across seeds of
        precision, recall and F1, plus mean false positives and negatives and
        timing bias, for each (SNR, ``s_min``, strategy). Rounded to 3 decimals.
    """
    # Store one row per SNR, seed, and strategy
    records = []

    for snr in snr_values:
        for s_min in s_min_values:
            for seed in seeds:

                # Generate one synthetic neuron
                rng = np.random.default_rng(seed)

                trace, true_frames = make_case(
                    1.0, 300, fr, snr, h, rng
                )

                # Run CaImAn once per trace
                det_frames, g_est, sp = detect(
                    trace, p=1, s_min=s_min
                )

                # Evaluate all strategies on the same trace
                for label, options in merge_options.items():

                    if options is None:
                        frames_to_score = det_frames
                    else:
                        strategy, margin_fraction = options

                        frames_to_score = merge_consecutive_detections(
                            det_frames,
                            sp,
                            strategy=strategy,
                            margin_fraction=margin_fraction,
                        )

                    metrics = score(
                        true_frames,
                        frames_to_score,
                        tol=1,
                        fr_hz=fr,
                    )

                    tp = metrics["tp"]
                    fp = metrics["fp"]
                    fn = metrics["fn"]
                    f1 = metrics['f1_score']


                    records.append({
                        "snr": snr,
                        "s_min": s_min,
                        "seed": seed,
                        "strategy": label,
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        "precision": metrics["precision"],
                        "recall": metrics["recall"],
                        "f1": f1,
                        "bias_ms": metrics["bias_ms"],
                        "iqr_ms": metrics["iqr_ms"],
                    })

    # Full results: one row per individual experiment
    results_df = pd.DataFrame(records)

    # Mean and standard deviation across seeds
    summary = (
        results_df
        .groupby(["snr", "s_min", "strategy"])
        .agg(
            precision_mean=("precision", "mean"),
            precision_std=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_std=("recall", "std"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            fp_mean=("fp", "mean"),
            fn_mean=("fn", "mean"),
            bias_mean_ms=("bias_ms", "mean"),
            iqr_mean_ms=("iqr_ms", "mean"),
        )
        .reset_index()
    )

    return (summary.round(3))

def run_snr_smin_sweep(
        snr_list = [2, 3, 5, 8, 12],
        s_min_list = [0, -2, -3 , -4, -5],
        num_seeds = 30,
        fr = 20,
        h = 0.1
):
    """Sweeps across SNR and s_min values and returns DataFrames for F1, Precision, and Recall."""
    s_min_labels = [
        "None ($L_1$)" if s is None else str(s) for s in s_min_list
    ]

    n_rows, n_cols = len(s_min_list), len(snr_list)
    # three separate arrays (chained assignment would make them the same array)
    f1_mat = np.zeros((n_rows, n_cols))
    prec_mat = np.zeros((n_rows, n_cols))
    rec_mat = np.zeros((n_rows, n_cols))

    for j, snr in enumerate(snr_list):
        for i, s_min in enumerate(s_min_list):
            res = []
            for seed in range(num_seeds):
                rng = np.random.default_rng(seed)
                trace, true_frames = make_case(
                    1.0, 300, fr, snr, h, rng
                )
                det_frames, _, sp = detect(trace, p=1, s_min=s_min)
                r = score(true_frames, det_frames, tol=1, fr_hz=fr)
                res.append(r)

            f1_mat[i,j] = np.nanmean([r['f1_score'] for r in res])
            prec_mat[i,j] = np.nanmean([r['precision'] for r in res])
            rec_mat[i,j] = np.nanmean([r['recall'] for r in res])

    # Wrap into labeled DataFrames 
    results = { "f1_score": pd.DataFrame(f1_mat, index=s_min_labels, columns=snr_list), 
               "precision": pd.DataFrame( prec_mat, index=s_min_labels, columns=snr_list ), 
               "recall": pd.DataFrame(rec_mat, index=s_min_labels, columns=snr_list), } 
    return results

def run_experiment_2( snr_list=[2, 3, 5, 8, 12], s_min=-2, num_seeds=30, fr=20, h=0.1): 
    """Compares 'automatic' (np.where) vs 'peak_detection' (find_peaks) across SNR levels.""" 
    records = [] 
    for snr in snr_list: 
        for method in ['automatic', 'peak_detection']: 
            res = [] 
            for seed in range(num_seeds): 
                rng = np.random.default_rng(seed) 
                trace, true_frames = make_case( 1.0, 300, fr, snr, h, rng )
                det_frames, _, sp = detect(trace, s_min=s_min, thr_method=method)
                r = score( true_frames, det_frames, tol=1, fr_hz=fr ) 
                res.append(r) 
            records.append({ 'SNR': snr, 'Method': method, 'Precision': np.nanmean([r['precision'] for r in res]), 
                            'Recall': np.nanmean([r['recall'] for r in res]), 'F1-Score': np.nanmean([r['f1_score'] for r in res]), 
                            'Avg_Detected_Events': np.nanmean([r['tp'] + r['fp'] for r in res]) }) 
    df_exp2 = pd.DataFrame(records) 
    return df_exp2

def run_find_peaks_sweep(h, num_seeds = 30, s_min=-2, snr = 8.0,
                         h_list=[0.2, 0.4, 0.5,  0.6, 0.8, 1.0, 1.2], p_list=[None, 0.1, 0.2, 0.3, 0.5, 0.7], 
                         tol=1, fr=20.0): 
    """Sweeps find_peaks thresholds using the provided simulation kernel.""" 
    records = [] 
    for h_coef in h_list: 
        for p in p_list: 
            res = [] 
            for seed in range(num_seeds): 
                rng = np.random.default_rng(seed) 
                trace, true_frames = make_case( 1.0, 300, fr, snr, h, rng )
                det_frames, _, sp = detect(trace, s_min=s_min, thr_method='peak_detection', height_k=h_coef, prom=p)
                r = score( true_frames, det_frames, tol=tol, fr_hz=fr ) 
                res.append(r) 
            records.append({ 'height_coef': h_coef, 'prominence': p, 'Method': 'find_peaks', 'Precision': np.nanmean([r['precision'] for r in res]), 
                            'Recall': np.nanmean([r['recall'] for r in res]), 'F1-Score': np.nanmean([r['f1_score'] for r in res]), 
                            'Avg_Detected_Events': np.nanmean([r['tp'] + r['fp'] for r in res]) })
    df = pd.DataFrame(records)
    return df

def run_snr_find_peaks_sweep( 
    h, snr_list=[2.0, 3.5, 5.0, 8.0, 12.0], 
    h_list=[0.2, 0.5, 1.0, 2.0], p_list=[None, 0.2, 0.5, 1.0],
    num_seeds=30, s_min=-2, tol=1, fr=20.0, ): 
    
    """Sweeps height and prominence across multiple SNR levels to locate where 
    threshold parameters begin to break down under realistic in vivo noise. """ 
    
    records = [] 
    for snr in snr_list: 
        print(f"Sweeping SNR = {snr}...") 
        for h_coef in h_list: 
            for p in p_list: 
                res = [] 
                for seed in range(num_seeds): 
                    rng = np.random.default_rng(seed) 
                    trace, true_frames = make_case(1.0, 300, fr, snr, h, rng) 
                    det_frames, _, sp = detect( trace, s_min=s_min, thr_method="peak_detection", 
                                                height_k=h_coef, prom=p, ) 
                    r = score(true_frames, det_frames, tol=tol, fr_hz=fr) 
                    res.append(r) 
                records.append({ "SNR": snr, "height_coef": h_coef, 
                                "prominence": "None" if p is None else p, 
                                "Precision": np.nanmean([r["precision"] for r in res]), 
                                "Recall": np.nanmean([r["recall"] for r in res]), 
                                "F1-Score": np.nanmean([r["f1_score"] for r in res]), 
                                "Avg_Detected_Events": np.nanmean( [r["tp"] + r["fp"] for r in res] ), }) 
    df_snr_sweep = pd.DataFrame(records) 
    return df_snr_sweep

def run_experiment_3(
    snr_list=[2, 3, 5, 8, 12],
    tol_list=[0, 1, 2, 3, 4, 5],
    s_min=-2,
    num_seeds=30,
    fr=20,
    h=0.1
):
  """Sweeps matching tolerance window (tol) across different SNR levels using optimal s_min = -2 and peak_detection."""
  records = []

  for snr in snr_list:
    for tol in tol_list:
      res = []
      for seed in range(num_seeds):
        rng = np.random.default_rng(seed)
        trace, true_frames = make_case(
            1.0, 300, fr, snr, h, rng
        )

        det_frames, _ , sp = detect(trace, s_min=s_min, thr_method='peak_detection')

        # 3. Score with varying tolerance window
        r = score(
            true_frames, det_frames, tol=tol, fr_hz=fr
        )
        res.append(r)

      records.append({
          'SNR': snr,
          'Tolerance_Frames': tol,
          'Tolerance_ms': (tol / fr) * 1000,
          'Precision': np.nanmean([r['precision'] for r in res]),
          'Recall': np.nanmean([r['recall'] for r in res]),
          'F1-Score': np.nanmean([r['f1_score'] for r in res]),
          'Mean_Jitter_ms': np.nanmedian([r['bias_ms'] for r in res]),
      })

  return pd.DataFrame(records)

def run_experiment_4( snr_list=[2, 3, 5, 8, 12], firing_regimes={'Sparse (0.5 Hz)': 0.5, 'Moderate (1.0 Hz)': 1.0,  'Moderate (2.0 Hz)': 2.0, 'Bursting (5.0 Hz)': 5.0}, 
                     s_min=-2, num_seeds=30, fr=20, h=0.1):
    """ Evaluates OASIS deconvolution across different firing densities and SNR levels. """ 
    records = [] 
    for snr in snr_list: 
        for regime_name, rate in firing_regimes.items(): 
            res = [] 
            for seed in range(num_seeds): 
                rng = np.random.default_rng(seed) 
                trace, true_frames = make_case( dur_s=300, fr_hz=fr, snr=snr, h=h, rng=rng, rate_hz=rate )
                det_frames, _ , sp = detect(trace, s_min=s_min, thr_method='peak_detection') 
                r = score(true_frames, det_frames, tol=1, fr_hz=fr) 
                res.append(r) 
            records.append({ 'SNR': snr, 'Regime': regime_name, 'Firing_Rate_Hz': rate, 
                            'Precision': np.nanmean([r['precision'] for r in res]), 
                            'Recall': np.nanmean([r['recall'] for r in res]), 
                            'F1-Score': np.nanmean([r['f1_score'] for r in res]), 
                            'True_Spikes_Mean': np.nanmean([r['tp'] + r['fn'] for r in res]), 
                            'Detected_Spikes_Mean': np.nanmean([r['tp'] + r['fp'] for r in res]) }) 
    return pd.DataFrame(records)

def run_experiment_5( snr_list=[2, 3, 5, 8, 12], model_orders=[1, 2], s_min=-2, num_seeds=30, fr=20.0, h=0.1, rate=1.0 ):
    """Sweeps model order (p=1 vs p=2) across SNR levels on jGCaMP8f 20 Hz traces.""" 
    records = [] 
    print(f'Running Experiment 5 (p=1 vs p=2) across {num_seeds} seeds...') 
    for snr in snr_list: 
        for p in model_orders: 
            res = [] 
            for seed in range(num_seeds): 
                rng = np.random.default_rng(seed) 
                trace, true_frames = make_case( dur_s=300, fr_hz=fr, snr=snr, h=h, rng=rng, rate_hz=rate )
                det_frames, _ , sp = detect(trace, p=p, s_min=s_min, thr_method='peak_detection') 
                r = score(true_frames, det_frames, tol=1, fr_hz=fr) 
                res.append(r) 
            records.append({ 'SNR': snr, 'Model_Order': f'p = {p}', 
                            'Precision': np.mean([r['precision'] for r in res]), 
                            'Recall': np.mean([r['recall'] for r in res]), 
                            'F1_Score': np.mean([r['f1_score'] for r in res]), 
                            'Timing_Jitter_ms': np.nanmean( [abs(r['bias_ms']) for r in res] ), }) 
    return pd.DataFrame(records)

# =================================== Plots ====================================

def plot_spike_detection_results(
    results,
    strategies=None,
    include_std=True,
    include_timing=True,
    figsize=(16, 5)
):
    """
    Plot synthetic spike-detection experiment results.

    Parameters
    ----------
    results : pandas.DataFrame
        Expected columns:
        snr, s_min, strategy,
        precision_mean, precision_std,
        recall_mean, recall_std,
        f1_mean, f1_std,
        fp_mean, fn_mean,
        bias_mean_ms, iqr_mean_ms

    strategies : list, optional
        Strategies to include. If None, use all strategies.

    include_std : bool
        Whether to display standard-deviation error bars.

    include_timing : bool
        Whether to plot timing statistics.

    figsize : tuple
        Figure size for the plots.

    Returns
    -------
    figures : list
        List of Matplotlib figures.
    """

    df = results.copy()

    # Validate the required columns
    required = [
        "snr", "s_min", "strategy",
        "precision_mean", "recall_mean", "f1_mean"
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Filter strategies if requested
    if strategies is not None:
        df = df[df["strategy"].isin(strategies)].copy()

    if df.empty:
        raise ValueError("No results remain after filtering strategies.")

    figures = []
    snr_values = sorted(df["snr"].unique())

    # ---------------------------------------------------------
    # 1. Precision, recall and F1-score versus s_min
    # ---------------------------------------------------------
    fig, axes = plt.subplots(
        1, len(snr_values),
        figsize=figsize,
        sharey=True,
        squeeze=False
    )
    axes = axes.ravel()
    metrics = [
        ("Precision", "precision_mean", "precision_std", "#8ec7dd"),
        ("Recall", "recall_mean", "recall_std", "#ebd088"),
        ("F1-score", "f1_mean", "f1_std", "#e9b7e6")
    ]

    for ax, snr in zip(axes, snr_values):
        subset = df[df["snr"] == snr]
        # Average across strategies for an overall view
        grouped = subset.groupby("s_min", as_index=False).agg({
            col: "mean"
            for _, mean_col, std_col, _ in metrics
            for col in [mean_col, std_col]
            if col in subset.columns
        })
        grouped = grouped.sort_values("s_min")
        for label, mean_col, std_col, color in metrics:
            if mean_col not in grouped.columns:
                continue

            x = grouped["s_min"]
            y = grouped[mean_col]

            if include_std and std_col in grouped.columns:
                ax.errorbar(
                    x, y,
                    yerr=grouped[std_col],
                    marker="o",
                    capsize=3,
                    label=label,
                    color=color
                )
            else:
                ax.plot(x, y, marker="o", label=label)

        ax.set_title(f"SNR = {snr}")
        ax.set_xlabel("Minimum allowed event amplitude (s_min)")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[0].set_ylabel("Score")
    fig.suptitle("Spike Detection Performance vs s_min")
    fig.tight_layout()
    figures.append(fig)

    # ---------------------------------------------------------
    # 2. False positives and false negatives versus s_min
    # ---------------------------------------------------------
    fp_col = "fp_mean"
    fn_col = "fn_mean"

    if fp_col in df.columns and fn_col in df.columns:
        fig, axes = plt.subplots(
            1, len(snr_values),
            figsize=figsize,
            squeeze=False
        )
        axes = axes.ravel()

        for ax, snr in zip(axes, snr_values):
            subset = (
                df[df["snr"] == snr]
                .groupby("s_min", as_index=False)[[fp_col, fn_col]]
                .mean()
                .sort_values("s_min")
            )

            ax.plot(
                subset["s_min"], subset[fp_col],
                marker="o", label="False positives",
                color="#8ec7dd"
            )
            ax.plot(
                subset["s_min"], subset[fn_col],
                marker="s", label="False negatives",
                color="#ebd088"
            )

            ax.set_title(f"SNR = {snr}")
            ax.set_xlabel("s_min")
            ax.set_ylabel("Mean number of events")
            ax.grid(True, alpha=0.3)
            ax.legend()

        fig.suptitle("False Positives and False Negatives vs s_min")
        fig.tight_layout()
        figures.append(fig)

    # ---------------------------------------------------------
    # 3. Timing bias and timing IQR versus s_min
    # ---------------------------------------------------------
    if include_timing:
        bias_col = "bias_mean_ms"
        iqr_col = "iqr_mean_ms"

        if bias_col in df.columns:
            fig, axes = plt.subplots(
                1, len(snr_values),
                figsize=figsize,
                squeeze=False
            )
            axes = axes.ravel()

            for ax, snr in zip(axes, snr_values):
                subset = (
                    df[df["snr"] == snr]
                    .groupby("s_min", as_index=False)[
                        [c for c in [bias_col, iqr_col] if c in df.columns]
                    ]
                    .mean()
                    .sort_values("s_min")
                )

                ax.plot(
                    subset["s_min"], subset[bias_col],
                    marker="o", label="Mean timing bias",
                    color="#e9b7e6"
                )

                if iqr_col in subset.columns:
                    ax.plot(
                        subset["s_min"], subset[iqr_col],
                        marker="s", label="Timing IQR",
                        color="#8ec7dd"
                    )

                ax.axhline(0, linestyle="--", linewidth=1)
                ax.set_title(f"SNR = {snr}")
                ax.set_xlabel("s_min")
                ax.set_ylabel("Time (ms)")
                ax.grid(True, alpha=0.3)
                ax.legend()

            fig.suptitle("Spike Timing Accuracy vs s_min")
            fig.tight_layout()
            figures.append(fig)

    # ---------------------------------------------------------
    # 4. F1-score comparison between strategies
    # ---------------------------------------------------------
    if df["strategy"].nunique() > 1:
        fig, axes = plt.subplots(
            1, len(snr_values),
            figsize=figsize,
            sharey=True,
            squeeze=False
        )
        strategies_colors = {
                "onset": "#8ec7dd",
                "peak": "#5b8cc4",
                "raw": "#e9b7e6",
                "margin_25%": "#df9a1b",
                "margin_50%": "#df8787"
        }
        axes = axes.ravel()

        for ax, snr in zip(axes, snr_values):
            subset = df[df["snr"] == snr]

            for strategy in sorted(subset["strategy"].unique()):
                strategy_df = (
                    subset[subset["strategy"] == strategy]
                    .sort_values("s_min")
                )

                ax.plot(
                    strategy_df["s_min"],
                    strategy_df["f1_mean"],
                    marker="o",
                    label=strategy,
                    color= strategies_colors.get(strategy)
                )

            ax.set_title(f"SNR = {snr}")
            ax.set_xlabel("s_min")
            ax.set_ylim(0, 1.05)
            ax.grid(True, alpha=0.3)
            ax.legend()

        axes[0].set_ylabel("F1-score")
        fig.suptitle("F1-score by Event-Time Strategy")
        fig.tight_layout()
        figures.append(fig)

    plt.show()

    return figures

def plot_single_heatmap(
    df_metric,
    metric_name="F1-Score",
    cmap='YlGnBu',
    fig_size=(7, 5),
    highlight_best=True
):
    """Heatmap of one metric over the SNR x s_min grid.

    Args:
        df_metric (pandas.DataFrame): Rows are ``s_min`` values and columns are
            SNR values (e.g. ``results['f1_score']`` from ``run_snr_smin_sweep``).
        metric_name (str): Label of the colour bar and title.
        cmap (str): Matplotlib colormap name.
        fig_size (tuple): Figure size, in inches.
        highlight_best (bool): Draw a red box around the best ``s_min`` of
            each SNR column.

    Returns:
        tuple: ``(fig, ax)``.
    """
    fig, ax = plt.subplots(figsize=fig_size, dpi=120)
    sns.heatmap(
        df_metric, annot=True, fmt=".2f", cmap=cmap, cbar_kws={"label": metric_name},
        linewidths=0.8, linecolor='white', vmin=0.0, vmax=1.0, ax=ax
    )

    ax.set_title(f"OASIS Deconvolution: {metric_name} vs. SNR & $s_{{min}}$", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Signal-to-Noise Ratio (SNR)", fontsize=10, labelpad=8)
    ax.set_ylabel("Regularization Parameter ($s_{min}$)", fontsize=10, labelpad=8)

    if highlight_best:
        for col_idx, col in enumerate(df_metric.columns):
            best_row_idx = df_metric[col].argmax()
            ax.add_patch(
                plt.Rectangle(
                    (col_idx, best_row_idx), 1, 1, fill=False, edgecolor="red", lw=2.5, clip_on=False
                )
            )

    plt.tight_layout()
    return fig, ax

def plot_summary_grid(results_dict, cmap="YlGnBu"):
    """
    Plots a 3-panel figure side-by-side comparing Precision, Recall, and F1-Score.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=120, sharey=True)
    metrics = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1-Score")
    ]

    for ax, (key, title) in zip(axes, metrics):
        sns.heatmap(
            results_dict[key], annot=True, fmt=".2f", cmap=cmap, cbar=True, cbar_kws={"label": title},
            linewidths=0.5, linecolor="white", vmin=0.0, vmax=1.0, ax=ax
        )
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        ax.set_xlabel("SNR", fontsize=11)
        if ax == axes[0]:
            ax.set_ylabel("$s_{min}$ Parameter", fontsize=11)

    plt.suptitle("OASIS Deconvolution Performance Across SNR & $s_{min}$ Sweep", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig, axes

def plot_experiment_2_results(df_exp2, figsize=(14, 10)):
     """Plots 4-panel comparison between 'automatic' (np.where) and 'peak_detection' (find_peaks). 
     Expects df_exp2 with columns: ['SNR', 'Method', 'Precision', 'Recall', 'F1-Score', 'Avg_Detected_Events'] """ 
     # Set aesthetics s
     sns.set_theme(style="whitegrid", palette="muted") 
     fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=120) 
     palette = {"automatic": "#86dde4", "peak_detection": "#e4944a"} 
     markers = {"automatic": "o", "peak_detection": "s"} 
     metrics = [ ( "Precision", axes[0], "Precision vs. SNR", "Precision (True Positives / All Detected)", ), 
                ( "Recall", axes[1], "Recall vs. SNR", "Recall (True Positives / Ground Truth)", ), 
                ("F1-Score", axes[2], "F1-Score vs. SNR", "F1-Score") ] 
     for metric_col, ax, title, ylabel in metrics:
         sns.lineplot( data=df_exp2, x="SNR", y=metric_col, hue="Method", style="Method", markers=markers, dashes=False, linewidth=2, markersize=6, palette=palette, ax=ax, ) 
         ax.set_title(title, fontsize=10, fontweight="bold", pad=10) 
         ax.set_xlabel("Signal-to-Noise Ratio (SNR)", fontsize=8) 
         ax.set_ylabel(ylabel, fontsize=10) 
         ax.set_xticks(df_exp2["SNR"].unique()) # Set y-limits for performance metrics 
         if metric_col in ["Precision", "Recall", "F1-Score"]: 
            ax.set_ylim(-0.05, 1.05) 
            ax.legend(title="Extraction Method", frameon=True) 
            plt.suptitle( "Experiment 2: 'automatic' (np.where) vs. 'peak_detection' (find_peaks)", fontsize=12, fontweight="bold", y=0.98, ) 
     plt.tight_layout()
     return fig, axes


def plot_find_peaks_sweep_results(df, figsize=(15, 5), cmap="YlGnBu"):
    """Plot Precision, Recall, and F1-Score across height/prominence settings."""
    required = {"height_coef", "prominence", "Precision", "Recall", "F1-Score"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"df is missing required columns: {sorted(missing)}")

    plot_data = df.copy()
    plot_data["prominence"] = plot_data["prominence"].map(
        lambda value: "None" if pd.isna(value) else f"{value:g}"
    )
    prominence_order = ["None"] + sorted(
        (value for value in plot_data["prominence"].unique() if value != "None"),
        key=float,
    )
    height_order = sorted(plot_data["height_coef"].unique())

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=120, sharey=True)
    metrics = [
        ("Precision", "Precision"),
        ("Recall", "Recall"),
        ("F1-Score", "F1-Score"),
    ]

    for ax, (metric, title) in zip(axes, metrics):
        values = plot_data.pivot(
            index="prominence", columns="height_coef", values=metric
        ).reindex(index=prominence_order, columns=height_order)
        sns.heatmap(
            values,
            annot=True,
            fmt=".2f",
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            linewidths=0.5,
            linecolor="white",
            cbar_kws={"label": title},
            ax=ax,
        )
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Height coefficient")
        ax.set_ylabel("Prominence" if ax is axes[0] else "")

    fig.suptitle(
        "find_peaks Performance Across Height and Prominence",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    return fig, axes


def plot_snr_find_peaks_sweep_results(df, figsize=None, cmap="YlGnBu"):
    """Plot Precision, Recall, and F1-Score by SNR and threshold combination."""
    required = {"SNR", "height_coef", "prominence", "Precision", "Recall", "F1-Score"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"df is missing required columns: {sorted(missing)}")

    plot_data = df.copy()
    plot_data["prominence"] = plot_data["prominence"].map(
        lambda value: (
            "None"
            if pd.isna(value) or value == "None"
            else f"{float(value):g}"
        )
    )
    prominence_order = ["None"] + sorted(
        (value for value in plot_data["prominence"].unique() if value != "None"),
        key=float,
    )
    height_order = sorted(plot_data["height_coef"].unique())
    snr_order = sorted(plot_data["SNR"].unique())

    # Older sweep outputs contain intermediate cumulative averages for each seed.
    # The final row for each setting contains the complete average.
    plot_data = plot_data.drop_duplicates(
        subset=["SNR", "height_coef", "prominence"], keep="last"
    )

    if figsize is None:
        figsize = (4.5 * len(snr_order), 12)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(
        3, len(snr_order), figsize=figsize, dpi=120, squeeze=False
    )
    metrics = ["Precision", "Recall", "F1-Score"]

    for row, metric in enumerate(metrics):
        for col, snr in enumerate(snr_order):
            snr_data = plot_data[plot_data["SNR"] == snr]
            values = snr_data.pivot(
                index="prominence", columns="height_coef", values=metric
            ).reindex(index=prominence_order, columns=height_order)
            ax = axes[row, col]
            sns.heatmap(
                values,
                annot=True,
                fmt=".2f",
                cmap=cmap,
                vmin=0.0,
                vmax=1.0,
                linewidths=0.5,
                linecolor="white",
                cbar=col == len(snr_order) - 1,
                cbar_kws={"label": metric},
                ax=ax,
            )
            if row == 0:
                ax.set_title(f"SNR = {snr:g}", fontsize=11, fontweight="bold")
            ax.set_xlabel("Height coefficient")
            ax.set_ylabel(
                f"{metric}\nProminence" if col == 0 else ""
            )

    fig.suptitle(
        "find_peaks Performance Across SNR, Height, and Prominence",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    return fig, axes


def plot_experiment_3_results(df_exp3, fr=30, figsize=(15, 5)):
  """Plots Precision, Recall, and F1-Score vs. Tolerance Window across SNR levels."""
  sns.set_theme(style='whitegrid')
  fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=120, sharey=True)

  metrics = [
      ('Precision', 'Precision vs. Matching Window'),
      ('Recall', 'Recall vs. Matching Window'),
      ('F1-Score', 'F1-Score vs. Matching Window'),
  ]

  palette = sns.color_palette('viridis', n_colors=len(df_exp3['SNR'].unique()))

  for ax, (metric, title) in zip(axes, metrics):
    sns.lineplot(
        data=df_exp3,
        x='Tolerance_Frames',
        y=metric,
        hue='SNR',
        marker='o',
        linewidth=2.2,
        palette=palette,
        ax=ax,
    )

    ax.set_title(title, fontsize=10, fontweight='bold', pad=10)
    ax.set_xlabel('Tolerance Window $Delta t$ (Frames)', fontsize=10)
    ax.set_ylabel(metric, fontsize=10)
    ax.set_xticks(df_exp3['Tolerance_Frames'].unique())

    # Add second x-axis label showing milliseconds (at 30 Hz)
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(df_exp3['Tolerance_Frames'].unique())
    ax2.set_xticklabels(
        [f'{int(t/fr*1000)}ms' for t in df_exp3['Tolerance_Frames'].unique()]
    )
    ax2.set_xlabel('Time Window (ms)', fontsize=7, color='gray')
    ax2.grid(False)

    ax.set_ylim(-0.05, 1.05)
    ax.legend(title='SNR', frameon=True, loc='lower right')

  plt.suptitle(
      'Experiment 3: Temporal Matching Tolerance Window Sweep ($Delta t$)',
      fontsize=12,
      fontweight='bold',
      y=1.05,
  )
  plt.tight_layout()
  return fig, axes


def plot_experiment_4_results(df_exp4, figsize=(15, 5)):
    """ Plots Precision, Recall, and F1-Score vs. SNR grouped by Firing Regime. """
    sns.set_theme(style="whitegrid", palette="deep") 
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=120, sharey=True) 
    metrics = [ ('Precision', 'Precision vs. SNR across Firing Densities'), 
               ('Recall', 'Recall vs. SNR across Firing Densities'), 
               ('F1-Score', 'F1-Score vs. SNR across Firing Densities') ] 
    palette = sns.color_palette("Set2", n_colors=len(df_exp4['Regime'].unique())) 
    for ax, (metric, title) in zip(axes, metrics): 
        sns.lineplot( data=df_exp4, x='SNR', y=metric, hue='Regime', style='Regime', 
                     markers=True, dashes=False, linewidth=2.2, markersize=8, palette=palette, ax=ax ) 
        ax.set_title(title, fontsize=11, fontweight='bold', pad=10) 
        ax.set_xlabel('Signal-to-Noise Ratio (SNR)', fontsize=10) 
        ax.set_ylabel(metric, fontsize=10) 
        ax.set_xticks(df_exp4['SNR'].unique()) 
        ax.set_ylim(-0.05, 1.05) 
        ax.legend(title='Firing Regime', frameon=True)
    plt.suptitle("Experiment 4: Impact of Spike Density & Bursting Kinetics on OASIS", fontsize=14, fontweight='bold', y=1.03) 
    plt.tight_layout() 
    return fig, axes


def plot_experiment_5_results(df_exp5, figsize=(14, 5)):
    """Generates publication-ready plots for Experiment 5.""" 
    sns.set_theme(style='whitegrid') 
    fig, axes = plt.subplots(2, 2, figsize=figsize, dpi=120, sharey=False) 
    palette = {'p = 1': '#3498db', 'p = 2': '#e74c3c'} 
    markers = {'p = 1': 'o', 'p = 2': 's'} 
    # Panel 1: F1-Score 
    sns.lineplot( data=df_exp5, x='SNR', y='F1_Score', hue='Model_Order', style='Model_Order', markers=markers, dashes=False,
                  linewidth=2.2, palette=palette, ax=axes[0][0]) 
    axes[0][0].set_title('F1-Score vs. SNR', fontweight='bold') 
    axes[0][0].set_ylim(-0.05, 1.05) 
    axes[0][0].set_ylabel('F1-Score') 
    # Panel 2: Precision
    sns.lineplot( data=df_exp5, x='SNR', y='Precision', hue='Model_Order', style='Model_Order', markers=markers, dashes=False, 
                 linewidth=2.2, palette=palette, ax=axes[0][1], ) 
    axes[0][1].set_title('Precision vs. SNR', fontweight='bold') 
    axes[0][1].set_ylim(-0.05, 1.05) 
    axes[0][1].set_ylabel('Precision') 
    # Panel 3: Recall 
    sns.lineplot( data=df_exp5, x='SNR', y='Recall', hue='Model_Order', style='Model_Order', markers=markers, dashes=False, 
                    linewidth=2.2, palette=palette, ax=axes[1][0], ) 
    axes[1][0].set_title('Recall vs. SNR', fontweight='bold') 
    axes[1][0].set_ylim(-0.05, 1.05) 
    axes[1][0].set_ylabel('Recall') 
    # Panel 4: Timing Jitter (ms) 
    sns.lineplot( data=df_exp5, x='SNR', y='Timing_Jitter_ms', hue='Model_Order', style='Model_Order', markers=markers, dashes=False, 
                 linewidth=2.2, palette=palette, ax=axes[1][1], ) 
    axes[1][1].set_title('Absolute Timing Jitter (ms)', fontweight='bold') 
    axes[1][1].set_ylabel('Mean Absolute Error (ms)') 
    for ax in axes.flat:
        ax.set_xlabel("Signal-to-Noise Ratio (SNR)")
        ax.set_xticks(df_exp5["SNR"].unique())
    plt.suptitle( 'Experiment 5: Model Order Comparison (p=1 vs p=2) on jGCaMP8f (20 Hz)', fontsize=13, fontweight='bold', y=1.03, ) 
    plt.tight_layout() 
    return fig, axes
