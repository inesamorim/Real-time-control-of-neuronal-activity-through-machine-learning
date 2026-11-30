import os
from caiman.source_extraction.cnmf import cnmf
import numpy as np
import pandas as pd

def fit_model(images, model):
    """Create a fresh CNMF object from `opts` and fit it (patch-based).

    A new object is built on every call, so no state from a previous
    fit can leak into this one.

    Args:
        images (np.ndarray): Movie, shape (T, height, width).
        model (cnmf.CNMF): Pre-built CNMF model.
        cluster: Multiprocessing pool (dview) from load_data.
        n_processes (int, optional): Worker count passed to CNMF.
            Default: os.cpu_count() - 1.

    Returns:
        cnmf.CNMF: The fitted model (components not yet evaluated).
    """
    # n_processes = n_processes or max((os.cpu_count() or 2) - 1, 1)
    # model = cnmf.CNMF(n_processes=n_processes, dview=cluster, params=parameters)
    return model.fit(images)
    

def evaluate_model(model, images, cluster, min_SNR=None, rval_thr=None, use_cnn=None):
    """Sort components into accepted / rejected. Cheap to repeat, no refit needed.

    Only the thresholds you pass are changed; the others keep their value.

    Returns:
        (idx_accepted, idx_rejected) as arrays of component indices.
    """
    q = {k: v for k, v in
         {'min_SNR': min_SNR, 'rval_thr': rval_thr, 'use_cnn': use_cnn}.items()
         if v is not None}
    if q:
        model.params.change_params({'quality': q})
    model.estimates.evaluate_components(images, model.params, dview=cluster)
    est = model.estimates
    print(f"{len(est.idx_components)} accepted, {len(est.idx_components_bad)} rejected "
          f"(of {est.A.shape[1]})")
    return est.idx_components, est.idx_components_bad


def refit_full_fov(model, images, cluster):
    """Re-run CNMF on the full field of view, starting from the accepted components.

    Call evaluate_model first. Returns a new model; evaluate it again
    afterwards, since the footprints and traces have changed.
    """
    refit = model.refit(images, dview=cluster)
    return refit


def detected_events_to_table(events_by_roi, frame_rate, strategy='onset',
                             sp_by_roi=None, margin_fraction=0.5):
    """Merge detections per ROI and return a time-sorted two-column table.

    Args:
        events_by_roi (dict): ROI id -> detected frame indices.
        frame_rate (float): Frame rate in Hz. It must match the data the
            frames came from.
        strategy (str): 'raw' (no merging), 'onset', 'peak' or 'margin'.
            The merging rules are those of ``merge_consecutive_detections``.
        sp_by_roi (dict, optional): ROI id -> per-frame inferred activity
            (``sp``). Required for 'peak' and 'margin'.
        margin_fraction (float): Used only by 'margin'.

    Returns:
        pandas.DataFrame: Columns 'ROI id' and 'time (ms)', sorted by time.
        The time is the start of the event's frame (frame * 1000 / frame_rate).
    """
    if frame_rate <= 0:
        raise ValueError('frame_rate must be positive')
    if strategy not in {'raw', 'onset', 'peak', 'margin'}:
        raise ValueError('strategy must be raw, onset, peak, or margin')
    if strategy in {'peak', 'margin'} and sp_by_roi is None:
        raise ValueError('sp_by_roi is required for peak and margin')

    rows = []
    for roi_id, event_frames in events_by_roi.items():
        frames = np.unique(np.asarray(event_frames, dtype=int))
        if not len(frames):
            continue
        if np.any(frames < 0):
            raise ValueError(f'ROI {roi_id} has a negative frame index')

        if strategy == 'raw':
            kept_frames = frames
        else:
            sp = None
            if strategy in {'peak', 'margin'}:
                if roi_id not in sp_by_roi:
                    raise KeyError(f'missing sp trace for ROI {roi_id}')
                sp = sp_by_roi[roi_id]
            try:
                kept_frames = synthetic_data_creation.merge_consecutive_detections(
                    frames, sp, strategy=strategy, margin_fraction=margin_fraction)
            except ValueError as e:
                raise ValueError(f'ROI {roi_id}: {e}') from e

        rows.extend((int(roi_id), float(f) * 1000 / frame_rate) for f in kept_frames)

    table = pd.DataFrame(rows, columns=['ROI id', 'time (ms)'])
    return table.sort_values('time (ms)', kind='stable').reset_index(drop=True)

