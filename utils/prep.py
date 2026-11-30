import os
import time
import uuid
import numpy as np
import caiman as cm
from caiman.source_extraction.cnmf import params as cnmf_params
from caiman.source_extraction.cnmf import cnmf
from caiman.utils.visualization import nb_view_quilt
from scipy.optimize import curve_fit
from scipy.ndimage import maximum_filter, percentile_filter, uniform_filter1d
from scipy.signal import find_peaks
from scipy.optimize import curve_fit


#================================================ INFER DECAY TIME ===============================================================

def decay_tau(trace, onset, fr, n_frames=None):
    """Fit exp(-t/tau) to the decay after a transient peak. Returns tau in seconds.
    
    Args:
        trace (np.ndarray): 1D array of fluorescence values.
        onset (int): Index of the peak to fit (where the rise begins).
        fr (float): Frame rate, in frames per second.
        n_frames (int, optional): Number of frames to use for fitting. If None,
            uses 3 seconds worth of frames."""
    seg = trace[onset:onset + (n_frames or int(3 * fr))] #cuts out the segment of the trace to fit
    pk = int(np.argmax(seg)) #peak of the segment
    y = seg[pk:] - seg[pk:].min() #keep only the decay part of the segment, and subtract the minimum to set baseline to 0
    t = np.arange(len(y)) / fr #build time vector in seconds
    f = lambda t, a, tau: a * np.exp(-t / tau) #the line we expect the decay to follow
    (a, tau), _ = curve_fit(f, t, y, p0=(y[0], 0.5), bounds=(0, [np.inf, 10])) #fit the decay to the expected line, with initial guess of a=y[0] and tau=0.5, and bounds of a>0 and tau<10
    return tau



def candidate_rois(corr_img, n=20, min_dist=15):
    """Local maxima of the correlation image, strongest first."""
    is_max = maximum_filter(corr_img, size=min_dist) == corr_img
    ys, xs = np.where(is_max)
    order = np.argsort(corr_img[ys, xs])[::-1][:n]
    return list(zip(ys[order], xs[order]))

def roi_trace(images, y, x, r, fr):
    """Mean intensity in a disc of radius r (pixels), minus a slow baseline."""
    m = r + 1
    y0, y1 = max(y - m, 0), min(y + m + 1, images.shape[1])
    x0, x1 = max(x - m, 0), min(x + m + 1, images.shape[2])
    crop = np.asarray(images[:, y0:y1, x0:x1], dtype=float)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    tr = crop[:, (yy - y) ** 2 + (xx - x) ** 2 <= r ** 2].mean(axis=1)
    return tr - percentile_filter(tr, 10, size=int(5 * fr))

def taus_from_trace(tr, fr, k=5, window_s=2.5):
    """Fit an exponential (with offset) after each isolated transient peak."""
    d = np.diff(tr)
    sigma = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)  # noise estimate
    peaks, _ = find_peaks(uniform_filter1d(tr, 3), prominence=k * sigma)
    w = int(window_s * fr)
    f = lambda t, a, tau, c: a * np.exp(-t / tau) + c
    taus = []
    for j, pk in enumerate(peaks):
        prev_ok = j == 0 or pk - peaks[j - 1] >= w
        next_ok = j == len(peaks) - 1 or peaks[j + 1] - pk >= w
        if not (prev_ok and next_ok) or pk + w > len(tr):
            continue
        y, t = tr[pk:pk + w], np.arange(w) / fr
        try:
            (a, tau, c), _ = curve_fit(f, t, y, p0=(y[0] - y[-1], 0.5, y[-1]),
                                       bounds=([0, 0.01, -np.inf], [np.inf, 10, np.inf]))
            taus.append(tau)
        except RuntimeError:
            pass
    return taus

#=========================================================================================================================================

def start_cluster(num_processors_to_use=None):
    """Start a multiprocessing cluster for CaImAn.

    Any existing global ``cluster`` is terminated first, and a new one is created.

    Args:
        num_processors_to_use (int, optional): Number of worker processes.
            If None, CaImAn chooses the default.
    Returns:
        cluster: The multiprocessing pool (``dview``), to pass to later
        CaImAn calls and to stop when finished.
    """
    if 'cluster' in globals() and cluster is not None:
        cluster.terminate()

    _, cluster, n_processes = cm.cluster.setup_cluster(
        backend='multiprocessing', n_processes=num_processors_to_use,
        ignore_preexisting=True)
    print(f"Initialized multicore processing with a pool of {n_processes} CPU cores")
    return cluster, n_processes

def load_data(path, n_frames=None, cluster=None, crop=None):
    """Star0t a processing cluster and convert a movie to a memory-mapped file.

    Any existing global ``cluster`` is terminated first, a new multiprocessing
    pool is created, and the movie is written to a ``.mmap`` file (in CaImAn's temp folder) 
    so CaImAn can read it in parallel. The memmap is then
    loaded and reshaped into a (T, height, width) array.

    Args:
        path (str): Path to the movie file (.avi, .tif, ...).
        n_frames (int, optional): If given, only the first ``n_frames`` frames
            are used (useful while tuning parameters). Default: whole movie.
        cluster (multiprocessing.Pool, optional): Existing multiprocessing pool.


    Returns:
        images (np.ndarray): Memory-mapped movie, shape (T, height, width).
        mmap_path (str): Path of the ``.mmap`` file.
        correlation_image (np.ndarray): Correlation image of the movie.


    """
    path = os.path.abspath(path)
    stem = os.path.splitext(os.path.basename(path))[0]
    suffix = f'_sub_{n_frames}frames' if n_frames else ''
    tag = time.strftime("%Y%m%d_%H%M%S") + '_' + uuid.uuid4().hex[:4]


    movie_orig = cm.load(path) if n_frames is None else cm.load(path, subindices=range(n_frames))
    if crop is not None:
        y = crop
        movie_orig = movie_orig[:, y:, :]
        # print(movie_orig.shape)
    src = os.path.join(cm.paths.get_tempdir(), f'{stem}{suffix}_{tag}.tif')
    movie_orig.save(src)
    correlation_image = cm.local_correlations(movie_orig, swap_dim=False)
    correlation_image[np.isnan(correlation_image)] = 0 # get rid of NaNs, if they exist

    mmap_path = cm.save_memmap([src], base_name=f'memmap_{stem}{suffix}_{tag}',
                               order='C', border_to_0=0, dview=cluster,
                               slices=[slice(0, n_frames)] if n_frames else None)

    Yr, dims, T = cm.load_memmap(mmap_path)
    images = np.reshape(Yr.T, [T] + list(dims), order='F')
    return images, mmap_path, correlation_image

def build_model(mmap_path, fr, decay_time, dxy, cell_diameter_um, cluster, n_processes=None,
                 k=4, p=1, method='greedy_roi', use_cnn=False,
                 min_SNR=2.0, rval_thr=0.85, merge_thr=0.8, nb=2,
                 ssub=1, tsub=1, bas_nonneg=True, cnn_thr=0.2, cnn_lowest=0.1):
    """Build a CaImAn CNMF object from physical units.

    The spatial parameters (gSig, gSiz, rf, stride) are derived from the pixel
    size and the expected cell diameter, so the same call works for different
    microscopes. The multipliers for rf and stride are starting values, not
    tuned for any dataset.

    Args:
        mmap_path (str): Path of the memory-mapped movie (from load_data).
        fr (float): Frame rate, in frames per second.
        decay_time (float): Typical length of a calcium transient, in seconds.
        dxy (tuple): Pixel size (x, y), in um per pixel.
        cell_diameter_um (float): Expected cell diameter, in um. gSig is set to
            half of it in pixels (at least 1).
        k (int): Maximum number of components seeded per patch.
        p (int): Order of the autoregressive model. p >= 1 is needed for the
            deconvolved signal S to be computed.
        method (str): Initialization method ('greedy_roi' or 'corr_pnr').
        use_cnn (bool): If True, also use the pretrained CNN to evaluate
            component footprints.
        min_SNR (float): Minimum trace SNR to accept a component.
        rval_thr (float): Minimum spatial correlation to accept a component.
        merge_thr (float): Correlation above which neighboring components
            are merged.
        nb (int): Number of background components.
        ssub, tsub (int): Spatial and temporal subsampling factors used
            during initialization.
        bas_nonneg (bool): Constrain the fluorescence baseline to be nonnegative.
        cnn_thr (float): CNN score above which a component can be accepted
            (only used if use_cnn is True).
        cnn_lowest (float): CNN score below which a component is always
            rejected (only used if use_cnn is True).

    Returns:
        CNMF: CNMF object ready to be used for source extraction.
    """
    dx = float(np.mean(dxy)) #um per pixel
    gSig = np.round(cell_diameter_um/dx/2).astype(int) # half size of cell in pixels
    gSig = max(gSig, 1) # ensure gSig is at least 1
    parameter_dict = {
        'data': {
            'fnames': [mmap_path],
            'fr': fr,
            'dxy': dxy,
            'decay_time': decay_time,
        },
        'init': {
                'K': k, 
                'gSig': np.array([gSig, gSig]),
                'gSiz': np.array([2*gSig+1, 2*gSig+1]),
                'method_init': method,
                'rolling_sum': True,
                'ssub': ssub,
                'tsub': tsub,         
                'nb': nb
        },
        'merging': {
                'merge_thr': merge_thr
        },
        'patch': {
                'rf': 4*gSig,
                'stride': round(1.5*gSig)
        },
        'quality': {
                'min_SNR': min_SNR,
                'rval_thr': rval_thr,
                'use_cnn': use_cnn,
                'min_cnn_thr': cnn_thr,
                'cnn_lowest': cnn_lowest
        },
        'temporal': {
                'p': p,
                'bas_nonneg': bas_nonneg
        }
    }
    parameters = cnmf_params.CNMFParams(params_dict=parameter_dict)
    cnmf_model = cnmf.CNMF(n_processes=n_processes, dview=cluster, params=parameters)
    return  cnmf_model


def check_params(correlation_image, cnmf_model):
    print("what to look for: ")
    print("- Is the patch width at least three times the width of a neuron?")
    print("- For `K`: how many neurons are in each patch? Remember you want an upper bound, not an average.")
    print("- Do individual neurons fit in the overlap region (`stride`)?")
    print("- When in interactive mode, you can zoom and inspect the average width of each neuron in pixels. Is `gSig` about half that? ")
    
    # plot the patches
    nb_view_quilt(correlation_image, 
                      cnmf_model.params.patch['rf'], 
                      cnmf_model.params.patch['stride'])
