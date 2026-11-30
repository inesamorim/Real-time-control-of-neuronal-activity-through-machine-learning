"""Construction of synthetic fluorescence traces (1D).

Simulates what a calcium indicator and a camera do to a spike train:

    spikes (fine grid, DT_MS) -> convolution with the indicator kernel
    -> fluorescence -> averaging inside each camera frame -> added noise

The default kernel parameters describe jGCaMP8f (see the project notebook,
section 8). Everything that needs a time in ms goes through ``DT_MS``.

Typical use:
    >>> rng = np.random.default_rng(0)
    >>> h, tau_r = make_kernel(tau_d_ms=80, t_peak_ms=25)
    >>> trace, true_frames = make_case(1.0, 300, 20, snr=5, h=h, rng=rng)
"""
import numpy as np
from scipy.optimize import brentq

DT_MS = 1.0  # time step of the fine simulation grid, in ms


# ============================== Indicator kernel ==============================

def make_kernel(tau_d_ms, t_peak_ms, length_ms=1000):
    """Build the transient evoked by one spike, as a bi-exponential kernel.

    The kernel is h(t) = exp(-t / tau_d) - exp(-t / tau_r), normalized to a
    peak of 1. The rise constant tau_r is not an input: it is solved
    numerically so that the peak falls at ``t_peak_ms``.

    Args:
        tau_d_ms (float): Decay time constant, in ms.
        t_peak_ms (float): Time from the spike to the peak, in ms. Must be
            shorter than ``tau_d_ms``.
        length_ms (float): Length of the kernel, in ms. It should be long
            enough for the tail to fade.

    Returns:
        tuple: ``(h, tau_r)``, where ``h`` is the kernel sampled every
        ``DT_MS`` and ``tau_r`` is the rise constant that was found, in ms.

    Raises:
        ValueError: If no ``tau_r`` gives that peak time (raised by ``brentq``).

    Notes:
        - The half-decay of this kernel is not ``tau_d * ln 2``, because the
          rise shifts it. Measure it with ``kernel_properties`` and adjust
          ``tau_d_ms`` until it matches the indicator's value.
    """
    f = lambda tr: (tr * tau_d_ms / (tau_d_ms - tr) * np.log(tau_d_ms / tr)) - t_peak_ms
    tau_r = brentq(f, 0.1, tau_d_ms-0.1) #find the root of function f in the interval [0.1, tau_v_ms - 0.1]
    t = np.arange(0, length_ms, DT_MS) #create the time axis
    h = np.exp(-t / tau_d_ms) - np.exp(-t / tau_r) #kernel that produces the curve: starts at zero, rises, peaks and decays
    #normalization so that max (peak) is at 1:
    return h / h.max(), tau_r


def kernel_properties(h):
    """Time to peak, half-rise and half-decay of a kernel, in ms."""
    pk = int(np.argmax(h))
    half_rise = np.argmax(h >= 0.5) * DT_MS
    half_decay = (pk + np.argmax(h[pk:] <= 0.5)) * DT_MS - pk * DT_MS
    return pk * DT_MS, half_rise, half_decay


# ================================ Simulation ==================================

def samples_per_frame(fr_hz):
    """Number of fine-grid samples that make up one camera frame.

    Args:
        fr_hz (float): Frame rate, in Hz.

    Returns:
        int: ``(1000 / fr_hz) / DT_MS``, rounded. This is 50 at 20 Hz and 100
        at 10 Hz when ``DT_MS`` is 1.

    Notes:
        - Frame rates whose period is not a whole number of samples (e.g.
          15 Hz) are rounded, which introduces a small timing error.
    """
    return int(round((1000 / fr_hz) / DT_MS))  # 50 at 20 Hz, 100 at 10 Hz (DT_MS = 1)

def make_spike_train(rate_hz, duration_s, rng, start_frame=0, fr_hz=None):
    """Poisson spike train on the fine grid (binary array, 1 = spike).

    Args:
        rate_hz (float): Mean firing rate, in Hz.
        duration_s (float): Duration, in seconds.
        rng (np.random.Generator): Random number generator.
        start_frame (int): Camera frame before which the neuron is silent.
            Used by the movie generators to stagger when neurons become
            active. 0 (default) means active from the start.
        fr_hz (float, optional): Frame rate, in Hz. Only needed when
            ``start_frame > 0``, to convert frames to fine-grid samples.

    Returns:
        np.ndarray of bool: One entry per ``DT_MS``.
    """
    n = int(duration_s * 1000 / DT_MS)
    spikes = rng.random(n) < (rate_hz * DT_MS / 1000)
    if start_frame > 0:
        if fr_hz is None:
            raise ValueError('fr_hz is required when start_frame > 0')
        spikes[:start_frame * samples_per_frame(fr_hz)] = False
    return spikes

def make_trace(spikes, h, amplitude, f0, fr_hz, noise_sd, rng):

    """Turn a spike train into a noisy fluorescence trace sampled at frame rate.

    Steps: convolve the spikes with the kernel to get the calcium response,
    convert it to fluorescence (``f0 * (1 + amplitude * calcium)``), average
    the fine samples inside each frame, and add Gaussian noise.

    Args:
        spikes (np.ndarray of bool): Spike train on the fine grid, as returned
            by ``make_spike_train``.
        h (np.ndarray): Kernel with a peak of 1 and the same sampling
            (``DT_MS``), from ``make_kernel``.
        amplitude (float): Fractional increase of fluorescence (ΔF/F) produced
            by one isolated spike, before frame averaging.
        f0 (float): Baseline fluorescence, in intensity units.
        fr_hz (float): Frame rate, in Hz.
        noise_sd (float): Standard deviation of the Gaussian noise, in
            fluorescence units. It is added after frame averaging.
        rng (np.random.Generator): Random number generator.

    Returns:
        np.ndarray: Trace with one value per frame. Its length should be
        ``len(spikes) // samples_per_frame(fr_hz)``; the last partial frame
        is dropped.

    Notes:
        - Overlapping transients add linearly. There is no saturation, drift,
          bleaching or neuropil.
        - Averaging over the whole frame assumes the exposure equals the
          frame period.
        - A spike's peak value after frame averaging is smaller than
          ``f0 * amplitude``, so the effective SNR is lower than
          ``f0 * amplitude / noise_sd``.
    """
    calcium = np.convolve(spikes.astype(float), h)[:len(spikes)]
    fluo = f0 * (1 + amplitude * calcium)
    spf = samples_per_frame(fr_hz)
    n_frames = len(fluo) // spf
    fluo = fluo[:n_frames * spf].reshape(n_frames, spf).mean(axis=1)
    return fluo + rng.normal(0, noise_sd, n_frames) # add noise


def spike_frames(spikes, fr_hz):
    """Locate each spike in frames and in time.

    Args:
        spikes (np.ndarray of bool): Spike train on the fine grid.
        fr_hz (float): Frame rate, in Hz.

    Returns:
        tuple: ``(frames, times_ms)``. ``frames`` is the frame index of each
        spike (repeated if several spikes fall in the same frame, so use
        ``np.unique`` for the set of active frames), and ``times_ms`` is each
        spike's time in ms. Both have one entry per spike.

    Notes:
        - A spike in the last partial frame, which ``make_trace`` drops, gets
          a frame index beyond the end of the trace.
    """
    spf = samples_per_frame(fr_hz)
    idx = np.where(spikes)[0]
    frames = idx // spf
    return frames, idx * DT_MS


def make_case(rate_hz, dur_s, fr_hz, snr, h, rng, f0=1000, amplitude=0.1):
    """Simulate one neuron: a noisy trace and the frames where it spiked.

    The noise level is set from the SNR as ``f0 * amplitude / snr``.

    Args:
        rate_hz (float): Mean firing rate, in Hz (Poisson).
        dur_s (float): Duration, in seconds.
        fr_hz (float): Frame rate, in Hz.
        snr (float): Height of one isolated spike over the noise standard
            deviation, before frame averaging. After averaging the effective
            SNR is lower, so use it to compare conditions, not as an
            absolute value.
        h (np.ndarray): Kernel from ``make_kernel``.
        rng (np.random.Generator): Random number generator.
        f0 (float): Baseline fluorescence.
        amplitude (float): ΔF/F of one isolated spike.

    Returns:
        tuple: ``(trace, true_frames)``, where ``trace`` has one value per
        frame and ``true_frames`` holds the unique frame indices that contain
        at least one spike, restricted to frames inside the trace.
    """
    spikes = make_spike_train(rate_hz, dur_s, rng)
    noise_sd = f0 * amplitude / snr                       # SNR of a single spike, before frame averaging
    trace = make_trace(spikes, h, amplitude, f0, fr_hz, noise_sd, rng)
    frames, _ = spike_frames(spikes, fr_hz)
    return trace, np.unique(frames[frames < len(trace)])  # drop spikes in the trimmed last frame
