
from utils import prep, source_extraction

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.patches import Rectangle
from matplotlib.widgets import Slider
from matplotlib.patches import Circle
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

for k in ('keymap.back', 'keymap.forward'):      # free the arrow keys
    plt.rcParams[k] = []

def component_window(est, images, fr=None, frac=0.2, margin=30, interval=100, components=None):
    """Open an interactive window to inspect CNMF components, one at a time.

    The window has three panels: a cropped video around the selected component
    (with a red box around its footprint), its denoised calcium trace C (over the
    raw trace C + YrA, in gray), and its deconvolved signal S. A red cursor in
    both trace panels follows the current video frame.

    Controls:
        Right / left arrow: next / previous frame (or drag the slider).
        Up / down arrow:    next / previous component.
        Space:              play / pause the video.

    Args:
        est (Estimates): ``model.estimates`` of a fitted CNMF model. Needs
            ``A``, ``C``, ``YrA``, ``S`` and ``dims``. ``S`` is only available if
            the model was fitted with p >= 1.
        images (np.ndarray): Movie of shape (T, height, width), as returned by
            load_data. Must be the same movie the model was fitted on.
        fr (float, optional): Frame rate, in frames per second. If given, the
            time axis is in seconds, otherwise in frames.
        frac (float): Fraction of the footprint's maximum above which a pixel
            counts as part of the component. It defines the red box.
        margin (int): Pixels of context shown around the box on each side.
        interval (int): Milliseconds between frames during playback.
        components (sequence of int, optional): Original component indices to
            browse, e.g. ``est.idx_components_bad`` to inspect rejected
            components. Default: the accepted components (``est.idx_components``).
            These are indices into the model's components, not positions in a
            list, and they must belong to the model that ``est`` comes from
            (after a refit, the numbering changes).

    Returns:
        matplotlib.figure.Figure: The figure. Keep a reference to it, otherwise
        the window and its playback timer can be garbage collected.

    Notes:
        - The crop of the movie for the current component is copied into memory,
          so switching components takes a moment on long movies.
        - Needs an interactive backend (Qt here, installed with ``pip install
          pyqt5``). The ``matplotlib.use('Qt5Agg')`` call at the top is skipped
          silently if it fails, and the window may not appear.
        - Raises ``IndexError`` if a component index does not exist in ``est.A``.
    """
    dims, T = est.dims, images.shape[0]
    t = np.arange(T) / fr if fr else np.arange(T)
    # comps = [int(c) for c in est.idx_components]
    comps = [int(c) for c in (
        components if components is not None else est.idx_components
    )]
    st = {'k': 0, 'clip': None, 'playing': False}

    fig = plt.figure(figsize=(12, 6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 2], bottom=0.15)
    axv = fig.add_subplot(gs[:, 0]); axv.axis('off')
    axc = fig.add_subplot(gs[0, 1]); axc.set_ylabel('C')
    axs = fig.add_subplot(gs[1, 1], sharex=axc); axs.set_ylabel('S')
    axs.set_xlabel('time (s)' if fr else 'frame')

    im = axv.imshow(np.zeros((2, 2)), cmap='gray')
    rect = Rectangle((0, 0), 1, 1, fill=False, ec='r', lw=1.5); axv.add_patch(rect)
    raw_l, = axc.plot([], [], color='gray', lw=0.6, alpha=0.6)
    c_l, = axc.plot([], [], color='C0')
    s_l, = axs.plot([], [], color='k', lw=0.8)
    cur_c = axc.axvline(0, color='r'); cur_s = axs.axvline(0, color='r')

    slider = Slider(fig.add_axes([0.2, 0.04, 0.6, 0.03]), 'frame', 0, T - 1,
                    valinit=0, valstep=1)

    def load(k):
        i = comps[k]
        a = est.A[:, i].toarray().ravel().reshape(dims, order='F')
        ys, xs = np.where(a > frac * a.max())
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        cy0, cy1 = max(y0 - margin, 0), min(y1 + margin + 1, dims[0])
        cx0, cx1 = max(x0 - margin, 0), min(x1 + margin + 1, dims[1])
        clip = np.asarray(images[:, cy0:cy1, cx0:cx1])
        st['clip'] = clip
        h, w = clip.shape[1:]
        im.set_data(clip[int(slider.val)])
        im.set_extent((-0.5, w - 0.5, h - 0.5, -0.5))
        im.set_clim(*np.percentile(clip, [1, 99.5]))
        axv.set_xlim(-0.5, w - 0.5); axv.set_ylim(h - 0.5, -0.5)
        rect.set_xy((x0 - cx0 - 0.5, y0 - cy0 - 0.5))
        rect.set_width(x1 - x0 + 1); rect.set_height(y1 - y0 + 1)
        raw_l.set_data(t, est.C[i] + est.YrA[i])
        c_l.set_data(t, est.C[i]); s_l.set_data(t, est.S[i])
        for ax in (axc, axs):
            ax.relim(); ax.autoscale_view()
        axv.set_title(f'component {i}  ({k + 1}/{len(comps)})')
        fig.canvas.draw_idle()

    def set_frame(val):
        f = int(val)
        im.set_data(st['clip'][f])
        cur_c.set_xdata([t[f], t[f]]); cur_s.set_xdata([t[f], t[f]])
        fig.canvas.draw_idle()

    def step():
        if st['playing']:
            slider.set_val((int(slider.val) + 1) % T)

    timer = fig.canvas.new_timer(interval=interval)
    timer.add_callback(step); timer.start()
    st['timer'] = timer                      # keep a reference

    def on_key(e):
        if e.key == 'right':   slider.set_val(min(int(slider.val) + 1, T - 1))
        elif e.key == 'left':  slider.set_val(max(int(slider.val) - 1, 0))
        elif e.key == 'up':    st['k'] = (st['k'] + 1) % len(comps); load(st['k'])
        elif e.key == 'down':  st['k'] = (st['k'] - 1) % len(comps); load(st['k'])
        elif e.key == ' ':     st['playing'] = not st['playing']

    slider.on_changed(set_frame)
    fig.canvas.mpl_connect('key_press_event', on_key)
    load(0); set_frame(0)
    plt.show()
    return fig



for key in ('keymap.back', 'keymap.forward'):
    plt.rcParams[key] = []

def show_candidates(corr_img, rois):
    """Correlation image with numbered candidate ROIs."""
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(corr_img, cmap='gray')
    for n, (y, x) in enumerate(rois):
        ax.plot(x, y, 'r+')
        ax.text(x + 3, y - 3, str(n), color='yellow', fontsize=8)
    ax.axis('off'); plt.show()

def roi_window(images, y, x, r, fr, margin=40, k=5, interval=100):
    T, H, W = images.shape
    t = np.arange(T) / fr
    trace = prep.roi_trace(images, y, x, r, fr)

    # peaks: same rule as taus_from_trace
    d = np.diff(trace)
    sigma = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    peaks, _ = prep.find_peaks(uniform_filter1d(trace, 3), prominence=k * sigma)

    y0, y1 = max(y - r - margin, 0), min(y + r + margin + 1, H)
    x0, x1 = max(x - r - margin, 0), min(x + r + margin + 1, W)
    clip = np.asarray(images[:, y0:y1, x0:x1])
    st = {'playing': False}

    fig = plt.figure(figsize=(12, 5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 2], bottom=0.18)
    axv = fig.add_subplot(gs[0]); axt = fig.add_subplot(gs[1])
    im = axv.imshow(clip[0], cmap='gray', vmin=np.percentile(clip, 1),
                    vmax=np.percentile(clip, 99.5))
    axv.add_patch(Circle((x - x0, y - y0), r, fill=False, ec='r', lw=1.5))
    axv.axis('off'); axv.set_title(f'ROI at (y={y}, x={x}), r={r}px')
    axt.plot(t, trace, color='C0', lw=0.8)
    axt.plot(t[peaks], trace[peaks], 'r.', label=f'{len(peaks)} peaks')
    axt.set_xlabel('time (s)'); axt.set_ylabel('ROI mean (baseline removed)')
    axt.legend(loc='upper right')
    cur = axt.axvline(0, color='r')

    slider = Slider(fig.add_axes([0.2, 0.05, 0.6, 0.03]), 'frame', 0, T - 1,
                    valinit=0, valstep=1)
    def set_frame(v):
        f = int(v); im.set_data(clip[f]); cur.set_xdata([t[f], t[f]])
        fig.canvas.draw_idle()
    slider.on_changed(set_frame)

    def step():
        if st['playing']:
            slider.set_val((int(slider.val) + 1) % T)
    timer = fig.canvas.new_timer(interval=interval)
    timer.add_callback(step); timer.start(); st['timer'] = timer

    def on_key(e):
        if e.key == 'right': slider.set_val(min(int(slider.val) + 1, T - 1))
        elif e.key == 'left': slider.set_val(max(int(slider.val) - 1, 0))
        elif e.key == ' ': st['playing'] = not st['playing']
        elif e.key == 'p' and len(peaks):           # jump to the next peak
            nxt = peaks[peaks > slider.val]
            slider.set_val(int(nxt[0]) if len(nxt) else int(peaks[0]))
    fig.canvas.mpl_connect('key_press_event', on_key)
    plt.show()
    return fig

def plot_traces(est, i):
    n = est.idx_components[i]
    fig, ax = plt.subplots(1, 2, figsize=(15,3))
    ax[0].plot(est.C[n] + est.YrA[n], label="Raw trace (noisy)", color="#76BED0")
    ax[0].plot(est.C[n], label="Denoised Calcium Trace", color="#173753")
    ax[0].legend()
    ax[1].plot(est.S[n], label="Spike-like signal from deconvolution", color="#E7A977")
    ax[1].legend()
    fig.suptitle(f"neuron {i} (component {n})")
    plt.show()

def stacked(ax, X, amplitude=0.8, lw=0.5):
    """Plot each row of X as a trace, offset vertically and scaled to its own maximum."""
    for k, trace in enumerate(X):
        m = np.max(np.abs(trace))
        ax.plot(k + (trace / m if m > 0 else trace) * amplitude, linewidth=lw)

def plot_C_and_S(est, n=None, step=10):
    idx = est.idx_components[:n]                   # n=None keeps all accepted neurons
    fig, axes = plt.subplots(1, 2, figsize=(14, 10), sharex=True, sharey=True)
    for ax, X, title in zip(axes, (est.C[idx], est.S[idx]), ("C component", "S component")):
        stacked(ax, X)
        ax.set_title(title); ax.set_xlabel("Frame")
    axes[0].set_ylabel("Neuron (position among accepted)")
    axes[0].set_yticks(np.arange(0, len(idx), step))
    axes[0].set_ylim(-1, len(idx))
    plt.tight_layout(); plt.show()