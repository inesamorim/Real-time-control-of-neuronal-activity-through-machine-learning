import threading
import time
from pathlib import Path

import numpy as np
import torch

from cascade2p import cascade


class TwoSpeedClosedLoopEngine:
    """Deadline-driven streaming inference using a pretrained CASCADE model."""

    def __init__(
        self,
        initial_A,
        model_dir,
        model_name,
        noise_level,
        fr_hz=25.0,
        deadline_ms=35.0,
        window_len=64,
        peak_thr_k=0.2,
        device="cpu",
        download_model_if_missing=True,
    ):
        """
        Args:
            initial_A: Spatial footprints, shaped ``(pixels, neurons)``.
            model_dir: Parent directory containing the pretrained models.
            model_name: CASCADE model folder name.
            noise_level: Measured CASCADE noise level used to select the
                closest pretrained noise-level ensemble.
            fr_hz: Acquisition frame rate.
            deadline_ms: Maximum fast-path processing time per frame.
            window_len: Input history length; must match the model.
            peak_thr_k: Spike threshold as a multiple of calibrated noise.
            device: PyTorch device for inference.
            download_model_if_missing: Download the model if its config is absent.
        """
        if fr_hz <= 0:
            raise ValueError("fr_hz must be positive")

        self.fr_hz = fr_hz
        self.frame_budget_ms = 1000.0 / fr_hz
        self.deadline_ms = deadline_ms
        self.window_len = window_len
        self.device = torch.device(device)
        self.peak_thr_k = peak_thr_k

        self.active_A = initial_A
        self.K = initial_A.shape[1]

        self.model_dir = Path(model_dir)
        self.model_name = model_name
        model_path = self.model_dir / model_name
        config_path = model_path / "config.yaml"
        if not config_path.is_file():
            if not download_model_if_missing:
                raise FileNotFoundError(f"CASCADE model config not found: {config_path}")
            cascade.download_model(
                model_name,
                model_folder=str(self.model_dir),
                verbose=1,
            )
        if not config_path.is_file():
            raise FileNotFoundError(
                f"CASCADE model download completed without creating {config_path}"
            )

        self.model_config = cascade.config.read_config(str(config_path))
        self.model_paths = cascade.get_model_paths(str(model_path))
        self.noise_levels = np.asarray(self.model_config["noise_levels"], dtype=float)
        if not np.isfinite(noise_level):
            raise ValueError("noise_level must be finite")
        self.noise_level = float(noise_level)
        self.model_noise_level = int(
            self.noise_levels[np.argmin(np.abs(self.noise_levels - self.noise_level))]
        )
        self.model = self._load_noise_model(self.model_noise_level)

        self.dff_buffer = np.zeros((self.K, self.window_len), dtype=np.float32)
        self.sigmas = np.ones(self.K, dtype=np.float32)
        self.is_calibrated = False

        self.refr_frames = max(1, int(0.08 * fr_hz))
        self.refr_counters = np.zeros(self.K, dtype=int)
        self.prev_rates = np.zeros(self.K, dtype=np.float32)

        self.frame_lock = threading.Lock()
        self.latest_frame = None
        self.latest_frame_idx = -1
        self.new_frame_event = threading.Event()
        self.stop_requested = False

        self.latencies_fast_ms = []
        self.dropped_frames = 0
        self.processed_frames = 0
        self.spikes_emitted = []

    def _load_noise_model(self, noise_level):
        weight_paths = self.model_paths.get(noise_level)
        if not weight_paths:
            raise FileNotFoundError(
                f"No model weights found for noise level {noise_level} "
                f"in {self.model_dir / self.model_name}"
            )

        weight_path = weight_paths[0]
        model = cascade.utils.define_model(
            filter_sizes=self.model_config["filter_sizes"],
            filter_numbers=self.model_config["filter_numbers"],
            dense_expansion=self.model_config["dense_expansion"],
            windowsize=self.model_config["windowsize"],
            loss_function=self.model_config["loss_function"],
            optimizer=self.model_config["optimizer"],
        )
        model.load_state_dict(torch.load(weight_path, map_location=self.device))
        print(f"Loaded one model for noise level {noise_level}: {weight_path}")
        return model.to(self.device).eval()

    def calibrate(self, warmup_dff_matrix):
        """Calibrate per-neuron detection thresholds from warmup traces."""
        warmup = np.asarray(warmup_dff_matrix, dtype=np.float32)
        if warmup.ndim != 2 or warmup.shape[0] != self.K:
            raise ValueError(
                f"warmup_dff_matrix must have shape ({self.K}, timepoints)"
            )
        if warmup.shape[1] < 2:
            raise ValueError("warmup_dff_matrix must contain at least two frames")

        self.sigmas = np.maximum(np.std(warmup, axis=1), 1e-4)
        self.is_calibrated = True

    def on_camera_frame_received(self, frame_2d, frame_idx):
        """Store the newest frame without blocking the camera callback."""
        with self.frame_lock:
            self.latest_frame = frame_2d
            self.latest_frame_idx = frame_idx
            self.new_frame_event.set()

    def _infer_current_rates(self):
        if not self.is_calibrated:
            raise RuntimeError("Call calibrate() before starting fast_path_loop().")

        # CascadeTorch models expect (batch, time, channels).
        inputs = torch.from_numpy(self.dff_buffer).unsqueeze(-1).to(
            self.device, dtype=torch.float32
        )
        with torch.no_grad():
            prediction = self.model(inputs)
            current_rates = prediction.reshape(self.K, -1)[:, -1].cpu().numpy()
        return np.maximum(current_rates, 0.0)

    def fast_path_loop(self):
        """Process incoming frames, dropping stale frames when deadlines are missed."""
        if not self.is_calibrated:
            raise RuntimeError("Call calibrate() before starting fast_path_loop().")

        last_processed_idx = -1
        while not self.stop_requested:
            if not self.new_frame_event.wait(timeout=0.3) or self.stop_requested:
                continue
            self.new_frame_event.clear()

            with self.frame_lock:
                curr_frame = self.latest_frame
                curr_idx = self.latest_frame_idx
            if curr_frame is None or curr_idx <= last_processed_idx:
                continue

            frames_skipped = curr_idx - (last_processed_idx + 1)
            self.dropped_frames += max(0, frames_skipped)
            t_start = time.perf_counter()

            raw_f = self.active_A.T.dot(curr_frame.ravel())
            curr_dff = np.asarray(raw_f, dtype=np.float32).reshape(self.K)

            if frames_skipped > 0:
                fill_count = min(frames_skipped, self.window_len)
                self.dff_buffer[:, :-fill_count] = self.dff_buffer[:, fill_count:]
                self.dff_buffer[:, -fill_count:] = self.dff_buffer[:, -1:]

            self.dff_buffer[:, :-1] = self.dff_buffer[:, 1:]
            self.dff_buffer[:, -1] = curr_dff

            if (time.perf_counter() - t_start) * 1000.0 > self.deadline_ms:
                self.dropped_frames += 1
                last_processed_idx = curr_idx
                continue

            current_rates = self._infer_current_rates()
            for neuron, rate in enumerate(current_rates):
                threshold = self.peak_thr_k * self.sigmas[neuron]
                if (
                    rate > threshold
                    and self.prev_rates[neuron] > rate
                    and self.refr_counters[neuron] == 0
                ):
                    self.spikes_emitted.append((curr_idx, neuron))
                    self.refr_counters[neuron] = self.refr_frames
                elif self.refr_counters[neuron] > 0:
                    self.refr_counters[neuron] -= 1

            self.prev_rates[:] = current_rates
            self.latencies_fast_ms.append(
                (time.perf_counter() - t_start) * 1000.0
            )
            self.processed_frames += 1
            last_processed_idx = curr_idx

    def slow_path_refinement_task(self, batch_movie_buffer):
        """Placeholder for asynchronous spatial/background-model refinement."""
        time.sleep(0.200)
        self.active_A = self.active_A.copy()
