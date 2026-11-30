import os
import sys
from pathlib import Path
import time

# Prevent CPU thread oversubscription if training on CPU
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

cascade_dir = Path(r"C:\Users\User\Desktop\Tese\Real-time-control-of-neuronal-activity-through-machine-learning\CascadeTorch").resolve()
sys.path.insert(0, str(cascade_dir))

from cascade2p import cascade

models_dir = cascade_dir / "Pretrained_models"
ground_truth_dir = cascade_dir / "Ground_truth"  # Folder containing DS30, DS31, DS32
model_name = "GCaMP8_20Hz_1frame_lookahead"

if __name__ == "__main__":
    t0 = time.time()
    print(f"Starting training for {model_name}...")
    cascade.train_model(
        model_name=model_name,
        model_folder=str(models_dir),
        ground_truth_folder=str(ground_truth_dir),
    )
    print(f"Training completed in {(time.time() - t0) / 3600:.2f} hours.")