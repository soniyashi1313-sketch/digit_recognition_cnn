"""Optional: metrics pehle se bana lo taaki app pehli baar fast khule.
Run (project root se):  python evaluation/generate_metrics.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import model_utils as mu  # noqa: E402

path = mu.find_model_path()
if path is None:
    sys.exit("model/ folder me .keras ya .h5 file nahi mili. Pehle train_model.py chalao.")
model = mu.load_cnn_model(path)
m = mu.load_or_compute_metrics(model, path)
print(f"Model: {path.name} | Test accuracy: {m['accuracy'] * 100:.2f}%")
