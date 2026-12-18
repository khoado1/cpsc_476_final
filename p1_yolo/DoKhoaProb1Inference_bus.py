from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    model = YOLO(str(ROOT / "best.pt"))

    results = model.predict(
        source=str(ROOT / "bus.jpg"),
        device=device,
        conf=0.25
    )

    results[0].save(filename=str(ROOT / "bus_detected.jpg"))

    print("Inference complete.")