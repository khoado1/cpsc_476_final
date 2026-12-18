from pathlib import Path
import shutil
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Training device: {device}")

    model = YOLO("yolo26n.pt")

    model.train(
        data="coco8.yaml",
        epochs=10,
        imgsz=640,
        batch=4,
        workers=0,
        device=device,
        project=str(ROOT / "runs"),
        name="train"
    )

    shutil.copy2(model.trainer.best, ROOT / "best.pt")
    print("Training complete. Saved best.pt")