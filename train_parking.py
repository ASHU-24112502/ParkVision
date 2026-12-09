"""Fine-tune a parking detector and report its scores on a separate test split."""
import argparse
from pathlib import Path

from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset

from parking import DEFAULT_PARKING_WEIGHTS
from prepare_parking import CLASSES


def train(data, epochs, device, imgsz, batch, workers, smoke):
    dataset = check_det_dataset(str(data.resolve()), autodownload=False)
    if list(dataset["names"].values()) != CLASSES:
        raise ValueError("Label IDs must be 0 car, 1 space-empty and 2 space-occupied.")
    if not dataset.get("test"):
        raise ValueError("Provide a held-out test split in the dataset YAML.")
    model = YOLO(str(Path(__file__).with_name("yolo11s.pt")))
    settings = dict(data=str(data.resolve()), imgsz=imgsz, device=device, workers=workers, batch=batch)
    model.train(**settings, epochs=1 if smoke else epochs, patience=15, amp=not smoke,
                project=str(Path(__file__).with_name("runs")), name="parking-smoke" if smoke else "parking")
    best = Path(model.trainer.best)
    if smoke:
        print(f"Smoke checkpoint for pipeline checks only: {best}")
        return
    trained = YOLO(str(best))
    metrics = trained.val(**settings, split="test")
    for key, value in metrics.results_dict.items():
        print(f"{key}: {value:.4f}")
    print(f"Tested checkpoint: {best}")
    print("Run evaluate_parking.py with this checkpoint to verify upload behavior before deployment.")
    print(f"To enable the evaluated checkpoint, copy it to {DEFAULT_PARKING_WEIGHTS} and restart ParkVision.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="YOLO detection dataset YAML")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--device", default=None, help="Use '0' for the first GPU or 'cpu'.")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="Train for one epoch and skip held-out scoring.")
    args = parser.parse_args()
    if min(args.epochs, args.imgsz, args.batch) < 1 or args.workers < 0:
        parser.error("Epochs, image size and batch must be positive, and workers cannot be negative.")
    train(args.data, args.epochs, args.device, args.imgsz, args.batch, args.workers, args.smoke)

