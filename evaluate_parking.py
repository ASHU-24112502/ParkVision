"""Measure checkpoint errors through ParkVision's multipart upload endpoint."""
import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from app import app
from prepare_parking import PARKING_SCENES, read_boxes


def match_bays(truth, layout, threshold=0.5):
    if not truth or not layout:
        return []
    expected = np.asarray([[x - w / 2, y - h / 2, x + w / 2, y + h / 2]
                           for _, x, y, w, h in truth])
    polygons = np.asarray(layout)
    detected = np.concatenate((polygons.min(axis=1), polygons.max(axis=1)), axis=1)
    intersection = np.maximum(
        0, np.minimum(expected[:, None, 2:], detected[:, 2:])
        - np.maximum(expected[:, None, :2], detected[:, :2]),
    ).prod(axis=2)
    union = ((expected[:, 2:] - expected[:, :2]).prod(axis=1)[:, None]
             + (detected[:, 2:] - detected[:, :2]).prod(axis=1) - intersection)
    iou = intersection / union
    # Maximize the number of valid matches before optimizing their IoU.
    valid = iou >= threshold
    rows, cols = linear_sum_assignment(valid * (1 + iou / (min(iou.shape) + 1)), maximize=True)
    return [(row, col) for row, col in zip(rows, cols) if valid[row, col]]


def measure(truth, result, scene):
    stats = Counter(images=1)
    if scene not in PARKING_SCENES:
        stats["nonparking_images"] = 1
        stats["nonparking_with_candidates"] = int(result["bay_candidates"] > 0)
        stats["nonparking_with_counts"] = int(result["total"] is not None)
        return stats
    matches = match_bays(truth, result["layout"])
    stats["labeled_bays"] = len(truth)
    stats["occupied_bays"] = sum(box[0] == 2 for box in truth)
    stats["missed_bays"] = len(truth) - len(matches)
    stats["extra_bays"] = len(result["spaces"]) - len(matches)
    stats["occupied_marked_available"] = sum(
        truth[row][0] == 2 and result["spaces"][col]["status"] == "Available"
        for row, col in matches
    )
    stats["occupied_marked_uncertain"] = sum(
        truth[row][0] == 2 and result["spaces"][col]["status"] == "Uncertain"
        for row, col in matches
    )
    stats["missed_occupied_bays"] = stats["occupied_bays"] - sum(truth[row][0] == 2 for row, _ in matches)
    return stats


def summarize(stats):
    rates = {}
    for numerator, denominator in [
        ("occupied_marked_available", "occupied_bays"),
        ("missed_bays", "labeled_bays"),
        ("nonparking_with_candidates", "nonparking_images"),
        ("nonparking_with_counts", "nonparking_images"),
    ]:
        rates[numerator + "_rate"] = stats[numerator] / stats[denominator] if stats[denominator] else None
    return dict(stats) | rates


def evaluate(root, weights, split, confidence):
    weights = weights.resolve(strict=True)
    os.environ["PARKVISION_MODEL"] = str(weights)
    records = json.loads((root / "index.json").read_text(encoding="utf-8"))
    totals = Counter()
    scenes = defaultdict(Counter)
    with app.test_client() as client:
        for item in records:
            if item["split"] != split:
                continue
            image = root / item["image"]
            with image.open("rb") as photo:
                response = client.post("/api/analyze", data={
                    "image": (photo, image.name), "confidence": str(confidence),
                })
            result = response.get_json()
            if response.status_code != 200 or result.get("method") != "model":
                raise RuntimeError(f"{image}: HTTP {response.status_code}: {result.get('error')}")
            truth = [box for box in read_boxes(root / item["labels"]) if box[0] != 0]
            stats = measure(truth, result, item["scene"])
            totals.update(stats)
            scenes[item["scene"]].update(stats)
    if not totals["images"]:
        raise ValueError(f"No images in {split}.")
    return dict(checkpoint=str(weights), split=split, confidence=confidence, match_iou=0.5,
                overall=summarize(totals), by_scene={key: summarize(value) for key, value in scenes.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Prepared dataset directory")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.dataset, args.checkpoint, args.split, args.confidence), indent=2))
