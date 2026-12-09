"""Evaluate a fixed layout on manually labeled, held-out images."""
import argparse
import json
from pathlib import Path

from parking import analyze, decode_image, occupancy_metrics


def evaluate(folder, layout, manifest, confidence=0.25):
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("Provide a nonempty mapping from image filenames to labels.")
    expected, predicted = [], []
    for filename, labels in manifest.items():
        if Path(filename).name != filename:
            raise ValueError("Use plain image filenames in the manifest.")
        if (not isinstance(labels, list) or len(labels) != len(layout)
                or any(label not in ("Occupied", "Available") for label in labels)):
            raise ValueError(f"{filename} needs one Occupied or Available label per bay.")
        image = decode_image((Path(folder) / filename).read_bytes())
        _, rows = analyze(image, layout, confidence)
        expected.extend(labels)
        predicted.extend(row["status"] for row in rows)
    return {"test_images": len(manifest), **occupancy_metrics(expected, predicted)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("layout", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    print(json.dumps(evaluate(
        args.images, json.loads(args.layout.read_text(encoding="utf-8-sig")),
        json.loads(args.labels.read_text(encoding="utf-8-sig")), args.confidence
    ), indent=2))
