"""Build a YOLO dataset from a curated image and annotation manifest."""
import argparse
import hashlib
import json
import math
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image

CLASSES = ["car", "space-empty", "space-occupied"]
SPLITS = ("train", "val", "test")
SCENES = {"parking", "overhead-parking", "road", "close-up", "background"}
PARKING_SCENES = {"parking", "overhead-parking"}


def read_boxes(path):
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            category, *coords = line.split()
            category = int(category)
            x, y, w, h = map(float, coords)
            if (category not in range(len(CLASSES)) or not all(map(math.isfinite, (x, y, w, h)))
                    or min(w, h) <= 0 or min(x - w / 2, y - h / 2) < -1e-6
                    or max(x + w / 2, y + h / 2) > 1 + 1e-6):
                raise ValueError
        except ValueError as error:
            raise ValueError(f"{path}: invalid YOLO row {line!r}") from error
        boxes.append((category, x, y, w, h))
    return boxes


def prepare(manifest, output):
    source = json.loads(manifest.read_text(encoding="utf-8"))
    groups = source["groups"]
    examples = Path(__file__).resolve().with_name("examples")
    reserved = {name.casefold() for file in examples.glob("*/labels.json")
                for name in json.loads(file.read_text(encoding="utf-8"))}
    records, seen = [], set()
    class_counts = {split: Counter() for split in SPLITS}
    scene_counts = {split: Counter() for split in SPLITS}
    road_car_frames = Counter()
    for item in source["images"]:
        group, scene = item["group"], item["scene"]
        split = groups[group]
        if split not in SPLITS or scene not in SCENES or not group.strip():
            raise ValueError(f"Invalid group, split, or scene: {item}")
        image = (manifest.parent / item["image"]).resolve()
        labels = (manifest.parent / item["labels"]).resolve()
        if (image.name.casefold() in reserved or image.is_relative_to(examples)
                or labels.is_relative_to(examples)):
            raise ValueError(f"Reference material is reserved for independent checks: {image}")
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            raise ValueError(f"Unsupported training image format: {image}")
        with Image.open(image) as pixels:
            pixels.load()
            if min(pixels.size) < 10 or pixels.getexif().get(274, 1) != 1:
                raise ValueError(f"Image must be at least 10 px per side and orientation-normalized: {image}")
            digest = hashlib.sha256(pixels.convert("RGB").tobytes() + str(pixels.size).encode()).hexdigest()
        if digest in seen:
            raise ValueError(f"Duplicate decoded image: {image}")
        seen.add(digest)
        boxes = read_boxes(labels)
        classes = {box[0] for box in boxes}
        if bool(classes & {1, 2}) != (scene in PARKING_SCENES):
            raise ValueError(f"Bay labels must match the reviewed scene type: {image}")
        if scene == "background" and boxes:
            raise ValueError(f"Background scene has object labels: {image}")
        if scene == "road" and 0 in classes:
            road_car_frames[split] += 1
        class_counts[split].update(box[0] for box in boxes)
        scene_counts[split][scene] += 1
        records.append((image, labels, group, split, scene, digest))

    for split in SPLITS:
        if (set(class_counts[split]) != {0, 1, 2} or not road_car_frames[split]
                or not scene_counts[split]["overhead-parking"] or not scene_counts[split]["close-up"]):
            raise ValueError(f"{split} needs all three classes, overhead parking, roads with cars and close-ups.")

    output.mkdir(parents=True, exist_ok=False)
    index = []
    for image, labels, group, split, scene, digest in records:
        destination = output / "images" / split / (digest + image.suffix.lower())
        label_destination = output / "labels" / split / (digest + ".txt")
        destination.parent.mkdir(parents=True, exist_ok=True)
        label_destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image, destination)
        shutil.copyfile(labels, label_destination)
        index.append(dict(image=destination.relative_to(output).as_posix(),
                          labels=label_destination.relative_to(output).as_posix(),
                          group=group, split=split, scene=scene))
    (output / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    # Omit path so Ultralytics resolves the split directories beside the YAML.
    yaml = "".join(f"{split}: images/{split}\n" for split in SPLITS)
    (output / "data.yaml").write_text(yaml + f"names: {json.dumps(CLASSES)}\n", encoding="utf-8")
    print(json.dumps({"scenes": scene_counts, "boxes_by_class_id": class_counts}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    prepare(args.manifest, args.output)
