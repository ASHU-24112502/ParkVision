"""Shared image decoding, vehicle detection and parking-space assignment."""
import csv
import io
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, QhullError

MAX_PIXELS = 24_000_000
MODEL_LOCK = Lock()
VEHICLES = [2, 3, 5, 7]  # COCO: car, motorcycle, bus, truck
PARKING_CLASSES = {"car", "space-empty", "space-occupied"}
BAY_CLASSES = {"space-empty", "space-occupied"}
DEFAULT_PARKING_WEIGHTS = Path(__file__).with_name("parking.pt")
PRETRAINED_PARKING_WEIGHTS = Path(__file__).with_name("parking_lot.pt")
MIN_VACANCY_CONFIDENCE = 0.65
MIN_PARKING_BAYS = 2


def decode_image(data):
    with Image.open(io.BytesIO(data)) as source:
        if source.width * source.height > MAX_PIXELS:
            raise ValueError("Use an image with at most 24 megapixels.")
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        rgb.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
        return rgb


def normalize_layout(layout):
    if not isinstance(layout, list) or not 1 <= len(layout) <= 200:
        raise ValueError("Mark between 1 and 200 parking spaces.")
    spaces = []
    for index, corners in enumerate(layout, 1):
        points = np.asarray(corners, dtype=np.float32)
        if points.shape != (4, 2) or not np.isfinite(points).all():
            raise ValueError(f"Space {index} needs four valid corners.")
        if ((points < 0) | (points > 1)).any():
            raise ValueError(f"Space {index} extends outside the image.")
        try:
            convex = ConvexHull(points)
        except QhullError as error:
            raise ValueError(f"Space {index} needs four distinct outer corners.") from error
        hull = points[convex.vertices]
        if len(hull) != 4 or convex.volume < 0.00001:
            raise ValueError(f"Space {index} needs four distinct outer corners.")
        spaces.append(hull)
    return spaces


@lru_cache(maxsize=1)
def vehicle_model():
    from ultralytics import YOLO

    return YOLO(str(Path(__file__).with_name("yolo11s.pt")))


class ParkingNotRecognized(ValueError):
    """The image has insufficient evidence for automatic parking analysis."""


@lru_cache(maxsize=2)
def parking_model(weights):
    from ultralytics import YOLO

    if not Path(weights).is_file():
        raise FileNotFoundError(f"Parking model checkpoint is missing: {weights}")
    model = YOLO(weights)
    if model.task != "detect" or set(model.names.values()) not in (BAY_CLASSES, PARKING_CLASSES):
        raise ValueError("The parking model must detect space-empty and space-occupied, optionally with car.")
    return model


def automatic_model_weights():
    weights = os.getenv("PARKVISION_MODEL")
    if not weights and DEFAULT_PARKING_WEIGHTS.is_file():
        weights = str(DEFAULT_PARKING_WEIGHTS)
    bay_weights = os.getenv("PARKVISION_BAY_MODEL")
    if not weights and not bay_weights and PRETRAINED_PARKING_WEIGHTS.is_file():
        weights = str(PRETRAINED_PARKING_WEIGHTS)
    return weights, bay_weights


def analyze_automatically(image, confidence):
    weights, bay_weights = automatic_model_weights()
    if not weights:
        if not bay_weights:
            return annotate(image, [], [], detect_vehicles(image, confidence)), [], [], "vehicles", None
        layout = detect_layout(image)
        annotated, rows = analyze(image, layout, confidence)
        return annotated, rows, layout, "layout", None

    model = parking_model(weights)
    training_name = (model.ckpt or {}).get("train_args", {}).get("name", "")
    if training_name and training_name.startswith("parking-smoke"):
        return annotate(image, [], [], detect_vehicles(image, confidence)), [], [], "vehicles", None

    width, height = image.size
    with MODEL_LOCK:
        prediction = model.predict(image, imgsz=960, conf=min(confidence, 0.25), max_det=600, verbose=False)[0]
        boxes = prediction.boxes.data.cpu().numpy()
    bays, cars = [], []
    for x1, y1, x2, y2, score, category in boxes:
        label = prediction.names[int(category)]
        box = np.clip(np.array([x1, y1, x2, y2]) / [width, height, width, height], 0, 1)
        left, top, right, bottom = box
        if right <= left or bottom <= top:
            continue
        if label == "car":
            cars.append((box, float(score), label))
            continue
        polygon = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
        if polygon_area(polygon) >= 0.00001:
            bays.append((polygon, label, float(score)))

    # Check plausible vacancy claims against the independent vehicle detector.
    vehicle_evidence = cars
    if "car" not in prediction.names.values():
        cars = detect_vehicles(image, min(confidence, 0.25))
        vehicle_evidence = cars
    elif any(label == "space-empty" and score >= max(confidence, MIN_VACANCY_CONFIDENCE)
           for _, label, score in bays):
        vehicle_evidence = cars + detect_vehicles(image, min(confidence, 0.25))

    # Resolve conflicting vacancy predictions while retaining overlapping neighboring bays.
    spaces, labels, conflicts, blocked_vacancy = [], [], set(), set()
    for polygon, label, score in sorted(bays, key=lambda bay: -bay[2]):
        if score < confidence:
            continue
        box = (*polygon[0], *polygon[2])
        area = polygon_area(polygon)
        overlaps = [(box_overlap(polygon, vehicle), (vehicle[2] - vehicle[0]) * (vehicle[3] - vehicle[1]))
                    for vehicle, _, _ in vehicle_evidence]
        # A small region almost entirely inside a vehicle cannot establish a bay.
        if any(overlap >= 0.80 * area and area <= 0.50 * vehicle_area
               for overlap, vehicle_area in overlaps):
            continue
        for index, previous in enumerate(spaces):
            overlap = box_overlap(previous, box)
            if overlap / (area + polygon_area(previous) - overlap) >= 0.65:
                if label != labels[index][0]:
                    conflicts.add(index)
                break
        else:
            if any(overlap >= 0.25 * min(area, vehicle_area) for overlap, vehicle_area in overlaps):
                blocked_vacancy.add(len(spaces))
            spaces.append(polygon)
            labels.append((label, score))
    candidates = len(spaces)
    if not MIN_PARKING_BAYS <= candidates <= 200:
        visible_cars = [car for car in cars if car[1] >= confidence]
        return annotate(image, [], [], visible_cars), [], [], "model", candidates
    order = sorted(range(len(spaces)), key=lambda index: tuple(spaces[index][0, ::-1]))
    spaces = [spaces[index] for index in order]
    labels = [labels[index] for index in order]
    assignments = assign_spaces(spaces, cars)
    rows = []
    for index, ((label, score), match) in enumerate(zip(labels, assignments)):
        if match["status"] == "Occupied" or (label == "space-occupied" and order[index] not in conflicts):
            status = "Occupied"
        elif (label == "space-empty" and score >= MIN_VACANCY_CONFIDENCE
              and order[index] not in conflicts and order[index] not in blocked_vacancy):
            status = "Available"
        else:
            status = "Uncertain"
        rows.append({
            "space": f"P{index + 1:02d}",
            "status": status,
            "vehicle": match["vehicle"],
            "detection_confidence": (
                match["detection_confidence"] if match["status"] == "Occupied" else
                round(score, 3) if status != "Uncertain" else None
            ),
        })
    visible_cars = [car for car in cars if car[1] >= confidence]
    return annotate(image, spaces, rows, visible_cars), rows, [space.tolist() for space in spaces], "model", candidates


def detect_vehicles(image, confidence=0.25):
    with MODEL_LOCK:
        result = vehicle_model().predict(
            image, imgsz=1280, conf=confidence, classes=VEHICLES, agnostic_nms=True, verbose=False
        )[0]
        rows = result.boxes.data.cpu().numpy()
    width, height = image.size
    detections = []
    for x1, y1, x2, y2, score, category in rows:
        box = np.clip([x1 / width, y1 / height, x2 / width, y2 / height], 0, 1)
        if box[2] > box[0] and box[3] > box[1]:
            detections.append((box, float(score), result.names[int(category)]))
    return detections


@lru_cache(maxsize=1)
def bay_model(weights):
    from ultralytics import YOLO

    model = YOLO(weights)
    if model.task != "obb" or len(model.names) != 1:
        raise ValueError("PARKVISION_BAY_MODEL must be a single-class parking-bay OBB model.")
    return model


def marked_bay_candidates(image):
    """Find enclosed interiors between white or yellow painted lines."""
    import cv2

    hsv = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2HSV)
    white = cv2.inRange(hsv, (0, 0, 175), (179, 65, 255))
    yellow = cv2.inRange(hsv, (15, 80, 145), (42, 255, 255))
    mask = cv2.bitwise_or(white, yellow)
    size = max(3, round(min(image.size) * 0.006) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    scale = np.maximum(np.asarray(image.size) - 1, 1)
    candidates = []
    for contour, (_, _, _, parent) in zip(contours, hierarchy[0]):
        area = cv2.contourArea(contour)
        if parent < 0 or not 0.00015 <= area / np.prod(scale) <= 0.10:
            continue
        corners = cv2.approxPolyDP(contour, 0.03 * cv2.arcLength(contour, True), True)
        if len(corners) != 4 or not cv2.isContourConvex(corners):
            continue
        points = corners[:, 0, :]
        edges = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
        if edges.min() >= 6 and edges.max() <= 6 * edges.min():
            candidates.append(points / scale)
    return candidates


def detect_layout(image):
    weights = os.getenv("PARKVISION_BAY_MODEL")
    if weights:
        with MODEL_LOCK:
            result = bay_model(weights).predict(image, imgsz=960, conf=0.25, verbose=False)[0]
            candidates = result.obb.xyxyxyxyn.cpu().numpy().clip(0, 1)
    else:
        candidates = marked_bay_candidates(image)

    spaces = []
    for candidate in candidates:
        try:
            spaces.extend(normalize_layout([candidate]))
        except ValueError:
            continue
    if not spaces:
        raise ParkingNotRecognized("No parking area recognized. Try a photo with visible parking bays or load a saved layout.")
    if len(spaces) > 200:
        raise ValueError("More than 200 bay candidates found. Try cropping the image to the parking area.")
    spaces.sort(key=lambda space: (space[:, 1].mean(), space[:, 0].mean()))
    return [space.tolist() for space in spaces]


def polygon_area(points):
    if len(points) < 3:
        return 0.0
    x, y = np.asarray(points).T
    return abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1))) / 2


def box_overlap(polygon, box):
    """Clip a bay polygon to the four edges of an axis-aligned vehicle box."""
    points = list(polygon)
    for axis, boundary, direction in [(0, box[0], 1), (1, box[1], 1),
                                      (0, box[2], -1), (1, box[3], -1)]:
        if not points:
            break
        clipped = []
        previous = points[-1]
        for current in points:
            before = direction * (previous[axis] - boundary) >= 0
            inside = direction * (current[axis] - boundary) >= 0
            if before != inside:
                fraction = (boundary - previous[axis]) / (current[axis] - previous[axis])
                clipped.append(previous + fraction * (current - previous))
            if inside:
                clipped.append(current)
            previous = current
        points = clipped
    return polygon_area(points)


def contains_point(polygon, point):
    edges = np.roll(polygon, -1, axis=0) - polygon
    offsets = point - polygon
    return bool(np.all(edges[:, 0] * offsets[:, 1] - edges[:, 1] * offsets[:, 0] >= -1e-8))


def assign_spaces(spaces, detections):
    """Use both overlap and vehicle position, then match each vehicle to one bay."""
    scores = np.zeros((len(spaces), len(detections)), dtype=float)
    for row, space in enumerate(spaces):
        space_area = polygon_area(space)
        for col, (box, _, _) in enumerate(detections):
            x1, y1, x2, y2 = box
            overlap = box_overlap(space, box)
            vehicle_area = (x2 - x1) * (y2 - y1)
            vehicle_fraction = overlap / vehicle_area
            space_fraction = overlap / space_area
            center = (float((x1 + x2) / 2), float(y1 + 0.60 * (y2 - y1)))
            in_space = contains_point(space, center)
            if (in_space and vehicle_fraction >= 0.18) or (
                vehicle_fraction >= 0.50 and space_fraction >= 0.25
            ):
                scores[row, col] = 0.65 * vehicle_fraction + 0.25 * space_fraction + 0.10 * in_space
    rows, cols = linear_sum_assignment(scores, maximize=True)
    matched = {r: detections[c] for r, c in zip(rows, cols) if scores[r, c] > 0}
    return [
        {
            "space": f"P{index + 1:02d}",
            "status": "Occupied" if index in matched else "Uncertain",
            "vehicle": matched[index][2] if index in matched else "",
            "detection_confidence": round(matched[index][1], 3) if index in matched else None,
        }
        for index in range(len(spaces))
    ]


def annotate(image, spaces, results, cars=()):
    output = image.copy()
    width, height = image.size
    draw = ImageDraw.Draw(output, mode="RGBA")
    for space, result in zip(spaces, results):
        color = {"Occupied": (235, 68, 75), "Available": (59, 211, 77),
                 "Uncertain": (247, 184, 75)}[result["status"]]
        points = [tuple(point) for point in np.rint(space * [width - 1, height - 1]).astype(int)]
        draw.polygon(points, fill=(*color, 65))
        draw.line(points + points[:1], fill=(*color, 255), width=3)
        x, y = np.mean(points, axis=0)
        draw.text((x, y), result["space"], anchor="mm", fill="white",
                  stroke_width=2, stroke_fill="#101919")
    for box, _, _ in cars:
        scale = [width - 1, height - 1] * 2
        left, top, right, bottom = np.rint(box * scale).astype(int)
        draw.rectangle((left, top, right, bottom), outline="#62cfff", width=2)
    return output


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def analyze(image, layout, confidence=0.25, detector=detect_vehicles):
    spaces = normalize_layout(layout)
    if not 0.05 <= confidence <= 0.90:
        raise ValueError("Confidence must be between 0.05 and 0.90.")
    results = assign_spaces(spaces, detector(image, confidence))
    return annotate(image, spaces, results), results


def results_csv(results):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=[
        "space", "status", "vehicle", "detection_confidence"
    ])
    writer.writeheader()
    writer.writerows(results)
    return output.getvalue()


def occupancy_metrics(expected, predicted):
    allowed = {"Occupied", "Available"}
    if not expected or len(expected) != len(predicted):
        raise ValueError("Provide one ground-truth label per prediction.")
    if not set(expected) <= allowed or not set(predicted) <= allowed | {"Uncertain"}:
        raise ValueError("Use Occupied or Available as ground truth and Uncertain for abstentions.")
    tp = sum(a == b == "Occupied" for a, b in zip(expected, predicted))
    tn = sum(a == b == "Available" for a, b in zip(expected, predicted))
    fp = sum(a == "Available" and b == "Occupied" for a, b in zip(expected, predicted))
    fn = sum(a == "Occupied" and b == "Available" for a, b in zip(expected, predicted))
    unknown = sum(b == "Uncertain" for b in predicted)
    missed = fn + sum(a == "Occupied" and b == "Uncertain" for a, b in zip(expected, predicted))
    return {
        "labeled_spaces": len(expected), "accuracy": (tp + tn) / len(expected),
        "coverage": (len(expected) - unknown) / len(expected), "uncertain": unknown,
        "occupied_precision": tp / (tp + fp) if tp + fp else None,
        "occupied_recall": tp / (tp + missed) if tp + missed else None,
        "occupied_f1": 2 * tp / (2 * tp + fp + missed) if 2 * tp + fp + missed else None,
        "true_occupied": tp, "true_available": tn, "false_occupied": fp, "false_available": fn,
    }

