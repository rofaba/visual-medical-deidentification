# src/loader.py
import cv2
from pathlib import Path


CLASS_NAMES = {
    0: "name",
    1: "id",
    2: "age",
    3: "date",
    4: "time",
}


def load_image(image_path):
    image_path = Path(image_path)

    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"No se pudo cargar la imagen: {image_path}")

    return img


def load_label(label_path):
    label_path = Path(label_path)

    if not label_path.exists():
        raise FileNotFoundError(f"No se encontró el label: {label_path}")

    annotations = []

    with open(label_path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if len(parts) != 5:
                print(f"Línea ignorada en {label_path}, línea {line_number}: {line}")
                continue

            class_id = int(parts[0])

            annotations.append({
                "class_id": class_id,
                "class_name": CLASS_NAMES.get(class_id, "unknown"),
                "x_center": float(parts[1]),
                "y_center": float(parts[2]),
                "width": float(parts[3]),
                "height": float(parts[4]),
            })

    return annotations


def yolo_to_pixels(annotation, img_w, img_h):
    x_center = annotation["x_center"] * img_w
    y_center = annotation["y_center"] * img_h
    box_w = annotation["width"] * img_w
    box_h = annotation["height"] * img_h

    x1 = int(x_center - box_w / 2)
    y1 = int(y_center - box_h / 2)
    x2 = int(x_center + box_w / 2)
    y2 = int(y_center + box_h / 2)

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img_w, x2)
    y2 = min(img_h, y2)

    return {
        **annotation,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
    }


def load_sample(image_path, label_path):
    img = load_image(image_path)

    h, w = img.shape[:2]

    raw_annotations = load_label(label_path)

    boxes = [
        yolo_to_pixels(annotation, w, h)
        for annotation in raw_annotations
    ]

    return img, boxes