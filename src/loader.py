# src/loader.py
import cv2
import numpy as np
from pathlib import Path


def load_image(image_path):
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"No se pudo cargar la imagen: {image_path}")
    return img


def load_label(label_path):
    label_path = Path(label_path)
    if not label_path.exists():
        raise FileNotFoundError(f"No se encontró el label: {label_path}")

    annotations = []
    with open(label_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                continue
            annotations.append({
                "class_id": int(parts[0]),
                "x_center": float(parts[1]),
                "y_center": float(parts[2]),
                "width":    float(parts[3]),
                "height":   float(parts[4]),
            })
    return annotations


def yolo_to_pixels(annotation, img_w, img_h):
    x_center = annotation["x_center"] * img_w
    y_center = annotation["y_center"] * img_h
    w        = annotation["width"]    * img_w
    h        = annotation["height"]   * img_h

    x1 = int(x_center - w / 2)
    y1 = int(y_center - h / 2)
    x2 = int(x_center + w / 2)
    y2 = int(y_center + h / 2)

    return {**annotation, "x1": x1, "y1": y1, "x2": x2, "y2": y2}


def load_sample(image_path, label_path):
    img = load_image(image_path)
    h, w = img.shape[:2]
    raw_annotations = load_label(label_path)
    boxes = [yolo_to_pixels(ann, w, h) for ann in raw_annotations]
    return img, boxes