# src/redactor.py
import cv2
import numpy as np


SENSITIVE_CLASSES = [0, 1, 2, 3, 4]


def expand_box(
    box,
    img_w,
    img_h,
    left_margin=10,
    top_margin=5,
    right_margin=10,
    bottom_margin=5
):
    return {
        **box,
        "x1": max(0, box["x1"] - left_margin),
        "y1": max(0, box["y1"] - top_margin),
        "x2": min(img_w, box["x2"] + right_margin),
        "y2": min(img_h, box["y2"] + bottom_margin),
    }


def redact_image(
    img,
    boxes,
    color=0,
    sensitive_classes=None,
    left_margin=10,
    top_margin=5,
    right_margin=10,
    bottom_margin=5
):
    """
    Redacta cajas individuales.
    Útil para probar cada bbox por separado.
    """

    img_anon = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    h, w = img.shape[:2]

    if sensitive_classes is None:
        sensitive_classes = SENSITIVE_CLASSES

    selected_boxes = [
        box for box in boxes
        if box["class_id"] in sensitive_classes
    ]

    expanded_boxes = [
        expand_box(
            box,
            w,
            h,
            left_margin=left_margin,
            top_margin=top_margin,
            right_margin=right_margin,
            bottom_margin=bottom_margin
        )
        for box in selected_boxes
    ]

    for box in expanded_boxes:
        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]

        img_anon[y1:y2, x1:x2] = color
        mask[y1:y2, x1:x2] = 255

    return img_anon, mask, expanded_boxes


def redact_sensitive_region(
    img,
    boxes,
    sensitive_classes=None,
    color=0,
    left_margin=20,
    top_margin=8,
    right_margin=35,
    bottom_margin=14
):
    """
    Fusiona todas las cajas sensibles en una sola región mínima.
    Recomendado para evitar restos visibles de texto sensible.
    """

    img_anon = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    h, w = img.shape[:2]

    if sensitive_classes is None:
        sensitive_classes = SENSITIVE_CLASSES

    selected_boxes = [
        box for box in boxes
        if box["class_id"] in sensitive_classes
    ]

    if not selected_boxes:
        return img_anon, mask, []

    x1 = min(box["x1"] for box in selected_boxes)
    y1 = min(box["y1"] for box in selected_boxes)
    x2 = max(box["x2"] for box in selected_boxes)
    y2 = max(box["y2"] for box in selected_boxes)

    x1 = max(0, x1 - left_margin)
    y1 = max(0, y1 - top_margin)
    x2 = min(w, x2 + right_margin)
    y2 = min(h, y2 + bottom_margin)

    img_anon[y1:y2, x1:x2] = color
    mask[y1:y2, x1:x2] = 255

    region_box = {
        "class_id": "sensitive_region",
        "class_name": "merged_sensitive_region",
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "source_classes": sensitive_classes
    }

    return img_anon, mask, [region_box]


def redact_fixed_region(img, x1, y1, x2, y2, color=0):
    """
    Redacta una región fija manual.
    Útil como fallback de seguridad.
    """

    img_anon = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    h, w = img.shape[:2]

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)

    img_anon[y1:y2, x1:x2] = color
    mask[y1:y2, x1:x2] = 255

    box = {
        "class_id": "fixed_safe_region",
        "class_name": "fixed_safe_region",
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2
    }

    return img_anon, mask, [box]


def draw_boxes(img, boxes, thickness=1):
    """
    Dibuja cajas verdes sobre una imagen en escala de grises.
    """

    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    for box in boxes:
        cv2.rectangle(
            img_color,
            (box["x1"], box["y1"]),
            (box["x2"], box["y2"]),
            (0, 255, 0),
            thickness
        )

    return img_color