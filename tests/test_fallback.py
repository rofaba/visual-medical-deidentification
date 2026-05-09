# tests/test_fallback.py
import os
from pathlib import Path

import cv2

from src.loader import load_sample
from src.redactor import draw_boxes
from src.fallback import load_problem_cases, apply_fallback_redaction


IMAGES_DIR = Path("data/raw/images/train")
LABELS_DIR = Path("data/raw/labels/train")
OUTPUT_DIR = Path("outputs/fallback_test")


problem_cases = load_problem_cases("config/problem_cases.txt")

print("Casos problemáticos encontrados:", len(problem_cases))

os.makedirs(OUTPUT_DIR, exist_ok=True)

for image_name in problem_cases:
    image_path = IMAGES_DIR / image_name

    label_name = image_path.stem.replace("_annotated", "") + ".txt"
    label_path = LABELS_DIR / label_name

    if not image_path.exists():
        print("Imagen no encontrada:", image_path)
        continue

    if not label_path.exists():
        print("Label no encontrado:", label_path)
        continue

    img, boxes = load_sample(image_path, label_path)

    img_anon, mask, fallback_boxes = apply_fallback_redaction(img)

    preview_fallback = draw_boxes(img, fallback_boxes)

    stem = image_path.stem.replace("_annotated", "")

    cv2.imwrite(str(OUTPUT_DIR / f"{stem}_fallback_anon.png"), img_anon)
    cv2.imwrite(str(OUTPUT_DIR / f"{stem}_fallback_mask.png"), mask)
    cv2.imwrite(str(OUTPUT_DIR / f"{stem}_fallback_preview.png"), preview_fallback)

    print("Fallback aplicado:", image_name)

print("Test fallback terminado.")