# tests/test_redactor.py
import os
import cv2

from src.loader import load_sample
from src.redactor import (
    SENSITIVE_CLASSES,
    redact_sensitive_region,
    redact_image,
    redact_fixed_region,
    draw_boxes
)


image_path = "data/raw/images/train/051b7911-cb00aec9-0b309188-89803662-303ec278_annotated.png"
label_path = "data/raw/labels/train/051b7911-cb00aec9-0b309188-89803662-303ec278.txt"

img, boxes = load_sample(image_path, label_path)

os.makedirs("outputs", exist_ok=True)

print("Imagen original:", img.shape)
print("Boxes originales:", len(boxes))
print("Clases sensibles:", SENSITIVE_CLASSES)

preview_boxes = draw_boxes(img, boxes)
cv2.imwrite("outputs/preview_boxes.png", preview_boxes)


# ============================================================
# MODO PRINCIPAL ACTUAL:
# fusionar todas las clases sensibles en una región mínima
# name, id, age, date, time
# ============================================================

img_anon, mask, redacted_boxes = redact_image(
    img,
    boxes,
    color=0,
    sensitive_classes=SENSITIVE_CLASSES,
    left_margin=6,
    top_margin=4,
    right_margin=6,
    bottom_margin=4
)

preview_redacted_region = draw_boxes(img, redacted_boxes)

cv2.imwrite("outputs/image_anon.png", img_anon)
cv2.imwrite("outputs/mask.png", mask)
cv2.imwrite("outputs/preview_redacted_region.png", preview_redacted_region)

print("Boxes/regiones redactadas:", len(redacted_boxes))
print("Guardado:")
print("- outputs/preview_boxes.png")
print("- outputs/preview_redacted_region.png")
print("- outputs/image_anon.png")
print("- outputs/mask.png")


# ============================================================
# MODOS ALTERNATIVOS PARA PROBAR DESPUÉS
# ============================================================

# Modo cajas individuales:
#
# img_anon, mask, redacted_boxes = redact_image(
#     img,
#     boxes,
#     color=0,
#     sensitive_classes=SENSITIVE_CLASSES,
#     left_margin=20,
#     top_margin=8,
#     right_margin=35,
#     bottom_margin=14
# )


# Modo región fija:
#
# img_anon, mask, redacted_boxes = redact_fixed_region(
#     img,
#     x1=0,
#     y1=15,
#     x2=190,
#     y2=65,
#     color=0
# )