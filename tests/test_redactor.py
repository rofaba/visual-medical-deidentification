# tests/test_redactor.py
import os
import cv2

from src.loader import load_sample
from src.redactor import (
    redact_image,
    redact_sensitive_region,
    redact_fixed_region,
    draw_boxes
)


image_path = "data/raw/images/train/051b7911-cb00aec9-0b309188-89803662-303ec278_annotated.png"
label_path = "data/raw/labels/train/051b7911-cb00aec9-0b309188-89803662-303ec278.txt"

img, boxes = load_sample(image_path, label_path)

os.makedirs("outputs", exist_ok=True)

print("Imagen original:", img.shape)
print("Boxes originales:", len(boxes))

# Preview de cajas originales
preview_boxes = draw_boxes(img, boxes)
cv2.imwrite("outputs/preview_boxes.png", preview_boxes)


# ============================================================
# MODO RECOMENDADO AHORA:
# fusionar clases sensibles en una sola región mínima
# ============================================================

img_anon, mask, redacted_boxes = redact_sensitive_region(
    img,
    boxes,
    sensitive_classes=[0, 1, 2],
    color=0,
    left_margin=19,
    top_margin=5,
    right_margin=35,
    bottom_margin=12
)
# Preview de la región redactada
preview_redacted_region = draw_boxes(img, redacted_boxes)

cv2.imwrite("outputs/image_anon.png", img_anon)
cv2.imwrite("outputs/mask.png", mask)
cv2.imwrite("outputs/preview_redacted_region.png", preview_redacted_region)

print("Boxes redactadas:", len(redacted_boxes))
print("Guardado:")
print("- outputs/preview_boxes.png")
print("- outputs/preview_redacted_region.png")
print("- outputs/image_anon.png")
print("- outputs/mask.png")


# ============================================================
# OTROS MODOS DISPONIBLES PARA PROBAR MÁS ADELANTE
# ============================================================

# Modo cajas individuales:
#
# img_anon, mask, redacted_boxes = redact_image(
#     img,
#     boxes,
#     color=0,
#     sensitive_classes=[0, 1, 2],
#     left_margin=20,
#     top_margin=5,
#     right_margin=8,
#     bottom_margin=5
# )


# Modo región fija:
#
# img_anon, mask, redacted_boxes = redact_fixed_region(
#     img,
#     x1=0,
#     y1=20,
#     x2=145,
#     y2=55,
#     color=0
# )