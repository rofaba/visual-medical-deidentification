from src.loader import load_sample
import cv2
import os

img, boxes = load_sample(
    "data/raw/images/train/051b7911-cb00aec9-0b309188-89803662-303ec278_annotated.png",
    "data/raw/labels/train/051b7911-cb00aec9-0b309188-89803662-303ec278.txt"
)

print("Imagen cargada:", img.shape)
print("Boxes encontradas:", len(boxes))

for b in boxes:
    print("Clase", b["class_id"], ":", b["x1"], b["y1"], "->", b["x2"], b["y2"])

# 👇 NUEVO CÓDIGO (visualización)

# Crear carpeta outputs si no existe
os.makedirs("outputs", exist_ok=True)

# Convertir a color para dibujar
img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

# Dibujar boxes
for b in boxes:
    cv2.rectangle(
        img_color,
        (b["x1"], b["y1"]),
        (b["x2"], b["y2"]),
        (0, 255, 0),  # verde
        1
    )

# Guardar preview
cv2.imwrite("outputs/preview_boxes.png", img_color)

print("Preview guardada en outputs/preview_boxes.png")