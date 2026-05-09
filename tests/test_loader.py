# tests/test_loader.py
from src.loader import load_sample


image_path = "data/raw/images/train/051b7911-cb00aec9-0b309188-89803662-303ec278_annotated.png"
label_path = "data/raw/labels/train/051b7911-cb00aec9-0b309188-89803662-303ec278.txt"

img, boxes = load_sample(image_path, label_path)

print("Imagen cargada:", img.shape)
print("Boxes encontradas:", len(boxes))

assert img is not None, "La imagen no se cargó"
assert len(boxes) > 0, "No se encontraron boxes"

h, w = img.shape[:2]

for box in boxes:
    assert 0 <= box["x1"] < box["x2"] <= w
    assert 0 <= box["y1"] < box["y2"] <= h

    print(
        "Clase",
        box["class_id"],
        box["class_name"],
        ":",
        box["x1"],
        box["y1"],
        "->",
        box["x2"],
        box["y2"]
    )

print("Test loader OK")