# tests/test_pipeline_val.py
from src.pipeline import process_split


summary = process_split(
    images_dir="data/raw/images/val",
    labels_dir="data/raw/labels/val",
    output_dir="outputs/val",
    limit=None
)

print("Total imágenes:", summary["total_images"])
print("OK:", summary["ok"])
print("Errores:", summary["errors"])