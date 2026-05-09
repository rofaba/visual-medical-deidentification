# tests/test_pipeline.py
from src.pipeline import process_split


summary = process_split(
    images_dir="data/raw/images/train",
    labels_dir="data/raw/labels/train",
    output_dir="outputs/train_test",
    limit=None
)

print("Total imágenes:", summary["total_images"])
print("OK:", summary["ok"])
print("Errores:", summary["errors"])