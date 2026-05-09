# src/pipeline.py
import json
from pathlib import Path
import cv2

from src.loader import load_sample
from src.redactor import redact_image, SENSITIVE_CLASSES


def find_label_for_image(image_path, labels_dir):
    """
    Busca el label correspondiente a una imagen.
    Si la imagen termina en _annotated.png, elimina ese sufijo.
    """
    image_path = Path(image_path)
    labels_dir = Path(labels_dir)

    stem = image_path.stem.replace("_annotated", "")
    label_path = labels_dir / f"{stem}.txt"

    return label_path


def process_image(image_path, label_path, output_dir):
    image_path = Path(image_path)
    label_path = Path(label_path)
    output_dir = Path(output_dir)

    anonymized_dir = output_dir / "anonymized"
    masks_dir = output_dir / "masks"
    metadata_dir = output_dir / "metadata"

    anonymized_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    img, boxes = load_sample(image_path, label_path)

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

    stem = image_path.stem.replace("_annotated", "")

    anon_path = anonymized_dir / f"{stem}_anon.png"
    mask_path = masks_dir / f"{stem}_mask.png"
    metadata_path = metadata_dir / f"{stem}.json"

    cv2.imwrite(str(anon_path), img_anon)
    cv2.imwrite(str(mask_path), mask)

    metadata = {
        "image_name": image_path.name,
        "label_name": label_path.name,
        "image_shape": list(img.shape),
        "num_original_boxes": len(boxes),
        "num_redacted_boxes": len(redacted_boxes),
        "sensitive_classes": SENSITIVE_CLASSES,
        "redaction_method": "solid_black_individual_boxes",
        "margins": {
            "left": 6,
            "top": 4,
            "right": 6,
            "bottom": 4
        },
        "redacted_boxes": redacted_boxes
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "image": str(image_path),
        "label": str(label_path),
        "anonymized": str(anon_path),
        "mask": str(mask_path),
        "metadata": str(metadata_path),
        "status": "ok",
        "num_boxes": len(boxes),
        "num_redacted_boxes": len(redacted_boxes)
    }


def process_split(images_dir, labels_dir, output_dir, limit=None):
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(images_dir.glob("*.png"))

    if limit is not None:
        image_paths = image_paths[:limit]

    results = []

    for image_path in image_paths:
        label_path = find_label_for_image(image_path, labels_dir)

        try:
            result = process_image(image_path, label_path, output_dir)
            results.append(result)
            print("OK:", image_path.name)

        except Exception as e:
            result = {
                "image": str(image_path),
                "label": str(label_path),
                "status": "error",
                "error": str(e)
            }
            results.append(result)
            print("ERROR:", image_path.name, "-", e)

    summary = {
        "total_images": len(results),
        "ok": len([r for r in results if r["status"] == "ok"]),
        "errors": len([r for r in results if r["status"] == "error"]),
        "results": results
    }

    summary_path = output_dir / "summary.json"

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary