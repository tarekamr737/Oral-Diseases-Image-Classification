from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".cache" / "matplotlib"))

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw


ANNOTATION_DATA_DIR = (
    Path("Caries_Gingivitus_ToothDiscoloration_Ulcer-yolo_annotated-Dataset")
    / "Caries_Gingivitus_ToothDiscoloration_Ulcer-yolo_annotated-Dataset"
    / "Data"
)
CLASS_NAMES = ["Caries", "Ulcer", "Tooth Discoloration", "Gingivitis"]
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]


def matching_image(label_path: Path, images_dir: Path) -> Path | None:
    for extension in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{label_path.stem}{extension}"
        if candidate.exists():
            return candidate
    return None


def read_boxes(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        class_id, x_center, y_center, width, height = parts
        boxes.append(
            (
                int(class_id),
                float(x_center),
                float(y_center),
                float(width),
                float(height),
            )
        )
    return boxes


def collect_examples(limit: int = 6) -> list[tuple[Path, Path, list]]:
    examples = []
    for split in ["train", "val"]:
        labels_dir = ANNOTATION_DATA_DIR / "labels" / split
        images_dir = ANNOTATION_DATA_DIR / "images" / split
        if not labels_dir.exists() or not images_dir.exists():
            continue
        for label_path in sorted(labels_dir.glob("*.txt")):
            boxes = read_boxes(label_path)
            image_path = matching_image(label_path, images_dir)
            if boxes and image_path is not None:
                examples.append((image_path, label_path, boxes))
            if len(examples) >= limit:
                return examples
    return examples


def draw_boxes(image_path: Path, boxes: list) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    image_width, image_height = image.size

    for class_id, x_center, y_center, width, height in boxes:
        left = (x_center - width / 2) * image_width
        top = (y_center - height / 2) * image_height
        right = (x_center + width / 2) * image_width
        bottom = (y_center + height / 2) * image_height
        label = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else str(class_id)
        draw.rectangle((left, top, right, bottom), outline="#F59E0B", width=4)
        text_position = (max(left, 2), max(top - 18, 2))
        draw.rectangle(
            (
                text_position[0],
                text_position[1],
                text_position[0] + 8 * len(label) + 8,
                text_position[1] + 16,
            ),
            fill="#111827",
        )
        draw.text((text_position[0] + 4, text_position[1] + 2), label, fill="white")
    return image


def main() -> None:
    examples = collect_examples()
    if not examples:
        raise FileNotFoundError(f"No YOLO image-label pairs found under {ANNOTATION_DATA_DIR}")

    output_path = Path("reports/figures/sample_bounding_boxes.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    columns = 3
    rows = (len(examples) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(12, 4 * rows))
    axes_list = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for axis, (image_path, _, boxes) in zip(axes_list, examples):
        axis.imshow(draw_boxes(image_path, boxes))
        axis.set_title(image_path.stem, fontsize=10)
        axis.axis("off")
    for axis in axes_list[len(examples) :]:
        axis.axis("off")

    fig.suptitle("Sample YOLO Bounding Boxes", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
