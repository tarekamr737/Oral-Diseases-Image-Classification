from __future__ import annotations

import argparse
import ast
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Iterable


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_SOURCES = {
    "Caries": [
        Path("Data caries/Data caries/caries orignal data set/done"),
        Path("Data caries/Data caries/caries augmented data set/preview"),
    ],
    "Calculus": [
        Path("Calculus/Calculus"),
    ],
    "Gingivitis": [
        Path("Gingivitis/Gingivitis"),
    ],
    "Tooth_Discoloration": [
        Path(
            "Tooth Discoloration/Tooth Discoloration_/"
            "tooth discoloration original dataset/"
            "tooth discoloration original dataset"
        ),
        Path(
            "Tooth Discoloration/Tooth Discoloration_/"
            "Tooth_discoloration_augmented_dataser/preview"
        ),
    ],
    "Ulcers": [
        Path("Mouth Ulcer/Mouth Ulcer/ulcer original dataset/ulcer original dataset"),
        Path("Mouth Ulcer/Mouth Ulcer/Mouth_Ulcer_augmented_DataSet/preview"),
    ],
    "Hypodontia": [
        Path("hypodontia/hypodontia"),
    ],
}

ANNOTATION_DATASET = Path(
    "Caries_Gingivitus_ToothDiscoloration_Ulcer-yolo_annotated-Dataset/"
    "Caries_Gingivitus_ToothDiscoloration_Ulcer-yolo_annotated-Dataset/Data"
)


def relative_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def iter_images(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def summarize_images(
    files: Iterable[Path],
    root: Path,
    verify_limit: int,
    verify_all_images: bool,
) -> dict[str, object]:
    files = list(files)
    extension_counts = Counter(path.suffix.lower() for path in files)
    dimension_counts: Counter[str] = Counter()
    widths: list[int] = []
    heights: list[int] = []
    unreadable: list[str] = []
    files_to_verify = files if verify_all_images else files[:verify_limit]

    try:
        from PIL import Image, ImageOps
    except ImportError:
        Image = None
        ImageOps = None

    if Image is not None and ImageOps is not None:
        for path in files_to_verify:
            try:
                with Image.open(path) as image:
                    image = ImageOps.exif_transpose(image)
                    image.load()
                    width, height = image.size
            except Exception as exc:
                unreadable.append(f"{relative_path(path, root)}: {exc}")
                continue

            widths.append(width)
            heights.append(height)
            dimension_counts[f"{width}x{height}"] += 1

    return {
        "image_count": len(files),
        "extensions": dict(sorted(extension_counts.items())),
        "verified_image_count": len(files_to_verify) if Image is not None else 0,
        "verification_mode": "all" if verify_all_images else "sample",
        "unreadable_count": len(unreadable),
        "unreadable_files": unreadable[:50],
        "average_width": round(mean(widths), 2) if widths else None,
        "average_height": round(mean(heights), 2) if heights else None,
        "most_common_dimensions": dict(dimension_counts.most_common(15)),
    }


def parse_data_yaml(data_yaml: Path) -> dict[str, object]:
    if not data_yaml.exists():
        return {}

    parsed: dict[str, object] = {}
    for raw_line in data_yaml.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if line.startswith("nc:"):
            try:
                parsed["nc"] = int(line.split(":", 1)[1].strip())
            except ValueError:
                parsed["nc"] = line.split(":", 1)[1].strip()
        elif line.startswith("names:"):
            names_value = line.split(":", 1)[1].strip()
            try:
                parsed["names"] = ast.literal_eval(names_value)
            except (ValueError, SyntaxError):
                parsed["names"] = names_value
    return parsed


def audit_annotations(root: Path) -> dict[str, object]:
    annotation_root = root / ANNOTATION_DATASET
    labels_root = annotation_root / "labels"
    images_root = annotation_root / "images"
    data_yaml = annotation_root / "data.yaml"

    summary: dict[str, object] = {
        "path": relative_path(annotation_root, root),
        "exists": annotation_root.exists(),
        "format": "YOLO TXT normalized xywh" if labels_root.exists() else None,
        "data_yaml": parse_data_yaml(data_yaml),
        "splits": {},
        "class_id_counts": {},
        "bad_label_lines": [],
        "issues": [],
    }

    if not annotation_root.exists():
        summary["issues"].append("Annotation dataset folder was not found.")
        return summary

    yaml_info = summary["data_yaml"]
    if isinstance(yaml_info, dict):
        names = yaml_info.get("names")
        nc = yaml_info.get("nc")
        if isinstance(names, list) and isinstance(nc, int) and len(names) != nc:
            summary["issues"].append(
                f"data.yaml declares nc={nc}, but contains {len(names)} class names."
            )

    class_id_counts: Counter[str] = Counter()
    bad_lines: list[str] = []
    split_summaries: dict[str, dict[str, int]] = {}

    for labels_split in sorted(labels_root.glob("*")):
        if not labels_split.is_dir():
            continue
        split = labels_split.name
        label_files = sorted(
            path
            for path in labels_split.glob("*.txt")
            if path.name.lower() != "labels.txt"
        )
        image_split = images_root / split
        image_stems = {
            path.stem
            for path in image_split.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        }
        label_stems = {path.stem for path in label_files}

        matched = 0
        matched_images = 0
        total_boxes = 0
        for label_file in label_files:
            if label_file.stem in image_stems:
                matched += 1
            for line_number, line in enumerate(
                label_file.read_text(encoding="utf-8", errors="ignore").splitlines(),
                start=1,
            ):
                stripped = line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                if len(parts) != 5:
                    bad_lines.append(
                        f"{relative_path(label_file, root)}:{line_number}: {stripped}"
                    )
                    continue
                class_id_counts[parts[0]] += 1
                total_boxes += 1

        matched_images = len(image_stems.intersection(label_stems))

        split_summaries[split] = {
            "label_files": len(label_files),
            "image_files": len(image_stems),
            "labels_with_matching_image_stem": matched,
            "images_with_matching_label_stem": matched_images,
            "images_without_label_count": max(len(image_stems) - matched_images, 0),
            "box_count": total_boxes,
        }

    summary["splits"] = split_summaries
    summary["class_id_counts"] = dict(sorted(class_id_counts.items()))
    summary["bad_label_lines"] = bad_lines[:50]
    return summary


def save_distribution_plot(class_counts: dict[str, int], output_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        save_distribution_plot_with_pillow(class_counts, output_path)
        return

    labels = list(class_counts)
    counts = [class_counts[label] for label in labels]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(labels, counts, color="#2f6f88")
    plt.title("Class Distribution")
    plt.ylabel("Image count")
    plt.xticks(rotation=25, ha="right")
    for bar, count in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(count),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_distribution_plot_with_pillow(
    class_counts: dict[str, int], output_path: Path
) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return

    width = 1000
    height = 620
    margin_left = 90
    margin_right = 40
    margin_top = 70
    margin_bottom = 130
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    max_count = max(class_counts.values()) if class_counts else 1

    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin_left, 24), "Class Distribution", fill="black")

    axis_color = "#333333"
    draw.line(
        [(margin_left, margin_top), (margin_left, margin_top + plot_height)],
        fill=axis_color,
        width=2,
    )
    draw.line(
        [
            (margin_left, margin_top + plot_height),
            (margin_left + plot_width, margin_top + plot_height),
        ],
        fill=axis_color,
        width=2,
    )

    labels = list(class_counts)
    if not labels:
        canvas.save(output_path)
        return

    slot_width = plot_width / len(labels)
    bar_width = max(30, int(slot_width * 0.56))

    for index, label in enumerate(labels):
        count = class_counts[label]
        bar_height = int((count / max_count) * (plot_height - 20))
        x_center = margin_left + (index + 0.5) * slot_width
        x0 = int(x_center - bar_width / 2)
        y0 = margin_top + plot_height - bar_height
        x1 = int(x_center + bar_width / 2)
        y1 = margin_top + plot_height

        draw.rectangle([x0, y0, x1, y1], fill="#2f6f88")
        draw.text((x0, max(margin_top, y0 - 20)), str(count), fill="black")

        label_text = label.replace("_", " ")
        text_x = int(x_center - min(80, len(label_text) * 3.3))
        draw.text((text_x, y1 + 12), label_text, fill="black")

    canvas.save(output_path)


def save_sample_grid(
    class_files: dict[str, list[Path]],
    output_path: Path,
    samples_per_class: int,
) -> None:
    try:
        from PIL import Image, ImageDraw, ImageOps
    except ImportError:
        return

    cell_width = 220
    cell_height = 250
    label_height = 28
    rows = len(class_files)
    cols = samples_per_class
    canvas = Image.new("RGB", (cols * cell_width, rows * cell_height), "white")
    draw = ImageDraw.Draw(canvas)

    for row, (class_name, files) in enumerate(class_files.items()):
        for col, path in enumerate(files[:samples_per_class]):
            x = col * cell_width
            y = row * cell_height
            try:
                with Image.open(path) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    image.thumbnail((cell_width - 24, cell_height - label_height - 18))
            except Exception:
                continue

            image_x = x + (cell_width - image.width) // 2
            image_y = y + label_height + 8
            canvas.paste(image, (image_x, image_y))
            draw.text((x + 8, y + 6), class_name, fill="black")

    canvas.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the oral disease dataset.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, default=Path("reports/metrics"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--samples-per-class", type=int, default=3)
    parser.add_argument(
        "--verify-limit",
        type=int,
        default=200,
        help="Number of images per class to open during the fast audit.",
    )
    parser.add_argument(
        "--verify-all-images",
        action="store_true",
        help="Open every image to detect corruption. This can take several minutes.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    output_dir = (root / args.output_dir).resolve()
    figures_dir = (root / args.figures_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    audit: dict[str, object] = {
        "classes": {},
        "annotations": audit_annotations(root),
        "issues": [],
    }
    class_files: dict[str, list[Path]] = {}
    class_counts: dict[str, int] = {}

    for class_name, source_dirs in CLASS_SOURCES.items():
        source_summaries = []
        files: list[Path] = []
        for source_dir in source_dirs:
            absolute_source = root / source_dir
            source_files = iter_images(absolute_source)
            files.extend(source_files)
            source_summaries.append(
                {
                    "path": relative_path(absolute_source, root),
                    "exists": absolute_source.exists(),
                    "image_count": len(source_files),
                }
            )
            if not absolute_source.exists():
                audit["issues"].append(f"Missing source folder: {source_dir.as_posix()}")

        class_files[class_name] = files
        class_counts[class_name] = len(files)
        summary = summarize_images(
            files,
            root,
            verify_limit=max(args.verify_limit, 0),
            verify_all_images=args.verify_all_images,
        )
        summary["sources"] = source_summaries
        audit["classes"][class_name] = summary

    with (output_dir / "dataset_audit.json").open("w", encoding="utf-8") as file:
        json.dump(audit, file, indent=2)

    with (output_dir / "class_distribution.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=["class_name", "image_count"])
        writer.writeheader()
        for class_name, count in class_counts.items():
            writer.writerow({"class_name": class_name, "image_count": count})

    save_distribution_plot(class_counts, figures_dir / "class_distribution.png")
    save_sample_grid(
        class_files,
        figures_dir / "sample_images_grid.png",
        samples_per_class=args.samples_per_class,
    )

    print("Dataset audit complete.")
    for class_name, count in class_counts.items():
        print(f"{class_name}: {count} images")
    print(f"Audit JSON: {relative_path(output_dir / 'dataset_audit.json', root)}")


if __name__ == "__main__":
    main()
