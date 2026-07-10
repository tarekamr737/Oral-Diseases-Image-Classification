from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

PREGENERATED_AUGMENTATION_SOURCES = {
    Path("Data caries/Data caries/caries augmented data set/preview"),
    Path(
        "Tooth Discoloration/Tooth Discoloration_/"
        "Tooth_discoloration_augmented_dataser/preview"
    ),
    Path("Mouth Ulcer/Mouth Ulcer/Mouth_Ulcer_augmented_DataSet/preview"),
}

CLASSES = [
    {
        "folder": "Caries",
        "display": "Caries",
        "sources": [
            Path("Data caries/Data caries/caries orignal data set/done"),
            Path("Data caries/Data caries/caries augmented data set/preview"),
        ],
    },
    {
        "folder": "Calculus",
        "display": "Calculus",
        "sources": [
            Path("Calculus/Calculus"),
        ],
    },
    {
        "folder": "Gingivitis",
        "display": "Gingivitis",
        "sources": [
            Path("Gingivitis/Gingivitis"),
        ],
    },
    {
        "folder": "Tooth_Discoloration",
        "display": "Tooth Discoloration",
        "sources": [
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
    },
    {
        "folder": "Ulcers",
        "display": "Ulcers",
        "sources": [
            Path(
                "Mouth Ulcer/Mouth Ulcer/ulcer original dataset/"
                "ulcer original dataset"
            ),
            Path("Mouth Ulcer/Mouth Ulcer/Mouth_Ulcer_augmented_DataSet/preview"),
        ],
    },
    {
        "folder": "Hypodontia",
        "display": "Hypodontia",
        "sources": [
            Path("hypodontia/hypodontia"),
        ],
    },
]


def slugify(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_")
    return value or "item"


def is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def remove_generated_dir(path: Path, workspace: Path) -> None:
    path = path.resolve()
    if not is_relative_to(path, workspace):
        raise ValueError(f"Refusing to remove path outside workspace: {path}")
    if path.exists():
        shutil.rmtree(path)


def iter_images(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def copy_file(source: Path, target: Path, link_mode: str) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return "exists"

    if link_mode == "hardlink":
        try:
            target.hardlink_to(source)
            return "hardlinked"
        except OSError:
            shutil.copy2(source, target)
            return "copied"

    shutil.copy2(source, target)
    return "copied"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def deduplicate_staged_data(root: Path, raw_dir: Path) -> dict[str, object]:
    files_by_hash: dict[str, list[Path]] = defaultdict(list)
    for image_path in iter_images(raw_dir):
        files_by_hash[sha256_file(image_path)].append(image_path)

    same_class_removed = 0
    conflicting_files_removed = 0
    conflicting_groups = []
    for digest, paths in sorted(files_by_hash.items()):
        if len(paths) < 2:
            continue
        classes = sorted({path.relative_to(raw_dir).parts[0] for path in paths})
        if len(classes) > 1:
            conflicting_groups.append(
                {
                    "sha256": digest,
                    "classes": classes,
                    "files": [path.relative_to(root).as_posix() for path in paths],
                }
            )
            for path in paths:
                path.unlink()
                conflicting_files_removed += 1
            continue

        for duplicate in paths[1:]:
            duplicate.unlink()
            same_class_removed += 1

    final_counts = {
        class_info["folder"]: len(iter_images(raw_dir / class_info["folder"]))
        for class_info in CLASSES
    }
    report = {
        "policy": (
            "Keep one byte-identical image within a class; remove every copy when "
            "the same image has conflicting class labels."
        ),
        "unique_hashes_before_cleanup": len(files_by_hash),
        "same_class_duplicate_files_removed": same_class_removed,
        "conflicting_label_groups_removed": len(conflicting_groups),
        "conflicting_label_files_removed": conflicting_files_removed,
        "final_class_counts": final_counts,
        "conflicting_groups": conflicting_groups,
    }
    report_path = root / "reports/metrics/raw_deduplication.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    return report


def clean_raw_filename(root: Path, class_folder: str, source: Path, image_path: Path) -> str:
    relative_image = image_path.relative_to(root)
    relative_source = source.as_posix()
    digest = hashlib.sha1(relative_image.as_posix().encode("utf-8")).hexdigest()[:10]
    source_slug = slugify(relative_source)
    stem_slug = slugify(image_path.stem)
    return f"{class_folder}_{source_slug}_{stem_slug}_{digest}{image_path.suffix.lower()}"


def stage_raw_data(
    root: Path,
    raw_dir: Path,
    rebuild: bool,
    include_pregenerated_augmentation: bool,
) -> dict[str, int]:
    if rebuild:
        for class_info in CLASSES:
            remove_generated_dir(raw_dir / class_info["folder"], root)

    staged_counts: dict[str, int] = {}
    for class_info in CLASSES:
        class_folder = class_info["folder"]
        target_class_dir = raw_dir / class_folder
        target_class_dir.mkdir(parents=True, exist_ok=True)
        count = 0

        for source in class_info["sources"]:
            if (
                source in PREGENERATED_AUGMENTATION_SOURCES
                and not include_pregenerated_augmentation
            ):
                continue
            absolute_source = root / source
            if not absolute_source.exists():
                print(f"Warning: missing source folder {source.as_posix()}")
                continue

            for image_path in iter_images(absolute_source):
                target_name = clean_raw_filename(root, class_folder, source, image_path)
                shutil.copy2(image_path, target_class_dir / target_name)
                count += 1

        staged_counts[class_folder] = count

    deduplication = deduplicate_staged_data(root, raw_dir)
    final_counts = deduplication["final_class_counts"]
    if not isinstance(final_counts, dict):
        raise TypeError("Unexpected deduplication report format.")
    return {str(key): int(value) for key, value in final_counts.items()}


def split_files(files: list[Path], train_ratio: float, val_ratio: float) -> dict[str, list[Path]]:
    total = len(files)
    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)

    return {
        "train": files[:train_count],
        "val": files[train_count : train_count + val_count],
        "test": files[train_count + val_count :],
    }


def create_splits(
    root: Path,
    raw_dir: Path,
    split_root: Path,
    train_ratio: float,
    val_ratio: float,
    seed: int,
    link_mode: str,
    rebuild: bool,
) -> dict[str, dict[str, int]]:
    if rebuild:
        for split in ("train", "val", "test"):
            for class_info in CLASSES:
                remove_generated_dir(split_root / split / class_info["folder"], root)

    rng = random.Random(seed)
    summary: dict[str, dict[str, int]] = {}

    for class_info in CLASSES:
        class_folder = class_info["folder"]
        raw_class_dir = raw_dir / class_folder
        files = iter_images(raw_class_dir)
        rng.shuffle(files)
        split_map = split_files(files, train_ratio, val_ratio)

        summary[class_folder] = {}
        for split, split_files_list in split_map.items():
            target_class_dir = split_root / split / class_folder
            target_class_dir.mkdir(parents=True, exist_ok=True)
            for source_file in split_files_list:
                target_file = target_class_dir / source_file.name
                copy_file(source_file, target_file, link_mode=link_mode)
            summary[class_folder][split] = len(split_files_list)

    return summary


def save_metadata(root: Path, split_summary: dict[str, dict[str, int]], seed: int) -> None:
    processed_dir = root / "data/processed"
    metrics_dir = root / "reports/metrics"
    processed_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    class_metadata = [
        {"folder": class_info["folder"], "display": class_info["display"]}
        for class_info in CLASSES
    ]
    with (processed_dir / "class_names.json").open("w", encoding="utf-8") as file:
        json.dump(class_metadata, file, indent=2)

    json_summary = {
        "seed": seed,
        "class_order": class_metadata,
        "splits": split_summary,
    }
    with (metrics_dir / "split_summary.json").open("w", encoding="utf-8") as file:
        json.dump(json_summary, file, indent=2)

    with (metrics_dir / "split_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=["class_folder", "train", "val", "test", "total"]
        )
        writer.writeheader()
        for class_folder, counts in split_summary.items():
            writer.writerow(
                {
                    "class_folder": class_folder,
                    "train": counts.get("train", 0),
                    "val": counts.get("val", 0),
                    "test": counts.get("test", 0),
                    "total": sum(counts.values()),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage clean class folders and create stratified splits."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--link-mode", choices=["copy", "hardlink"], default="copy")
    parser.add_argument("--skip-raw", action="store_true")
    parser.add_argument("--skip-split", action="store_true")
    parser.add_argument(
        "--include-pregenerated-augmentation",
        action="store_true",
        help=(
            "Include known preview augmentation folders. Excluded by default "
            "because their parent-image IDs are unavailable for grouped splitting."
        ),
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Remove generated class folders inside data/raw, data/train, data/val, and data/test first.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    raw_dir = (root / args.raw_dir).resolve()
    train_ratio = args.train_ratio
    val_ratio = args.val_ratio
    test_ratio = 1.0 - train_ratio - val_ratio

    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise ValueError("Train, validation, and test ratios must all be positive.")

    if not args.skip_raw:
        staged_counts = stage_raw_data(
            root,
            raw_dir,
            rebuild=args.rebuild,
            include_pregenerated_augmentation=(
                args.include_pregenerated_augmentation
            ),
        )
        print("Raw staging complete:")
        for class_folder, count in staged_counts.items():
            print(f"  {class_folder}: {count}")

    split_summary: dict[str, dict[str, int]] = {}
    if not args.skip_split:
        split_summary = create_splits(
            root=root,
            raw_dir=raw_dir,
            split_root=root / "data",
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=args.seed,
            link_mode=args.link_mode,
            rebuild=args.rebuild,
        )
        save_metadata(root, split_summary, seed=args.seed)
        print("Split creation complete:")
        for class_folder, counts in split_summary.items():
            print(
                f"  {class_folder}: train={counts['train']}, "
                f"val={counts['val']}, test={counts['test']}"
            )


if __name__ == "__main__":
    main()
