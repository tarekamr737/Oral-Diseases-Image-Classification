from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find byte-identical images that occur in multiple data splits."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/metrics/split_leakage_audit.json"),
    )
    args = parser.parse_args()
    root = args.root.resolve()

    files_by_hash: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    split_counts: dict[str, int] = {}
    for split in SPLITS:
        split_root = root / "data" / split
        files = sorted(
            path
            for path in split_root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        split_counts[split] = len(files)
        for path in files:
            files_by_hash[sha256(path)].append((split, path))

    cross_split_groups = []
    for digest, entries in files_by_hash.items():
        entry_splits = {split for split, _ in entries}
        if len(entry_splits) <= 1:
            continue
        cross_split_groups.append(
            {
                "sha256": digest,
                "files": [
                    {
                        "split": split,
                        "path": path.relative_to(root).as_posix(),
                    }
                    for split, path in entries
                ],
            }
        )

    result = {
        "split_counts": split_counts,
        "unique_content_hashes": len(files_by_hash),
        "cross_split_duplicate_groups": len(cross_split_groups),
        "cross_split_duplicates": cross_split_groups,
        "scope_note": (
            "This detects byte-identical files. Known pre-generated augmentation "
            "folders are excluded by default during preparation because source "
            "image IDs are unavailable."
        ),
    }
    output_path = (root / args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    print(f"Checked {sum(split_counts.values())} images.")
    print(f"Cross-split duplicate groups: {len(cross_split_groups)}")
    print(f"Report: {output_path}")
    if cross_split_groups:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
