from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from train_custom_cnn import build_custom_cnn
from training_utils import build_image_datasets, load_class_metadata, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one custom-CNN training step without writing model artifacts."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache" / "matplotlib"))
    set_global_seed(args.seed)

    metadata = load_class_metadata(root)
    image_size = (args.image_size, args.image_size)
    train_ds, val_ds, _ = build_image_datasets(
        root=root,
        class_metadata=metadata,
        image_size=image_size,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    model = build_custom_cnn(
        image_size=image_size,
        num_classes=len(metadata),
        learning_rate=1e-3,
        dropout_rate=0.4,
        use_augmentation=True,
        seed=args.seed,
    )

    train_images, train_labels = next(iter(train_ds))
    val_images, val_labels = next(iter(val_ds))

    start = time.perf_counter()
    train_metrics = model.train_on_batch(train_images, train_labels, return_dict=True)
    train_seconds = time.perf_counter() - start
    val_metrics = model.test_on_batch(val_images, val_labels, return_dict=True)
    probabilities = model.predict(val_images, verbose=0)

    if probabilities.shape != (len(val_images), len(metadata)):
        raise RuntimeError(f"Unexpected prediction shape: {probabilities.shape}")

    print("Training smoke test passed.")
    print(f"Parameters: {model.count_params():,}")
    print(f"One batch training time: {train_seconds:.2f} seconds")
    print(f"Train metrics: {train_metrics}")
    print(f"Validation metrics: {val_metrics}")
    print(f"Prediction shape: {probabilities.shape}")


if __name__ == "__main__":
    main()
