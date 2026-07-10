from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any


DEFAULT_CLASS_METADATA = [
    {"folder": "Caries", "display": "Caries"},
    {"folder": "Calculus", "display": "Calculus"},
    {"folder": "Gingivitis", "display": "Gingivitis"},
    {"folder": "Tooth_Discoloration", "display": "Tooth Discoloration"},
    {"folder": "Ulcers", "display": "Ulcers"},
    {"folder": "Hypodontia", "display": "Hypodontia"},
]


def load_class_metadata(root: Path) -> list[dict[str, str]]:
    metadata_path = root / "data/processed/class_names.json"
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as file:
            return json.load(file)
    return DEFAULT_CLASS_METADATA


def class_folders(class_metadata: list[dict[str, str]]) -> list[str]:
    return [item["folder"] for item in class_metadata]


def display_names(class_metadata: list[dict[str, str]]) -> list[str]:
    return [item["display"] for item in class_metadata]


def compute_class_weights(
    root: Path,
    class_metadata: list[dict[str, str]],
    power: float = 0.5,
) -> dict[int, float]:
    if not 0.0 <= power <= 1.0:
        raise ValueError("Class-weight power must be between 0 and 1.")
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    counts = []
    for folder in class_folders(class_metadata):
        class_dir = root / "data/train" / folder
        count = sum(
            1
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in image_extensions
        )
        if count == 0:
            raise ValueError(f"No training images found for class {folder}.")
        counts.append(count)

    total = sum(counts)
    class_count = len(counts)
    return {
        index: math.pow(total / (class_count * count), power)
        for index, count in enumerate(counts)
    }


def set_global_seed(seed: int) -> None:
    import numpy as np
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_image_datasets(
    root: Path,
    class_metadata: list[dict[str, str]],
    image_size: tuple[int, int],
    batch_size: int,
    seed: int,
) -> tuple[Any, Any, Any]:
    import tensorflow as tf

    folders = class_folders(class_metadata)
    common_kwargs = {
        "labels": "inferred",
        "label_mode": "int",
        "class_names": folders,
        "image_size": image_size,
        "batch_size": batch_size,
    }

    train_ds = tf.keras.utils.image_dataset_from_directory(
        root / "data/train",
        shuffle=True,
        seed=seed,
        **common_kwargs,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        root / "data/val",
        shuffle=False,
        **common_kwargs,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        root / "data/test",
        shuffle=False,
        **common_kwargs,
    )

    autotune = tf.data.AUTOTUNE
    return (
        train_ds.prefetch(autotune),
        val_ds.prefetch(autotune),
        test_ds.prefetch(autotune),
    )


def build_light_augmentation(seed: int) -> Any:
    from tensorflow import keras
    from tensorflow.keras import layers

    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=seed),
            layers.RandomRotation(0.05, seed=seed),
            layers.RandomZoom(0.08, seed=seed),
            layers.RandomContrast(0.10, seed=seed),
        ],
        name="light_augmentation",
    )


def save_training_curves(history: Any, figures_dir: Path, model_name: str) -> None:
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    history_dict = history.history

    for metric, ylabel, output_name in [
        ("accuracy", "Accuracy", f"{model_name}_accuracy.png"),
        ("loss", "Loss", f"{model_name}_loss.png"),
    ]:
        val_metric = f"val_{metric}"
        plt.figure(figsize=(8, 5))
        plt.plot(history_dict.get(metric, []), label=f"train_{metric}")
        if val_metric in history_dict:
            plt.plot(history_dict[val_metric], label=val_metric)
        plt.title(f"{model_name} {ylabel}")
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.legend()
        plt.tight_layout()
        plt.savefig(figures_dir / output_name, dpi=180)
        plt.close()


def save_history_json(history: Any, output_path: Path) -> None:
    serializable = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(serializable, output_path)


def evaluate_classifier(
    model: Any,
    test_ds: Any,
    class_names: list[str],
    figures_dir: Path,
    model_name: str,
) -> dict[str, Any]:
    import numpy as np
    import seaborn as sns
    from matplotlib import pyplot as plt
    from sklearn.metrics import classification_report, confusion_matrix

    y_true: list[int] = []
    probability_batches = []

    start_time = time.perf_counter()
    for images, labels in test_ds:
        probability_batches.append(model.predict(images, verbose=0))
        y_true.extend(labels.numpy().tolist())
    inference_seconds = time.perf_counter() - start_time

    probabilities = np.concatenate(probability_batches, axis=0)
    y_pred = probabilities.argmax(axis=1)
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
    )

    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 7))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"{model_name} Confusion Matrix")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(figures_dir / f"{model_name}_confusion_matrix.png", dpi=180)
    plt.close()

    return {
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "inference_time_seconds": inference_seconds,
        "average_inference_time_ms": (
            inference_seconds / max(len(y_true), 1)
        )
        * 1000.0,
    }


def model_size_mb(model_path: Path) -> float | None:
    if not model_path.exists():
        return None
    return round(model_path.stat().st_size / (1024 * 1024), 3)


def write_json(data: Any, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
