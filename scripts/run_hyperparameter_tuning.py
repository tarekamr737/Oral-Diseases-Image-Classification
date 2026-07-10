from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from training_utils import (
    class_folders,
    display_names,
    evaluate_classifier,
    load_class_metadata,
    model_size_mb,
    set_global_seed,
    write_json,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PRETRAINED_MODELS = {"mobilenetv2", "resnet50", "efficientnetb0"}
MODEL_LABELS = {
    "custom_cnn": "Custom CNN",
    "mobilenetv2": "MobileNetV2",
    "resnet50": "ResNet50",
    "efficientnetb0": "EfficientNetB0",
}


@dataclass(frozen=True)
class ImageRecord:
    path: str
    label: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a bounded random-search hyperparameter tuning pass using "
            "validation macro F1 for model selection."
        )
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--models",
        nargs="+",
        default=["custom_cnn", "mobilenetv2", "resnet50", "efficientnetb0"],
        choices=sorted(MODEL_LABELS),
    )
    parser.add_argument("--trials-per-model", type=int, default=3)
    parser.add_argument("--tune-head-epochs", type=int, default=3)
    parser.add_argument("--tune-fine-epochs", type=int, default=1)
    parser.add_argument("--final-head-epochs", type=int, default=5)
    parser.add_argument("--final-fine-epochs", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--max-train-samples-per-class",
        type=int,
        default=0,
        help="Optional per-class cap for the search stage only. 0 uses all training images.",
    )
    parser.add_argument(
        "--max-val-samples-per-class",
        type=int,
        default=0,
        help="Optional per-class cap for the search stage only. 0 uses all validation images.",
    )
    parser.add_argument(
        "--keep-trial-models",
        action="store_true",
        help="Keep each trial checkpoint. By default only final tuned checkpoints are retained.",
    )
    return parser.parse_args()


def list_records(
    split_dir: Path,
    folders: list[str],
    per_class_limit: int,
    seed: int,
) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    rng = random.Random(seed)
    for label, folder in enumerate(folders):
        paths = sorted(
            str(path)
            for path in (split_dir / folder).rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if per_class_limit and len(paths) > per_class_limit:
            paths = sorted(rng.sample(paths, per_class_limit))
        records.extend(ImageRecord(path=path, label=label) for path in paths)
    return records


def make_dataset(
    records: list[ImageRecord],
    image_size: tuple[int, int],
    batch_size: int,
    shuffle: bool,
    seed: int,
):
    import tensorflow as tf

    paths = [record.path for record in records]
    labels = [record.label for record in records]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(records),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    def load_image(path, label):
        image_bytes = tf.io.read_file(path)
        image = tf.io.decode_image(
            image_bytes,
            channels=3,
            expand_animations=False,
        )
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, image_size, antialias=True)
        return tf.cast(image, tf.float32), label

    return (
        dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )


def class_weights_from_records(
    records: list[ImageRecord],
    num_classes: int,
    power: float,
) -> dict[int, float] | None:
    if power <= 0:
        return None
    counts = [0] * num_classes
    for record in records:
        counts[record.label] += 1
    total = sum(counts)
    return {
        index: (total / (num_classes * max(count, 1))) ** power
        for index, count in enumerate(counts)
    }


def build_augmentation(strength: str, seed: int):
    from tensorflow import keras
    from tensorflow.keras import layers

    if strength == "none":
        return None
    if strength == "light":
        rotation, zoom, contrast = 0.04, 0.06, 0.08
    elif strength == "medium":
        rotation, zoom, contrast = 0.08, 0.10, 0.12
    else:
        raise ValueError(f"Unsupported augmentation strength: {strength}")
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=seed),
            layers.RandomRotation(rotation, seed=seed),
            layers.RandomZoom(zoom, seed=seed),
            layers.RandomContrast(contrast, seed=seed),
        ],
        name=f"{strength}_augmentation",
    )


def make_optimizer(name: str, learning_rate: float):
    from tensorflow import keras

    if name == "adam":
        return keras.optimizers.Adam(learning_rate=learning_rate)
    if name == "rmsprop":
        return keras.optimizers.RMSprop(learning_rate=learning_rate)
    raise ValueError(f"Unsupported optimizer: {name}")


def compile_model(model, optimizer_name: str, learning_rate: float) -> None:
    model.compile(
        optimizer=make_optimizer(optimizer_name, learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def build_custom_cnn(
    image_size: tuple[int, int],
    num_classes: int,
    hp: dict[str, Any],
    seed: int,
):
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=(image_size[0], image_size[1], 3))
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(inputs)
    augmentation = build_augmentation(hp["augmentation_strength"], seed)
    if augmentation is not None:
        x = augmentation(x)

    width = hp["cnn_width"]
    stem_filters = max(16, int(32 * width))
    x = layers.Conv2D(
        stem_filters,
        3,
        strides=2,
        padding="same",
        use_bias=False,
        name="stem_conv",
    )(x)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.Activation("relu", name="stem_relu")(x)

    for filters, block_dropout in [
        (max(32, int(64 * width)), 0.10),
        (max(64, int(128 * width)), 0.15),
        (max(128, int(256 * width)), 0.20),
    ]:
        x = layers.SeparableConv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(block_dropout)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(hp["dense_units"], activation="relu")(x)
    x = layers.Dropout(hp["dropout_rate"])(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="tuned_custom_cnn")


def build_pretrained_model(
    model_key: str,
    image_size: tuple[int, int],
    num_classes: int,
    hp: dict[str, Any],
    seed: int,
):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    input_shape = (image_size[0], image_size[1], 3)
    inputs = keras.Input(shape=input_shape)
    x = inputs
    augmentation = build_augmentation(hp["augmentation_strength"], seed)
    if augmentation is not None:
        x = augmentation(x)

    if model_key == "mobilenetv2":
        x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="preprocess")(x)
        base_model = keras.applications.MobileNetV2(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
        )
    elif model_key == "resnet50":
        x = layers.Lambda(
            tf.keras.applications.resnet50.preprocess_input,
            name="preprocess",
        )(x)
        base_model = keras.applications.ResNet50(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
        )
    elif model_key == "efficientnetb0":
        base_model = keras.applications.EfficientNetB0(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
        )
    else:
        raise ValueError(f"Unsupported model key: {model_key}")

    base_model.trainable = False
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    if hp["dense_units"] > 0:
        x = layers.Dense(hp["dense_units"], activation="relu")(x)
    x = layers.Dropout(hp["dropout_rate"])(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name=f"tuned_{model_key}")
    return model, base_model.name


def load_model(path: Path, model_key: str):
    import tensorflow as tf
    from tensorflow import keras

    custom_objects = {}
    if model_key == "resnet50":
        custom_objects["preprocess_input"] = (
            tf.keras.applications.resnet50.preprocess_input
        )
    return keras.models.load_model(path, custom_objects=custom_objects)


def validation_macro_f1(model, dataset, num_classes: int) -> float:
    import numpy as np
    from sklearn.metrics import f1_score

    y_true: list[int] = []
    probability_batches = []
    for images, labels in dataset:
        probability_batches.append(model.predict(images, verbose=0))
        y_true.extend(labels.numpy().tolist())
    probabilities = np.concatenate(probability_batches, axis=0)
    predictions = probabilities.argmax(axis=1)
    return float(
        f1_score(
            y_true,
            predictions,
            labels=list(range(num_classes)),
            average="macro",
            zero_division=0,
        )
    )


def macro_f1_callback(val_ds, num_classes: int):
    from tensorflow import keras

    class ValidationMacroF1(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            score = validation_macro_f1(self.model, val_ds, num_classes)
            if logs is not None:
                logs["val_macro_f1"] = score
            print(f" - val_macro_f1: {score:.4f}")

    return ValidationMacroF1()


def callbacks_for(val_ds, num_classes: int, checkpoint: Path, patience: int):
    from tensorflow import keras

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    return [
        macro_f1_callback(val_ds, num_classes),
        keras.callbacks.EarlyStopping(
            monitor="val_macro_f1",
            mode="max",
            patience=patience,
            restore_best_weights=True,
        ),
        keras.callbacks.ModelCheckpoint(
            checkpoint,
            monitor="val_macro_f1",
            mode="max",
            save_best_only=True,
        ),
    ]


def train_candidate(
    model_key: str,
    hp: dict[str, Any],
    train_ds,
    val_ds,
    num_classes: int,
    image_size: tuple[int, int],
    checkpoint_prefix: Path,
    head_epochs: int,
    fine_epochs: int,
    seed: int,
    class_weights: dict[int, float] | None,
) -> tuple[Path, dict[str, Any]]:
    from tensorflow import keras

    if model_key == "custom_cnn":
        model = build_custom_cnn(image_size, num_classes, hp, seed)
        compile_model(model, hp["optimizer"], hp["learning_rate"])
        checkpoint = checkpoint_prefix.with_name(
            f"{checkpoint_prefix.name}_best.keras"
        )
        start = time.perf_counter()
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=head_epochs,
            callbacks=callbacks_for(val_ds, num_classes, checkpoint, patience=2),
            class_weight=class_weights,
            verbose=2,
        )
        seconds = time.perf_counter() - start
        best_f1 = max(history.history.get("val_macro_f1", [0.0]))
        return checkpoint, {
            "selected_stage": "single_stage",
            "validation_macro_f1": float(best_f1),
            "validation_accuracy": float(max(history.history.get("val_accuracy", [0.0]))),
            "validation_loss": float(min(history.history.get("val_loss", [0.0]))),
            "epochs_trained": len(history.history.get("loss", [])),
            "training_time_seconds": seconds,
        }

    model, base_model_name = build_pretrained_model(
        model_key,
        image_size,
        num_classes,
        hp,
        seed,
    )
    head_checkpoint = checkpoint_prefix.with_name(
        f"{checkpoint_prefix.name}_head_best.keras"
    )
    fine_checkpoint = checkpoint_prefix.with_name(
        f"{checkpoint_prefix.name}_fine_best.keras"
    )
    start = time.perf_counter()
    compile_model(model, hp["optimizer"], hp["head_learning_rate"])
    head_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=head_epochs,
        callbacks=callbacks_for(val_ds, num_classes, head_checkpoint, patience=2),
        class_weight=class_weights,
        verbose=2,
    )
    head_best_f1 = max(head_history.history.get("val_macro_f1", [0.0]))

    fine_best_f1 = -1.0
    fine_history = None
    selected_checkpoint = head_checkpoint
    selected_stage = "head"
    if fine_epochs > 0:
        model = load_model(head_checkpoint, model_key)
        base_model = next(
            layer for layer in model.layers if layer.name == base_model_name
        )
        base_model.trainable = True
        freeze_until = max(len(base_model.layers) - hp["fine_tune_layers"], 0)
        for layer in base_model.layers[:freeze_until]:
            layer.trainable = False
        for layer in base_model.layers[freeze_until:]:
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False

        compile_model(model, hp["optimizer"], hp["fine_learning_rate"])
        fine_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_epochs,
            callbacks=callbacks_for(
                val_ds,
                num_classes,
                fine_checkpoint,
                patience=1,
            ),
            class_weight=class_weights,
            verbose=2,
        )
        fine_best_f1 = max(fine_history.history.get("val_macro_f1", [0.0]))
        if fine_best_f1 > head_best_f1:
            selected_checkpoint = fine_checkpoint
            selected_stage = "fine_tuned"

    seconds = time.perf_counter() - start
    return selected_checkpoint, {
        "selected_stage": selected_stage,
        "validation_macro_f1": float(max(head_best_f1, fine_best_f1)),
        "head_best_validation_macro_f1": float(head_best_f1),
        "fine_best_validation_macro_f1": float(fine_best_f1),
        "validation_accuracy": float(max(head_history.history.get("val_accuracy", [0.0]))),
        "validation_loss": float(min(head_history.history.get("val_loss", [0.0]))),
        "head_epochs_trained": len(head_history.history.get("loss", [])),
        "fine_epochs_trained": (
            len(fine_history.history.get("loss", [])) if fine_history else 0
        ),
        "training_time_seconds": seconds,
    }


def search_space(model_key: str) -> list[dict[str, Any]]:
    if model_key == "custom_cnn":
        grid = {
            "batch_size": [16, 32],
            "learning_rate": [1e-3, 5e-4, 3e-4],
            "dropout_rate": [0.25, 0.40, 0.50],
            "dense_units": [64, 128, 256],
            "optimizer": ["adam", "rmsprop"],
            "class_weight_power": [0.0, 0.5, 0.75],
            "augmentation_strength": ["none", "light", "medium"],
            "cnn_width": [0.75, 1.0],
            "input_image_size": [224],
        }
    else:
        grid = {
            "batch_size": [16, 32],
            "head_learning_rate": [1e-3, 5e-4, 3e-4],
            "fine_learning_rate": [3e-5, 1e-5],
            "dropout_rate": [0.20, 0.30, 0.45],
            "dense_units": [0, 128, 256],
            "optimizer": ["adam", "rmsprop"],
            "class_weight_power": [0.0, 0.5],
            "augmentation_strength": ["none", "light"],
            "fine_tune_layers": [10, 20, 40],
            "input_image_size": [224],
        }
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[key] for key in keys))]


def sample_candidates(
    model_key: str,
    trials_per_model: int,
    seed: int,
) -> list[dict[str, Any]]:
    candidates = search_space(model_key)
    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[: min(trials_per_model, len(candidates))]


def clean_trial_checkpoints(tuning_dir: Path, keep_trial_models: bool) -> None:
    if keep_trial_models:
        return
    for path in tuning_dir.glob("trial_*_best.keras"):
        path.unlink(missing_ok=True)
    for path in tuning_dir.glob("trial_*_head_best.keras"):
        path.unlink(missing_ok=True)
    for path in tuning_dir.glob("trial_*_fine_best.keras"):
        path.unlink(missing_ok=True)


def evaluate_tuned_model(
    model_key: str,
    model_path: Path,
    test_ds,
    class_names: list[str],
    figures_dir: Path,
) -> dict[str, Any]:
    model = load_model(model_path, model_key)
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    evaluation = evaluate_classifier(
        model=model,
        test_ds=test_ds,
        class_names=class_names,
        figures_dir=figures_dir,
        model_name=f"{model_key}_tuned",
    )
    report = evaluation["classification_report"]
    return {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "weighted_precision": float(report["weighted avg"]["precision"]),
        "weighted_recall": float(report["weighted avg"]["recall"]),
        "weighted_f1_score": float(report["weighted avg"]["f1-score"]),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1_score": float(report["macro avg"]["f1-score"]),
        "inference_time_seconds": evaluation["inference_time_seconds"],
        "average_inference_time_ms": evaluation["average_inference_time_ms"],
        "model_size_mb": model_size_mb(model_path),
        "classification_report": report,
        "confusion_matrix": evaluation["confusion_matrix"],
    }


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache" / "matplotlib"))
    os.environ.setdefault("KERAS_HOME", str(root / ".cache" / "keras"))
    set_global_seed(args.seed)

    image_size = (args.image_size, args.image_size)
    metadata = load_class_metadata(root)
    folders = class_folders(metadata)
    class_names = display_names(metadata)
    num_classes = len(class_names)
    metrics_dir = root / "reports/metrics"
    tuning_metrics_dir = metrics_dir / "tuning"
    figures_dir = root / "reports/figures"
    models_dir = root / "models/tuning"
    tuning_metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    full_train_records = list_records(root / "data/train", folders, 0, args.seed)
    full_val_records = list_records(root / "data/val", folders, 0, args.seed)
    full_test_records = list_records(root / "data/test", folders, 0, args.seed)
    tune_train_records = list_records(
        root / "data/train",
        folders,
        args.max_train_samples_per_class,
        args.seed,
    )
    tune_val_records = list_records(
        root / "data/val",
        folders,
        args.max_val_samples_per_class,
        args.seed + 1,
    )

    trial_rows: list[dict[str, Any]] = []
    final_rows: list[dict[str, Any]] = []
    best_hyperparameters: dict[str, Any] = {
        "tuning_method": "bounded deterministic random search",
        "selection_metric": "validation_macro_f1",
        "test_set_usage": "reserved for final tuned-model evaluation only",
        "search_stage_sample_caps": {
            "max_train_samples_per_class": args.max_train_samples_per_class or None,
            "max_val_samples_per_class": args.max_val_samples_per_class or None,
        },
        "models": {},
    }

    for model_index, model_key in enumerate(args.models):
        print(f"\n=== Tuning {MODEL_LABELS[model_key]} ===")
        tuning_dir = models_dir / model_key
        tuning_dir.mkdir(parents=True, exist_ok=True)
        candidates = sample_candidates(
            model_key,
            args.trials_per_model,
            args.seed + model_index * 997,
        )
        model_trial_rows = []

        for trial_index, hp in enumerate(candidates, start=1):
            print(f"\n--- {model_key} trial {trial_index}/{len(candidates)} ---")
            print(json.dumps(hp, indent=2))
            batch_size = int(hp["batch_size"])
            train_records = tune_train_records
            val_records = tune_val_records
            train_ds = make_dataset(
                train_records,
                image_size,
                batch_size,
                shuffle=True,
                seed=args.seed + trial_index,
            )
            val_ds = make_dataset(
                val_records,
                image_size,
                batch_size,
                shuffle=False,
                seed=args.seed,
            )
            class_weights = class_weights_from_records(
                train_records,
                num_classes,
                float(hp["class_weight_power"]),
            )
            checkpoint_prefix = tuning_dir / f"trial_{trial_index:02d}"
            checkpoint, trial_metrics = train_candidate(
                model_key=model_key,
                hp=hp,
                train_ds=train_ds,
                val_ds=val_ds,
                num_classes=num_classes,
                image_size=image_size,
                checkpoint_prefix=checkpoint_prefix,
                head_epochs=args.tune_head_epochs,
                fine_epochs=(
                    0 if model_key == "custom_cnn" else args.tune_fine_epochs
                ),
                seed=args.seed + trial_index,
                class_weights=class_weights,
            )
            row = {
                "model_key": model_key,
                "model": MODEL_LABELS[model_key],
                "trial": trial_index,
                "checkpoint_path": str(checkpoint),
                **hp,
                **trial_metrics,
            }
            trial_rows.append(row)
            model_trial_rows.append(row)

        best_trial = max(
            model_trial_rows,
            key=lambda row: (
                row["validation_macro_f1"],
                row.get("validation_accuracy", 0.0),
            ),
        )
        best_hp = {
            key: best_trial[key]
            for key in search_space(model_key)[0]
            if key in best_trial
        }
        print(
            f"\nBest {model_key} trial: {best_trial['trial']} "
            f"val_macro_f1={best_trial['validation_macro_f1']:.4f}"
        )

        final_batch_size = int(best_hp["batch_size"])
        final_train_ds = make_dataset(
            full_train_records,
            image_size,
            final_batch_size,
            shuffle=True,
            seed=args.seed + 1000 + model_index,
        )
        final_val_ds = make_dataset(
            full_val_records,
            image_size,
            final_batch_size,
            shuffle=False,
            seed=args.seed,
        )
        final_test_ds = make_dataset(
            full_test_records,
            image_size,
            final_batch_size,
            shuffle=False,
            seed=args.seed,
        )
        final_class_weights = class_weights_from_records(
            full_train_records,
            num_classes,
            float(best_hp["class_weight_power"]),
        )
        final_checkpoint_prefix = tuning_dir / f"{model_key}_tuned"
        selected_checkpoint, final_train_metrics = train_candidate(
            model_key=model_key,
            hp=best_hp,
            train_ds=final_train_ds,
            val_ds=final_val_ds,
            num_classes=num_classes,
            image_size=image_size,
            checkpoint_prefix=final_checkpoint_prefix,
            head_epochs=args.final_head_epochs,
            fine_epochs=(
                0 if model_key == "custom_cnn" else args.final_fine_epochs
            ),
            seed=args.seed + 2000 + model_index,
            class_weights=final_class_weights,
        )
        final_model_path = tuning_dir / f"{model_key}_tuned_best.keras"
        if selected_checkpoint.resolve() != final_model_path.resolve():
            shutil.copy2(selected_checkpoint, final_model_path)
        eval_metrics = evaluate_tuned_model(
            model_key,
            final_model_path,
            final_test_ds,
            class_names,
            figures_dir,
        )
        final_metrics = {
            "model": f"{MODEL_LABELS[model_key]} tuned",
            "base_model": MODEL_LABELS[model_key],
            "model_key": f"{model_key}_tuned",
            "class_names": class_names,
            "image_size": list(image_size),
            "tuning_method": "bounded deterministic random search",
            "selection_metric": "validation_macro_f1",
            "best_hyperparameters": best_hp,
            "best_trial": int(best_trial["trial"]),
            "best_trial_validation_macro_f1": float(
                best_trial["validation_macro_f1"]
            ),
            "search_trials": len(model_trial_rows),
            "search_space_size": len(search_space(model_key)),
            "search_stage_sample_caps": best_hyperparameters[
                "search_stage_sample_caps"
            ],
            "final_training": final_train_metrics,
            "final_model_path": str(final_model_path),
            **eval_metrics,
        }
        metrics_path = tuning_metrics_dir / f"{model_key}_tuned_metrics.json"
        write_json(final_metrics, metrics_path)

        with (tuning_dir / f"{model_key}_tuned_summary.txt").open(
            "w",
            encoding="utf-8",
        ) as file:
            load_model(final_model_path, model_key).summary(
                print_fn=lambda line: file.write(line + "\n")
            )

        final_row = {
            "model_key": f"{model_key}_tuned",
            "model": f"{MODEL_LABELS[model_key]} tuned",
            "base_model_key": model_key,
            "accuracy": eval_metrics["test_accuracy"],
            "macro_precision": eval_metrics["macro_precision"],
            "macro_recall": eval_metrics["macro_recall"],
            "macro_f1_score": eval_metrics["macro_f1_score"],
            "weighted_precision": eval_metrics["weighted_precision"],
            "weighted_recall": eval_metrics["weighted_recall"],
            "weighted_f1_score": eval_metrics["weighted_f1_score"],
            "average_inference_time_ms": eval_metrics["average_inference_time_ms"],
            "model_size_mb": eval_metrics["model_size_mb"],
            "model_path": str(final_model_path),
            "metrics_path": str(metrics_path),
            "best_trial": int(best_trial["trial"]),
            "best_trial_validation_macro_f1": float(
                best_trial["validation_macro_f1"]
            ),
        }
        final_rows.append(final_row)
        best_hyperparameters["models"][model_key] = {
            "best_trial": int(best_trial["trial"]),
            "validation_macro_f1": float(best_trial["validation_macro_f1"]),
            "hyperparameters": best_hp,
            "tuned_metrics_path": str(metrics_path),
            "tuned_model_path": str(final_model_path),
        }
        clean_trial_checkpoints(tuning_dir, args.keep_trial_models)

    pd.DataFrame(trial_rows).to_csv(
        metrics_dir / "tuning_results.csv",
        index=False,
    )
    pd.DataFrame(final_rows).sort_values(
        ["macro_f1_score", "accuracy"],
        ascending=False,
    ).to_csv(metrics_dir / "tuned_model_comparison.csv", index=False)
    write_json(best_hyperparameters, metrics_dir / "best_hyperparameters.json")

    print("\nHyperparameter tuning complete.")
    print(f"Trial log: {metrics_dir / 'tuning_results.csv'}")
    print(f"Tuned comparison: {metrics_dir / 'tuned_model_comparison.csv'}")
    print(f"Best hyperparameters: {metrics_dir / 'best_hyperparameters.json'}")


if __name__ == "__main__":
    main()
