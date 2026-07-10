from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

from training_utils import (
    build_image_datasets,
    build_light_augmentation,
    compute_class_weights,
    display_names,
    evaluate_classifier,
    load_class_metadata,
    model_size_mb,
    save_history_json,
    save_training_curves,
    set_global_seed,
    write_json,
)


MODEL_LABELS = {
    "mobilenetv2": "MobileNetV2",
    "resnet50": "ResNet50",
    "efficientnetb0": "EfficientNetB0",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and fine-tune an ImageNet-pretrained classifier."
    )
    parser.add_argument(
        "model", choices=sorted(MODEL_LABELS), help="Backbone to train."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--head-epochs", type=int, default=8)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--fine-tune-layers", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--head-learning-rate", type=float, default=1e-3)
    parser.add_argument("--fine-learning-rate", type=float, default=1e-5)
    parser.add_argument("--dropout-rate", type=float, default=0.3)
    parser.add_argument("--class-weight-power", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-fine-tune", action="store_true")
    parser.add_argument("--no-augmentation", action="store_true")
    return parser.parse_args()


def build_model(
    model_key: str,
    image_size: tuple[int, int],
    num_classes: int,
    dropout_rate: float,
    use_augmentation: bool,
    seed: int,
):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    input_shape = (image_size[0], image_size[1], 3)
    inputs = keras.Input(shape=input_shape)
    x = inputs
    if use_augmentation:
        x = build_light_augmentation(seed)(x)

    if model_key == "mobilenetv2":
        x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="preprocess")(x)
        base_model = keras.applications.MobileNetV2(
            include_top=False, weights="imagenet", input_shape=input_shape
        )
    elif model_key == "resnet50":
        x = layers.Lambda(
            tf.keras.applications.resnet50.preprocess_input,
            name="preprocess",
        )(x)
        base_model = keras.applications.ResNet50(
            include_top=False, weights="imagenet", input_shape=input_shape
        )
    else:
        base_model = keras.applications.EfficientNetB0(
            include_top=False, weights="imagenet", input_shape=input_shape
        )

    base_model.trainable = False
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name=f"{model_key}_classifier")
    return model, base_model


def compile_model(model, learning_rate: float) -> None:
    from tensorflow import keras

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def load_pretrained_checkpoint(path: Path, model_key: str):
    import tensorflow as tf
    from tensorflow import keras

    custom_objects = {}
    if model_key == "resnet50":
        custom_objects["preprocess_input"] = (
            tf.keras.applications.resnet50.preprocess_input
        )
    return keras.models.load_model(path, custom_objects=custom_objects)


def validation_macro_f1_callback(val_ds, num_classes: int):
    from tensorflow import keras

    class ValidationMacroF1(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            import numpy as np
            from sklearn.metrics import f1_score

            labels = []
            batches = []
            for images, batch_labels in val_ds:
                batches.append(self.model.predict(images, verbose=0))
                labels.extend(batch_labels.numpy().tolist())
            predictions = np.concatenate(batches, axis=0).argmax(axis=1)
            score = f1_score(
                labels,
                predictions,
                labels=list(range(num_classes)),
                average="macro",
                zero_division=0,
            )
            if logs is not None:
                logs["val_macro_f1"] = float(score)
            print(f" - val_macro_f1: {score:.4f}")

    return ValidationMacroF1()


def callbacks_for(val_ds, num_classes: int, checkpoint: Path):
    from tensorflow import keras

    return [
        validation_macro_f1_callback(val_ds, num_classes),
        keras.callbacks.EarlyStopping(
            monitor="val_macro_f1",
            mode="max",
            patience=4,
            restore_best_weights=True,
        ),
        keras.callbacks.ModelCheckpoint(
            checkpoint,
            monitor="val_macro_f1",
            mode="max",
            save_best_only=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=1e-7,
        ),
    ]


def combine_histories(*histories) -> dict[str, list[float]]:
    combined: dict[str, list[float]] = {}
    for history in histories:
        if history is None:
            continue
        for key, values in history.history.items():
            combined.setdefault(key, []).extend(float(value) for value in values)
    return combined


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache" / "matplotlib"))
    os.environ.setdefault("KERAS_HOME", str(root / ".cache" / "keras"))
    set_global_seed(args.seed)

    model_key = args.model
    model_label = MODEL_LABELS[model_key]
    image_size = (args.image_size, args.image_size)
    model_dir = root / "models/pretrained" / model_key
    metrics_dir = root / "reports/metrics"
    figures_dir = root / "reports/figures"
    model_dir.mkdir(parents=True, exist_ok=True)
    head_checkpoint = model_dir / f"{model_key}_head_best.keras"
    fine_checkpoint = model_dir / f"{model_key}_finetuned_best.keras"
    final_model_path = model_dir / f"{model_key}_best.keras"

    metadata = load_class_metadata(root)
    class_names = display_names(metadata)
    class_weights = compute_class_weights(
        root, metadata, power=args.class_weight_power
    )
    train_ds, val_ds, test_ds = build_image_datasets(
        root=root,
        class_metadata=metadata,
        image_size=image_size,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    model, base_model = build_model(
        model_key=model_key,
        image_size=image_size,
        num_classes=len(class_names),
        dropout_rate=args.dropout_rate,
        use_augmentation=not args.no_augmentation,
        seed=args.seed,
    )
    base_model_name = base_model.name

    start_time = time.perf_counter()
    compile_model(model, args.head_learning_rate)
    head_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.head_epochs,
        callbacks=callbacks_for(val_ds, len(class_names), head_checkpoint),
        class_weight=class_weights,
        verbose=2,
    )
    head_best_f1 = max(head_history.history.get("val_macro_f1", [0.0]))

    fine_history = None
    fine_best_f1 = -1.0
    if not args.skip_fine_tune and args.fine_tune_epochs > 0:
        from tensorflow import keras

        model = load_pretrained_checkpoint(head_checkpoint, model_key)
        base_model = next(
            layer for layer in model.layers if layer.name == base_model_name
        )
        base_model.trainable = True
        freeze_until = max(len(base_model.layers) - args.fine_tune_layers, 0)
        for layer in base_model.layers[:freeze_until]:
            layer.trainable = False
        for layer in base_model.layers[freeze_until:]:
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False

        compile_model(model, args.fine_learning_rate)
        fine_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            callbacks=callbacks_for(val_ds, len(class_names), fine_checkpoint),
            class_weight=class_weights,
            verbose=2,
        )
        fine_best_f1 = max(fine_history.history.get("val_macro_f1", [0.0]))

    training_seconds = time.perf_counter() - start_time
    selected_checkpoint = (
        fine_checkpoint if fine_best_f1 > head_best_f1 else head_checkpoint
    )
    shutil.copy2(selected_checkpoint, final_model_path)

    model = load_pretrained_checkpoint(final_model_path, model_key)
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    evaluation = evaluate_classifier(
        model=model,
        test_ds=test_ds,
        class_names=class_names,
        figures_dir=figures_dir,
        model_name=model_key,
    )
    history = combine_histories(head_history, fine_history)
    history_object = SimpleNamespace(history=history)
    save_training_curves(history_object, figures_dir, model_key)
    save_history_json(
        history_object, metrics_dir / f"{model_key}_history.json"
    )

    report = evaluation["classification_report"]
    metrics = {
        "model": model_label,
        "class_names": class_names,
        "image_size": list(image_size),
        "batch_size": args.batch_size,
        "head_epochs_trained": len(head_history.history.get("loss", [])),
        "fine_tune_epochs_trained": (
            len(fine_history.history.get("loss", [])) if fine_history else 0
        ),
        "fine_tune_layers": args.fine_tune_layers,
        "head_learning_rate": args.head_learning_rate,
        "fine_learning_rate": args.fine_learning_rate,
        "class_weight_power": args.class_weight_power,
        "class_weights": class_weights,
        "augmentation": "light" if not args.no_augmentation else "none",
        "head_best_validation_macro_f1": float(head_best_f1),
        "fine_best_validation_macro_f1": float(fine_best_f1),
        "selected_stage": (
            "fine_tuned" if fine_best_f1 > head_best_f1 else "head"
        ),
        "training_time_seconds": training_seconds,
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
        "model_size_mb": model_size_mb(final_model_path),
        "classification_report": report,
        "confusion_matrix": evaluation["confusion_matrix"],
    }
    write_json(metrics, metrics_dir / f"{model_key}_metrics.json")
    with (model_dir / "model_summary.txt").open("w", encoding="utf-8") as file:
        model.summary(print_fn=lambda line: file.write(line + "\n"))

    print(f"{model_label} training complete.")
    print(f"Best model: {final_model_path}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Test macro F1: {metrics['macro_f1_score']:.4f}")


if __name__ == "__main__":
    main()
