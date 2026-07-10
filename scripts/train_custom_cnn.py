from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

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


def build_custom_cnn(
    image_size: tuple[int, int],
    num_classes: int,
    learning_rate: float,
    dropout_rate: float,
    use_augmentation: bool,
    seed: int,
):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=(image_size[0], image_size[1], 3))
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(inputs)

    if use_augmentation:
        x = build_light_augmentation(seed)(x)

    x = layers.Conv2D(
        32, 3, strides=2, padding="same", use_bias=False, name="stem_conv"
    )(x)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.Activation("relu", name="stem_relu")(x)

    for filters, block_dropout in [
        (64, 0.10),
        (128, 0.15),
        (256, 0.20),
    ]:
        x = layers.SeparableConv2D(
            filters, 3, padding="same", use_bias=False
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(block_dropout)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="custom_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the custom CNN baseline."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--dropout-rate", type=float, default=0.40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--class-weight-power", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache" / "matplotlib"))
    image_size = (args.image_size, args.image_size)
    model_name = "custom_cnn"
    model_dir = root / "models/custom_cnn"
    metrics_dir = root / "reports/metrics"
    figures_dir = root / "reports/figures"
    best_model_path = model_dir / "custom_cnn_best.keras"

    set_global_seed(args.seed)
    class_metadata = load_class_metadata(root)
    class_names = display_names(class_metadata)

    train_ds, val_ds, test_ds = build_image_datasets(
        root=root,
        class_metadata=class_metadata,
        image_size=image_size,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    class_weights = (
        None
        if args.no_class_weights
        else compute_class_weights(
            root, class_metadata, power=args.class_weight_power
        )
    )

    model = build_custom_cnn(
        image_size=image_size,
        num_classes=len(class_names),
        learning_rate=args.learning_rate,
        dropout_rate=args.dropout_rate,
        use_augmentation=not args.no_augmentation,
        seed=args.seed,
    )

    from tensorflow import keras

    class ValidationMacroF1(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            import numpy as np
            from sklearn.metrics import f1_score

            y_true = []
            probability_batches = []
            for images, labels in val_ds:
                probability_batches.append(self.model.predict(images, verbose=0))
                y_true.extend(labels.numpy().tolist())
            probabilities = np.concatenate(probability_batches, axis=0)
            y_pred = probabilities.argmax(axis=1)
            score = f1_score(
                y_true,
                y_pred,
                labels=list(range(len(class_names))),
                average="macro",
                zero_division=0,
            )
            if logs is not None:
                logs["val_macro_f1"] = float(score)
            print(f" - val_macro_f1: {score:.4f}")

    callbacks = [
        ValidationMacroF1(),
        keras.callbacks.EarlyStopping(
            monitor="val_macro_f1",
            mode="max",
            patience=10,
            restore_best_weights=True,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=best_model_path,
            monitor="val_macro_f1",
            mode="max",
            save_best_only=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=3,
            min_lr=1e-6,
        ),
    ]

    start_time = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=2,
    )
    training_seconds = time.perf_counter() - start_time

    if best_model_path.exists():
        model = keras.models.load_model(best_model_path)
    else:
        best_model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(best_model_path)

    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    evaluation = evaluate_classifier(
        model=model,
        test_ds=test_ds,
        class_names=class_names,
        figures_dir=figures_dir,
        model_name=model_name,
    )

    save_training_curves(history, figures_dir, model_name)
    save_history_json(history, metrics_dir / "custom_cnn_history.json")

    with (model_dir / "model_summary.txt").open("w", encoding="utf-8") as file:
        model.summary(print_fn=lambda line: file.write(line + "\n"))

    report = evaluation["classification_report"]
    metrics = {
        "model": "Custom CNN",
        "class_names": class_names,
        "image_size": image_size,
        "batch_size": args.batch_size,
        "epochs_requested": args.epochs,
        "epochs_trained": len(history.history.get("loss", [])),
        "learning_rate": args.learning_rate,
        "dropout_rate": args.dropout_rate,
        "augmentation": "light" if not args.no_augmentation else "none",
        "class_weights": class_weights,
        "class_weight_power": (
            None if args.no_class_weights else args.class_weight_power
        ),
        "selection_metric": "validation_macro_f1",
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
        "model_size_mb": model_size_mb(best_model_path),
        "classification_report": report,
        "confusion_matrix": evaluation["confusion_matrix"],
    }
    write_json(metrics, metrics_dir / "custom_cnn_metrics.json")

    print("Custom CNN training complete.")
    print(f"Best model: {best_model_path}")
    print(f"Metrics: {metrics_dir / 'custom_cnn_metrics.json'}")


if __name__ == "__main__":
    main()
