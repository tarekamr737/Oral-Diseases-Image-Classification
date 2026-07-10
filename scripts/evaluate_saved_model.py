from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from training_utils import (
    build_image_datasets,
    compute_class_weights,
    display_names,
    evaluate_classifier,
    load_class_metadata,
    model_size_mb,
    save_training_curves,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a saved Keras classifier on the held-out test split."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--history-path", type=Path)
    parser.add_argument("--epochs-trained", type=int)
    parser.add_argument("--best-epoch", type=int)
    parser.add_argument("--best-validation-macro-f1", type=float)
    parser.add_argument("--training-time-seconds", type=float)
    parser.add_argument("--training-status")
    parser.add_argument("--class-weight-power", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache" / "matplotlib"))

    import tensorflow as tf
    from tensorflow import keras

    model_path = (root / args.model_path).resolve()
    model = keras.models.load_model(
        model_path,
        custom_objects={
            "preprocess_input": tf.keras.applications.resnet50.preprocess_input
        },
    )
    image_size = (int(model.input_shape[1]), int(model.input_shape[2]))
    metadata = load_class_metadata(root)
    class_names = display_names(metadata)
    _, _, test_ds = build_image_datasets(
        root=root,
        class_metadata=metadata,
        image_size=image_size,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    evaluation = evaluate_classifier(
        model=model,
        test_ds=test_ds,
        class_names=class_names,
        figures_dir=root / "reports/figures",
        model_name=args.model_key,
    )
    report = evaluation["classification_report"]

    metrics = {
        "model": args.model_label,
        "class_names": class_names,
        "image_size": list(image_size),
        "batch_size": args.batch_size,
        "epochs_trained": args.epochs_trained,
        "best_epoch": args.best_epoch,
        "best_validation_macro_f1": args.best_validation_macro_f1,
        "selection_metric": "validation_macro_f1",
        "training_time_seconds": args.training_time_seconds,
        "training_status": args.training_status,
        "class_weight_power": args.class_weight_power,
        "class_weights": compute_class_weights(
            root, metadata, power=args.class_weight_power
        ),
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
    metrics_path = root / "reports/metrics" / f"{args.model_key}_metrics.json"
    write_json(metrics, metrics_path)

    if args.history_path:
        history_path = (root / args.history_path).resolve()
        with history_path.open("r", encoding="utf-8") as file:
            history = json.load(file)
        save_training_curves(
            SimpleNamespace(history=history),
            root / "reports/figures",
            args.model_key,
        )

    summary_path = model_path.parent / "model_summary.txt"
    with summary_path.open("w", encoding="utf-8") as file:
        model.summary(print_fn=lambda line: file.write(line + "\n"))

    print(f"Evaluated model: {model_path}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Test macro F1: {metrics['macro_f1_score']:.4f}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
