from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".cache" / "matplotlib"))

import matplotlib.pyplot as plt


MODEL_SPECS = {
    "custom_cnn": {
        "metrics": "reports/metrics/custom_cnn_metrics.json",
        "model": "models/custom_cnn/custom_cnn_best.keras",
        "summary": "models/custom_cnn/model_summary.txt",
    },
    "mobilenetv2": {
        "metrics": "reports/metrics/mobilenetv2_metrics.json",
        "model": "models/pretrained/mobilenetv2/mobilenetv2_best.keras",
        "summary": "models/pretrained/mobilenetv2/model_summary.txt",
    },
    "resnet50": {
        "metrics": "reports/metrics/resnet50_metrics.json",
        "model": "models/pretrained/resnet50/resnet50_best.keras",
        "summary": "models/pretrained/resnet50/model_summary.txt",
    },
    "efficientnetb0": {
        "metrics": "reports/metrics/efficientnetb0_metrics.json",
        "model": "models/pretrained/efficientnetb0/efficientnetb0_best.keras",
        "summary": "models/pretrained/efficientnetb0/model_summary.txt",
    },
}

TUNED_MODEL_SPECS = {
    "custom_cnn_tuned": {
        "metrics": "reports/metrics/tuning/custom_cnn_tuned_metrics.json",
        "model": "models/tuning/custom_cnn/custom_cnn_tuned_best.keras",
        "summary": "models/tuning/custom_cnn/custom_cnn_tuned_summary.txt",
    },
    "mobilenetv2_tuned": {
        "metrics": "reports/metrics/tuning/mobilenetv2_tuned_metrics.json",
        "model": "models/tuning/mobilenetv2/mobilenetv2_tuned_best.keras",
        "summary": "models/tuning/mobilenetv2/mobilenetv2_tuned_summary.txt",
    },
    "resnet50_tuned": {
        "metrics": "reports/metrics/tuning/resnet50_tuned_metrics.json",
        "model": "models/tuning/resnet50/resnet50_tuned_best.keras",
        "summary": "models/tuning/resnet50/resnet50_tuned_summary.txt",
    },
    "efficientnetb0_tuned": {
        "metrics": "reports/metrics/tuning/efficientnetb0_tuned_metrics.json",
        "model": "models/tuning/efficientnetb0/efficientnetb0_tuned_best.keras",
        "summary": "models/tuning/efficientnetb0/efficientnetb0_tuned_summary.txt",
    },
}

PALETTE = {
    "Custom CNN": "#4B5563",
    "Custom CNN tuned": "#111827",
    "MobileNetV2": "#2563EB",
    "MobileNetV2 tuned": "#1D4ED8",
    "ResNet50": "#D97706",
    "ResNet50 tuned": "#B45309",
    "EfficientNetB0": "#6D8F3D",
    "EfficientNetB0 tuned": "#557A2B",
}

MODEL_ORDER = [
    "Custom CNN",
    "Custom CNN tuned",
    "MobileNetV2",
    "MobileNetV2 tuned",
    "ResNet50",
    "ResNet50 tuned",
    "EfficientNetB0",
    "EfficientNetB0 tuned",
]


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def available_model_specs(root: Path) -> dict[str, dict[str, str]]:
    specs = dict(MODEL_SPECS)
    for model_key, spec in TUNED_MODEL_SPECS.items():
        metrics_path = root / spec["metrics"]
        model_path = root / spec["model"]
        if metrics_path.exists() and model_path.exists():
            specs[model_key] = spec
    return specs


def metric_row(model_key: str, metrics: dict, model_path: Path) -> dict:
    training_seconds = metrics.get("training_time_seconds")
    if training_seconds is None:
        training_seconds = metrics.get("final_training", {}).get(
            "training_time_seconds"
        )
    training_minutes = (
        round(training_seconds / 60, 2) if training_seconds is not None else None
    )
    return {
        "model_key": model_key,
        "model": metrics["model"],
        "accuracy": metrics["test_accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1_score": metrics["macro_f1_score"],
        "weighted_precision": metrics["weighted_precision"],
        "weighted_recall": metrics["weighted_recall"],
        "weighted_f1_score": metrics["weighted_f1_score"],
        "training_time_seconds": training_seconds,
        "training_time_minutes": training_minutes,
        "average_inference_time_ms": metrics["average_inference_time_ms"],
        "model_size_mb": metrics["model_size_mb"],
        "model_path": str(model_path),
    }


def per_class_rows(model_key: str, metrics: dict) -> list[dict]:
    rows = []
    for class_name in metrics["class_names"]:
        class_report = metrics["classification_report"][class_name]
        rows.append(
            {
                "model_key": model_key,
                "model": metrics["model"],
                "class_name": class_name,
                "precision": class_report["precision"],
                "recall": class_report["recall"],
                "f1_score": class_report["f1-score"],
                "support": class_report["support"],
            }
        )
    return rows


def barh(
    data: pd.DataFrame,
    value: str,
    title: str,
    xlabel: str,
    output_path: Path,
    value_format: str,
) -> None:
    plot_data = data.sort_values(value, ascending=True)
    colors = [PALETTE.get(model, "#2563EB") for model in plot_data["model"]]

    fig_height = max(4.8, 0.56 * len(plot_data) + 1.7)
    fig, ax = plt.subplots(figsize=(8.5, fig_height))
    bars = ax.barh(plot_data["model"], plot_data[value], color=colors)
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    for bar, raw_value in zip(bars, plot_data[value]):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f" {value_format.format(raw_value)}",
            va="center",
            fontsize=10,
            color="#111827",
        )

    fig.text(
        0.125,
        0.02,
        "Source: reports/metrics/*_metrics.json; held-out test split.",
        fontsize=9,
        color="#4B5563",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def grouped_per_class(
    data: pd.DataFrame,
    value: str,
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    pivot = data.pivot(index="class_name", columns="model", values=value)
    class_order = [
        "Caries",
        "Calculus",
        "Gingivitis",
        "Tooth Discoloration",
        "Ulcers",
        "Hypodontia",
    ]
    pivot = pivot.loc[class_order]
    pivot = pivot[[model for model in MODEL_ORDER if model in pivot.columns]]

    fig_width = max(11, 4.5 + 1.0 * len(pivot.columns))
    fig_height = 6.6 if len(pivot.columns) > 4 else 6.2
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    colors = [PALETTE.get(model, "#2563EB") for model in pivot.columns]
    pivot.plot(kind="bar", ax=ax, color=colors, width=0.78)
    fig.suptitle(title, x=0.08, y=0.98, ha="left", fontsize=14, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        title="",
        ncol=min(4, len(pivot.columns)),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
    )
    ax.tick_params(axis="x", rotation=25)
    fig.text(
        0.125,
        0.02,
        "Source: classification reports from held-out test split.",
        fontsize=9,
        color="#4B5563",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.88))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path.cwd()
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache" / "matplotlib"))
    metrics_dir = root / "reports/metrics"
    figures_dir = root / "reports/figures"
    best_model_dir = root / "models/best_model"
    model_specs = available_model_specs(root)

    rows = []
    class_rows = []
    loaded_metrics = {}
    for model_key, spec in model_specs.items():
        metrics_path = root / spec["metrics"]
        model_path = root / spec["model"]
        if not metrics_path.exists():
            raise FileNotFoundError(f"Missing metrics file: {metrics_path}")
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model file: {model_path}")
        metrics = read_json(metrics_path)
        loaded_metrics[model_key] = metrics
        rows.append(metric_row(model_key, metrics, model_path))
        class_rows.extend(per_class_rows(model_key, metrics))

    comparison = pd.DataFrame(rows).sort_values(
        ["macro_f1_score", "accuracy"], ascending=False
    )
    per_class = pd.DataFrame(class_rows).sort_values(["class_name", "model"])
    comparison_path = metrics_dir / "model_comparison.csv"
    per_class_path = metrics_dir / "per_class_metrics_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    per_class.to_csv(per_class_path, index=False)

    best = comparison.iloc[0].to_dict()
    best_key = str(best["model_key"])
    best_source = root / model_specs[best_key]["model"]
    best_model_dir.mkdir(parents=True, exist_ok=True)
    best_target = best_model_dir / "best_model.keras"
    shutil.copy2(best_source, best_target)

    summary_source = root / model_specs[best_key]["summary"]
    if summary_source.exists():
        shutil.copy2(summary_source, best_model_dir / "model_summary.txt")

    metadata = {
        "selected_model_key": best_key,
        "selected_model": best["model"],
        "selection_metric": "highest test macro F1, with accuracy as tie-breaker",
        "selection_reason": (
            f"{best['model']} had the strongest macro F1 among the evaluated "
            "models while also maintaining high overall accuracy."
        ),
        "source_model_path": str(best_source),
        "best_model_path": str(best_target),
        "metrics_path": str(root / model_specs[best_key]["metrics"]),
        "comparison_table_path": str(comparison_path),
        "per_class_table_path": str(per_class_path),
        "candidate_count": len(model_specs),
        "metrics": {
            "accuracy": best["accuracy"],
            "macro_precision": best["macro_precision"],
            "macro_recall": best["macro_recall"],
            "macro_f1_score": best["macro_f1_score"],
            "weighted_f1_score": best["weighted_f1_score"],
            "average_inference_time_ms": best["average_inference_time_ms"],
            "model_size_mb": best["model_size_mb"],
        },
        "class_names": loaded_metrics[best_key]["class_names"],
    }
    write_json(metadata, metrics_dir / "best_model_metadata.json")

    barh(
        comparison,
        "accuracy",
        "Model Accuracy Comparison",
        "Test accuracy",
        figures_dir / "model_accuracy_comparison.png",
        "{:.3f}",
    )
    barh(
        comparison,
        "macro_f1_score",
        "Model Macro F1 Comparison",
        "Test macro F1",
        figures_dir / "model_macro_f1_comparison.png",
        "{:.3f}",
    )
    barh(
        comparison,
        "average_inference_time_ms",
        "Average Inference Time",
        "Milliseconds per image",
        figures_dir / "inference_time_comparison.png",
        "{:.1f}",
    )
    barh(
        comparison,
        "model_size_mb",
        "Saved Model Size",
        "Megabytes",
        figures_dir / "model_size_comparison.png",
        "{:.1f}",
    )
    grouped_per_class(
        per_class,
        "f1_score",
        "Per-Class F1 by Model",
        "F1 score",
        figures_dir / "per_class_f1_comparison.png",
    )
    grouped_per_class(
        per_class,
        "recall",
        "Per-Class Recall by Model",
        "Recall",
        figures_dir / "per_class_recall_comparison.png",
    )

    print(f"Comparison table: {comparison_path}")
    print(f"Per-class table: {per_class_path}")
    print(f"Best model: {best['model']} ({best_key})")
    print(f"Best checkpoint copied to: {best_target}")
    print(f"Macro F1: {best['macro_f1_score']:.4f}")
    print(f"Accuracy: {best['accuracy']:.4f}")


if __name__ == "__main__":
    main()
