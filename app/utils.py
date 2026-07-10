from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps


CLASS_NAMES = [
    "Caries",
    "Calculus",
    "Gingivitis",
    "Tooth Discoloration",
    "Ulcers",
    "Hypodontia",
]

IMAGE_SIZE = (224, 224)
DEFAULT_MODEL_PATH = Path("models/best_model/best_model.keras")
DEFAULT_METADATA_PATH = Path("reports/metrics/best_model_metadata.json")


def load_best_model_metadata(
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> dict[str, Any]:
    if not metadata_path.exists():
        return {}
    with metadata_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_keras_model(model_path: Path = DEFAULT_MODEL_PATH) -> Any:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train/select the best model first."
        )

    matplotlib_cache = Path(os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path.cwd() / ".cache" / "matplotlib"),
    ))
    keras_cache = Path(os.environ.setdefault(
        "KERAS_HOME",
        str(Path.cwd() / ".cache" / "keras"),
    ))
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    keras_cache.mkdir(parents=True, exist_ok=True)

    import tensorflow as tf
    from tensorflow import keras

    return keras.models.load_model(
        model_path,
        custom_objects={
            "preprocess_input": tf.keras.applications.resnet50.preprocess_input
        },
    )


def preprocess_image(image: Image.Image) -> np.ndarray:
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(array, axis=0)


def predict_image(model: Any, image: Image.Image) -> list[dict[str, float | str]]:
    probabilities = np.asarray(model.predict(preprocess_image(image), verbose=0))[0]
    order = np.argsort(probabilities)[::-1]

    return [
        {
            "class_name": CLASS_NAMES[index],
            "confidence": float(probabilities[index]),
        }
        for index in order
    ]
