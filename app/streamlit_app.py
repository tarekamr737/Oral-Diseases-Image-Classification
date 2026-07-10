from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image

from utils import (
    CLASS_NAMES,
    DEFAULT_MODEL_PATH,
    load_best_model_metadata,
    load_keras_model,
    predict_image,
)


st.set_page_config(
    page_title="Oral Diseases Classifier",
    layout="centered",
)

st.title("Oral Diseases Image Classification")
st.caption("Educational AI classifier for dental and oral condition images.")

st.warning(
    "This application is for educational and research purposes only. It does not "
    "provide a medical diagnosis. Please consult a qualified dentist or healthcare "
    "professional for clinical decisions."
)

with st.sidebar:
    st.header("Model")
    model_path = Path(
        st.text_input("Model path", value=str(DEFAULT_MODEL_PATH))
    )
    metadata = load_best_model_metadata()
    if metadata:
        st.write(f"Selected: **{metadata.get('selected_model', 'Unknown')}**")
        metrics = metadata.get("metrics", {})
        if "macro_f1_score" in metrics:
            st.metric("Macro F1", f"{metrics['macro_f1_score']:.3f}")
        if "accuracy" in metrics:
            st.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    st.write("Classes")
    st.write(", ".join(CLASS_NAMES))

uploaded_files = st.file_uploader(
    "Upload a dental/oral image",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.info("Upload one or more images to run a prediction.")
    st.stop()

valid_uploads = []
for uploaded_file in uploaded_files:
    try:
        image = Image.open(uploaded_file)
        valid_uploads.append((uploaded_file.name, image.copy()))
    except Exception as exc:
        st.error(f"Could not read {uploaded_file.name}: {exc}")

if not valid_uploads:
    st.stop()

preview_columns = st.columns(min(len(valid_uploads), 3))
for index, (file_name, image) in enumerate(valid_uploads):
    with preview_columns[index % len(preview_columns)]:
        st.image(image, caption=file_name, use_container_width=True)

if st.button("Predict", type="primary"):
    try:
        model = load_keras_model(model_path)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:
        st.error(f"Model loading failed: {exc}")
        st.stop()

    for file_name, image in valid_uploads:
        try:
            predictions = predict_image(model, image)
        except Exception as exc:
            st.error(f"Prediction failed for {file_name}: {exc}")
            continue

        top_prediction = predictions[0]
        st.subheader(file_name)
        st.metric(top_prediction["class_name"], f"{top_prediction['confidence']:.1%}")

        st.write("Top 3 predictions")
        for prediction in predictions[:3]:
            st.progress(
                prediction["confidence"],
                text=f"{prediction['class_name']}: {prediction['confidence']:.1%}",
            )

        st.write("Class probabilities")
        st.dataframe(predictions, use_container_width=True, hide_index=True)
