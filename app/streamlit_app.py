from __future__ import annotations

import html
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
    layout="wide",
    initial_sidebar_state="expanded",
)


def format_percent(value: float | int | None, digits: int = 1) -> str:
    if value is None:
        return "Unavailable"
    return f"{float(value):.{digits}%}"


def format_float(value: float | int | None, digits: int = 3) -> str:
    if value is None:
        return "Unavailable"
    return f"{float(value):.{digits}f}"


def format_ms(value: float | int | None) -> str:
    if value is None:
        return "Unavailable"
    return f"{float(value):.1f} ms"


def confidence_band(confidence: float) -> tuple[str, str]:
    if confidence >= 0.85:
        return "High confidence", "good"
    if confidence >= 0.6:
        return "Moderate confidence", "watch"
    return "Low confidence", "caution"


@st.cache_resource(show_spinner=False)
def get_model(model_path: str):
    return load_keras_model(Path(model_path))


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --page: oklch(97.5% 0.008 96);
            --surface: oklch(99% 0.006 96);
            --surface-raised: oklch(95.5% 0.012 104);
            --ink: oklch(23% 0.026 252);
            --muted: oklch(48% 0.025 248);
            --faint: oklch(69% 0.018 248);
            --line: oklch(86% 0.018 104);
            --accent: oklch(49% 0.115 220);
            --accent-soft: oklch(91% 0.036 220);
            --good: oklch(55% 0.11 150);
            --good-soft: oklch(91% 0.04 150);
            --watch: oklch(63% 0.135 72);
            --watch-soft: oklch(92% 0.055 82);
            --caution: oklch(58% 0.15 28);
            --caution-soft: oklch(92% 0.047 28);
        }

        .stApp {
            background: var(--page);
            color: var(--ink);
        }

        .block-container {
            max-width: 1180px;
            padding: 2rem 2.5rem 3rem;
        }

        [data-testid="stSidebar"] {
            background: var(--surface-raised);
            border-right: 1px solid var(--line);
        }

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: var(--ink);
        }

        .app-header {
            border: 1px solid var(--line);
            border-radius: 8px;
            background: var(--surface);
            padding: 1.35rem;
            display: grid;
            grid-template-columns: minmax(0, 1.45fr) minmax(280px, 0.85fr);
            gap: 1.25rem;
            align-items: stretch;
            margin-bottom: 1.25rem;
        }

        .eyebrow {
            color: var(--accent);
            font-size: 0.72rem;
            font-weight: 760;
            letter-spacing: 0;
            margin: 0 0 0.35rem;
            text-transform: uppercase;
        }

        .app-header h1 {
            color: var(--ink);
            font-size: 2rem;
            line-height: 1.08;
            font-weight: 780;
            margin: 0 0 0.6rem;
            letter-spacing: 0;
        }

        .lede {
            color: var(--muted);
            font-size: 1rem;
            line-height: 1.55;
            max-width: 68ch;
            margin: 0;
        }

        .metric-strip {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.6rem;
        }

        .metric-tile {
            min-height: 96px;
            border: 1px solid var(--line);
            border-radius: 8px;
            background: var(--surface-raised);
            padding: 0.85rem;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }

        .metric-label,
        .section-kicker {
            color: var(--muted);
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0;
            text-transform: uppercase;
        }

        .metric-value {
            color: var(--ink);
            font-size: 1.25rem;
            font-weight: 760;
            line-height: 1;
        }

        .section-kicker {
            margin: 1rem 0 0.35rem;
        }

        .class-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.5rem;
            margin-top: 0.45rem;
        }

        .class-pill {
            border: 1px solid var(--line);
            border-radius: 999px;
            background: var(--surface);
            color: var(--ink);
            font-size: 0.86rem;
            padding: 0.45rem 0.65rem;
            text-align: center;
            white-space: nowrap;
        }

        .notice {
            border: 1px solid oklch(82% 0.05 72);
            border-radius: 8px;
            background: var(--watch-soft);
            color: var(--ink);
            padding: 0.85rem 1rem;
            line-height: 1.45;
            margin: 0 0 1.1rem;
        }

        .empty-panel {
            border: 1px dashed var(--faint);
            border-radius: 8px;
            background: var(--surface);
            padding: 1.25rem;
            color: var(--muted);
            margin-top: 0.75rem;
        }

        .result-card {
            background: var(--surface);
            margin: 0.35rem 0 0;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            border-color: var(--line);
            border-radius: 8px;
            background: var(--surface);
        }

        .result-title {
            color: var(--muted);
            font-size: 0.82rem;
            font-weight: 700;
            margin-bottom: 0.55rem;
            overflow-wrap: anywhere;
        }

        .prediction-name {
            color: var(--ink);
            font-size: 1.45rem;
            font-weight: 780;
            line-height: 1.15;
            margin: 0.1rem 0 0.25rem;
        }

        .badge {
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            padding: 0.28rem 0.58rem;
            font-size: 0.78rem;
            font-weight: 720;
            margin: 0.2rem 0 0.7rem;
        }

        .badge.good {
            color: oklch(31% 0.08 150);
            background: var(--good-soft);
            border: 1px solid oklch(78% 0.08 150);
        }

        .badge.watch {
            color: oklch(35% 0.08 72);
            background: var(--watch-soft);
            border: 1px solid oklch(79% 0.09 72);
        }

        .badge.caution {
            color: oklch(34% 0.1 28);
            background: var(--caution-soft);
            border: 1px solid oklch(80% 0.08 28);
        }

        .prob-row {
            display: grid;
            grid-template-columns: minmax(118px, 0.55fr) minmax(180px, 1fr) 62px;
            gap: 0.65rem;
            align-items: center;
            margin: 0.52rem 0;
        }

        .prob-label {
            color: var(--ink);
            font-size: 0.88rem;
            overflow-wrap: anywhere;
        }

        .prob-track {
            height: 0.62rem;
            border-radius: 999px;
            background: var(--accent-soft);
            overflow: hidden;
        }

        .prob-fill {
            height: 100%;
            border-radius: 999px;
            background: var(--accent);
        }

        .prob-value {
            color: var(--muted);
            font-size: 0.84rem;
            font-variant-numeric: tabular-nums;
            text-align: right;
        }

        div[data-testid="stFileUploader"] section {
            border-color: var(--line);
            background: var(--surface);
            border-radius: 8px;
        }

        .stButton > button {
            border-radius: 8px;
            font-weight: 740;
            letter-spacing: 0;
        }

        .stDataFrame {
            border-radius: 8px;
            overflow: hidden;
        }

        @media (max-width: 900px) {
            .block-container {
                padding: 1.2rem 1rem 2rem;
            }

            .app-header {
                grid-template-columns: 1fr;
            }

            .metric-strip,
            .class-grid {
                grid-template-columns: 1fr;
            }

            .prob-row {
                grid-template-columns: 1fr;
                gap: 0.28rem;
            }

            .prob-value {
                text-align: left;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(metadata: dict) -> None:
    metrics = metadata.get("metrics", {})
    selected_model = metadata.get("selected_model", "Selected model")
    st.markdown(
        f"""
        <section class="app-header">
            <div>
                <p class="eyebrow">Research classifier</p>
                <h1>Oral Diseases Image Classification</h1>
                <p class="lede">
                    Batch review for six dental image categories, powered by
                    {html.escape(str(selected_model))}. Results are confidence-ranked
                    so uncertain images can be reviewed carefully.
                </p>
            </div>
            <div class="metric-strip" aria-label="Selected model metrics">
                <div class="metric-tile">
                    <span class="metric-label">Accuracy</span>
                    <span class="metric-value">{format_percent(metrics.get("accuracy"))}</span>
                </div>
                <div class="metric-tile">
                    <span class="metric-label">Macro F1</span>
                    <span class="metric-value">{format_float(metrics.get("macro_f1_score"))}</span>
                </div>
                <div class="metric-tile">
                    <span class="metric-label">Inference</span>
                    <span class="metric-value">{format_ms(metrics.get("average_inference_time_ms"))}</span>
                </div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(metadata: dict) -> Path:
    metrics = metadata.get("metrics", {})
    model_size = metrics.get("model_size_mb")

    with st.sidebar:
        st.title("Model Status")
        st.caption(metadata.get("selected_model", "Best model checkpoint"))
        st.metric("Accuracy", format_percent(metrics.get("accuracy")))
        st.metric("Macro F1", format_float(metrics.get("macro_f1_score")))
        st.metric(
            "Model size",
            f"{float(model_size):.1f} MB" if model_size is not None else "Unavailable",
        )

        st.markdown('<div class="section-kicker">Classes</div>', unsafe_allow_html=True)
        class_markup = "".join(
            f'<span class="class-pill">{html.escape(class_name)}</span>'
            for class_name in CLASS_NAMES
        )
        st.markdown(
            f'<div class="class-grid">{class_markup}</div>',
            unsafe_allow_html=True,
        )

        with st.expander("Runtime path", expanded=False):
            model_path = Path(st.text_input("Checkpoint", value=str(DEFAULT_MODEL_PATH)))

    return model_path


def render_probability_rows(predictions: list[dict[str, float | str]]) -> None:
    rows = []
    for prediction in predictions:
        class_name = html.escape(str(prediction["class_name"]))
        confidence = float(prediction["confidence"])
        rows.append(
            f"""
            <div class="prob-row">
                <div class="prob-label">{class_name}</div>
                <div class="prob-track">
                    <div class="prob-fill" style="width: {confidence * 100:.1f}%"></div>
                </div>
                <div class="prob-value">{confidence:.1%}</div>
            </div>
            """
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def read_uploads(uploaded_files) -> tuple[list[tuple[str, Image.Image]], list[str]]:
    valid_uploads: list[tuple[str, Image.Image]] = []
    errors: list[str] = []

    for uploaded_file in uploaded_files:
        try:
            image = Image.open(uploaded_file)
            image.load()
            valid_uploads.append((uploaded_file.name, image.copy()))
        except Exception as exc:
            errors.append(f"{uploaded_file.name}: {exc}")

    return valid_uploads, errors


def render_result(
    file_name: str,
    image: Image.Image,
    predictions: list[dict[str, float | str]],
) -> dict[str, str]:
    top_prediction = predictions[0]
    confidence = float(top_prediction["confidence"])
    band_label, band_class = confidence_band(confidence)

    with st.container(border=True):
        st.markdown(
            f'<div class="result-title">{html.escape(file_name)}</div>',
            unsafe_allow_html=True,
        )

        image_col, result_col = st.columns([0.75, 1.25], gap="large")
        with image_col:
            st.image(image, use_container_width=True)

        with result_col:
            st.markdown(
                f"""
                <div class="prediction-name">{html.escape(str(top_prediction["class_name"]))}</div>
                <span class="badge {band_class}">{band_label}, {confidence:.1%}</span>
                """,
                unsafe_allow_html=True,
            )
            render_probability_rows(predictions[:3])

        with st.expander("All class probabilities"):
            st.dataframe(predictions, use_container_width=True, hide_index=True)

    return {
        "Image": file_name,
        "Prediction": str(top_prediction["class_name"]),
        "Confidence": f"{confidence:.1%}",
        "Review band": band_label,
    }


apply_styles()
metadata = load_best_model_metadata()
model_path = render_sidebar(metadata)
render_header(metadata)

st.markdown(
    """
    <div class="notice">
        Educational and research use only. This tool does not provide a medical
        diagnosis; clinical decisions should be made by a qualified dentist or
        healthcare professional.
    </div>
    """,
    unsafe_allow_html=True,
)

input_col, context_col = st.columns([1.45, 0.85], gap="large")

with input_col:
    st.markdown('<div class="section-kicker">Images</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Dental or oral image files",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        help="JPG, JPEG, or PNG files.",
    )

with context_col:
    st.markdown('<div class="section-kicker">Checkpoint</div>', unsafe_allow_html=True)
    st.write(metadata.get("selection_reason", "The selected checkpoint is loaded from the repository."))
    st.write(f"Path: `{model_path.as_posix()}`")

if not uploaded_files:
    st.markdown(
        '<div class="empty-panel">Upload dental or oral images to begin a batch review.</div>',
        unsafe_allow_html=True,
    )
    st.stop()

valid_uploads, upload_errors = read_uploads(uploaded_files)
for upload_error in upload_errors:
    st.error(f"Could not read {upload_error}")

if not valid_uploads:
    st.stop()

st.markdown('<div class="section-kicker">Review Queue</div>', unsafe_allow_html=True)
preview_columns = st.columns(min(len(valid_uploads), 3))
for index, (file_name, image) in enumerate(valid_uploads):
    with preview_columns[index % len(preview_columns)]:
        st.image(image, caption=file_name, use_container_width=True)

run_prediction = st.button(
    "Run classification",
    type="primary",
    use_container_width=True,
)

if run_prediction:
    try:
        with st.spinner("Loading model checkpoint..."):
            model = get_model(str(model_path))
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:
        st.error(f"Model loading failed: {exc}")
        st.stop()

    st.markdown('<div class="section-kicker">Results</div>', unsafe_allow_html=True)
    summary_rows = []
    progress = st.progress(0.0, text="Classifying images")

    for index, (file_name, image) in enumerate(valid_uploads, start=1):
        try:
            predictions = predict_image(model, image)
        except Exception as exc:
            st.error(f"Prediction failed for {file_name}: {exc}")
            continue

        summary_rows.append(render_result(file_name, image, predictions))
        progress.progress(index / len(valid_uploads), text=f"Classified {index} of {len(valid_uploads)}")

    progress.empty()

    if summary_rows:
        st.markdown('<div class="section-kicker">Batch Summary</div>', unsafe_allow_html=True)
        st.dataframe(summary_rows, use_container_width=True, hide_index=True)
