from __future__ import annotations

from typing import Optional, Dict, Any
from PIL import Image
import streamlit as st

from src.vision.predictor import PlantDiseasePredictor
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _format_label(raw_label: str) -> str:
    parts = raw_label.split("___")
    crop = parts[0].replace("_", " ").replace(",", "").strip()
    condition = parts[1].replace("_", " ").strip() if len(parts) > 1 else ""
    return crop, condition


def _render_confidence_bar(confidence: float) -> None:
    color = "#2ecc71" if confidence >= 0.7 else "#f39c12" if confidence >= 0.4 else "#e74c3c"
    st.markdown(
        f"""
        <div style="margin: 8px 0;">
            <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                <span style="font-size: 0.85rem; color: #666;">Confidence</span>
                <span style="font-size: 0.85rem; font-weight: 600; color: {color};">{confidence:.1%}</span>
            </div>
            <div style="background: #e0e0e0; border-radius: 6px; height: 8px;">
                <div style="background: {color}; width: {confidence * 100:.1f}%; height: 8px; border-radius: 6px; transition: width 0.5s;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_image_uploader(predictor: PlantDiseasePredictor) -> Optional[Dict[str, Any]]:
    st.subheader("🌿 Leaf Image Analysis")

    uploaded_file = st.file_uploader(
        "Upload a leaf image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Upload a clear photo of a single leaf against a plain background for best results.",
        key="leaf_uploader",
    )

    if uploaded_file is None:
        st.info("Upload a leaf image to detect crop disease.")
        return None

    try:
        image = Image.open(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read the uploaded file. Please try a different image. ({exc})")
        logger.error(f"Image open failed: {exc}")
        return None

    col_img, col_result = st.columns([1, 1], gap="medium")

    with col_img:
        st.image(image, caption="Uploaded leaf", use_container_width=True)

    with col_result:
        with st.spinner("Analyzing leaf..."):
            try:
                result = predictor.predict(image)
            except ValueError as exc:
                st.error(str(exc))
                return None

        crop_name, condition = _format_label(result["label"])

        if result["is_low_confidence"]:
            st.warning(
                "⚠️ **Low confidence prediction.** The image may not be a plant leaf, "
                "or the leaf quality may be too low. Try a clearer, closer photo."
            )

        if result["is_healthy"]:
            st.success(f"✅ **{crop_name}** — Healthy")
            st.markdown("No disease detected. Continue regular monitoring.")
        elif result["is_ambiguous"]:
            st.warning("⚠️ **Ambiguous prediction** — two diseases have similar confidence scores.")
            st.markdown(f"**Most likely:** {crop_name} — {condition}")
            st.markdown(f"**Also possible:** {_format_label(result['top5'][1]['label'])[0]} — {_format_label(result['top5'][1]['label'])[1]}")
        else:
            st.error(f"🔴 **{crop_name}**")
            st.markdown(f"**Detected:** {condition}")

        _render_confidence_bar(result["confidence"])

        with st.expander("Top 5 predictions"):
            for i, pred in enumerate(result["top5"], 1):
                c, d = _format_label(pred["label"])
                label_str = f"{c} — {d}" if d else c
                st.markdown(
                    f"`{i}.` **{label_str}** &nbsp;&nbsp; `{pred['confidence']:.1%}`"
                )

    return result
