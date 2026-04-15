import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.vision.predictor import PlantDiseasePredictor
from src.nlp.embedder import TextEmbedder
from src.nlp.retriever import FAISSRetriever
from src.nlp.reader import QAReader
from src.nlp.rag_pipeline import RAGPipeline
from src.fusion.fusion_layer import FusionLayer
from app.components.image_uploader import render_image_uploader
from app.components.chat_interface import render_chat_interface

st.set_page_config(
    page_title="Crop Disease Advisor",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 1rem; }
    .stChatMessage { border-radius: 12px; }
    div[data-testid="stFileUploader"] { border: 2px dashed #4CAF50; border-radius: 10px; padding: 8px; }
    .stAlert { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading vision model...")
def load_predictor() -> PlantDiseasePredictor:
    return PlantDiseasePredictor()


@st.cache_resource(show_spinner="Loading NLP pipeline...")
def load_rag_pipeline() -> RAGPipeline:
    embedder = TextEmbedder()
    retriever = FAISSRetriever()
    reader = QAReader()
    return RAGPipeline(embedder, retriever, reader)


@st.cache_resource
def load_fusion_layer() -> FusionLayer:
    return FusionLayer()


def main() -> None:
    st.title("🌿 Crop Disease Detection & Advisory")
    st.markdown(
        "Upload a leaf image to detect disease, then ask the chatbot for "
        "treatment and management advice."
    )
    st.divider()

    try:
        predictor = load_predictor()
    except FileNotFoundError as exc:
        st.error(
            f"**Model not found.** {exc}\n\n"
            "Run the training notebook on Google Colab and download the model artifacts to `models/`."
        )
        st.stop()

    try:
        rag_pipeline = load_rag_pipeline()
    except FileNotFoundError as exc:
        st.error(
            f"**NLP artifacts not found.** {exc}\n\n"
            "Run the training notebook on Google Colab and download the NLP artifacts to `models/`."
        )
        st.stop()

    fusion_layer = load_fusion_layer()

    left_col, right_col = st.columns([1, 1], gap="large")

    with left_col:
        vision_result = render_image_uploader(predictor)
        st.session_state["vision_result"] = vision_result

    with right_col:
        render_chat_interface(
            rag_pipeline=rag_pipeline,
            fusion_layer=fusion_layer,
            vision_result=st.session_state.get("vision_result"),
        )

if __name__ == "__main__":
    main()
