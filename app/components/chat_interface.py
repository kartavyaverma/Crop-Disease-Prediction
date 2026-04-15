from __future__ import annotations

from typing import Optional, Dict, Any, List
import streamlit as st

from src.nlp.rag_pipeline import RAGPipeline
from src.fusion.fusion_layer import FusionLayer
from src.utils.logger import get_logger

logger = get_logger(__name__)

_WELCOME_MESSAGE = (
    "Hello! I'm your crop disease advisor. Upload a leaf image on the left, "
    "then ask me anything about treatment, prevention, or management. "
    "I'll use the detected disease to give you specific answers."
)

_HEALTHY_MESSAGE = (
    "Great news — your plant appears healthy! Feel free to ask me about "
    "preventive care, common diseases to watch for, or general crop management tips."
)


def _init_chat_history() -> None:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {"role": "assistant", "content": _WELCOME_MESSAGE}
        ]


def _render_history(history: List[Dict[str, str]]) -> None:
    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("📚 Sources"):
                    for source in message["sources"]:
                        st.markdown(f"- {source}")


def _build_assistant_message(fused: Dict[str, Any]) -> Dict[str, Any]:
    answer = fused.get("answer") or "I couldn't find a relevant answer. Please consult a local agronomist."

    parts = []
    if fused.get("display_label") and not fused.get("is_healthy"):
        parts.append(f"**Context:** {fused['display_label']} (confidence {fused['confidence']:.1%})\n\n")

    parts.append(answer)

    if fused.get("is_low_confidence"):
        parts.append(
            "\n\n> ⚠️ *Note: The disease detection confidence is low. "
            "Treat this advisory with caution and verify the diagnosis.*"
        )

    return {
        "role": "assistant",
        "content": "".join(parts),
        "sources": fused.get("sources", []),
    }


@st.cache_data(show_spinner=False, ttl=600)
def _get_cached_answer(
    _rag_pipeline: RAGPipeline,
    question: str,
    disease_context: Optional[str],
    cache_version: str = "v2",
) -> Dict[str, Any]:
    _ = cache_version  # keep for controlled cache invalidation
    return _rag_pipeline.answer(question, disease_context=disease_context)


def render_chat_interface(
    rag_pipeline: RAGPipeline,
    fusion_layer: FusionLayer,
    vision_result: Optional[Dict[str, Any]],
) -> None:
    st.subheader("💬 Disease Advisory Chatbot")

    _init_chat_history()

    if vision_result and vision_result.get("is_healthy"):
        if not any(
            msg["content"] == _HEALTHY_MESSAGE
            for msg in st.session_state.chat_history
        ):
            st.session_state.chat_history.append(
                {"role": "assistant", "content": _HEALTHY_MESSAGE}
            )

    _render_history(st.session_state.chat_history)

    user_input = st.chat_input(
        placeholder="Ask about treatment, prevention, or management...",
        key="chat_input",
    )

    if not user_input:
        return

    st.session_state.chat_history.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    disease_context = vision_result.get("label") if vision_result else None

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base..."):
            try:
                rag_result = _get_cached_answer(rag_pipeline, user_input, disease_context, "v2")
                fused = fusion_layer.fuse(vision_result, rag_result)
                assistant_msg = _build_assistant_message(fused)
            except Exception as exc:
                logger.error(f"RAG pipeline error: {exc}")
                assistant_msg = {
                    "role": "assistant",
                    "content": "I encountered an error processing your question. Please try again.",
                    "sources": [],
                }

        st.markdown(assistant_msg["content"])
        if assistant_msg.get("sources"):
            with st.expander("📚 Sources"):
                for source in assistant_msg["sources"]:
                    st.markdown(f"- {source}")

    st.session_state.chat_history.append(assistant_msg)

    if len(st.session_state.chat_history) > 50:
        system_msgs = [m for m in st.session_state.chat_history if m["role"] == "assistant" and m["content"] in (_WELCOME_MESSAGE, _HEALTHY_MESSAGE)]
        recent = st.session_state.chat_history[-40:]
        st.session_state.chat_history = system_msgs + recent
