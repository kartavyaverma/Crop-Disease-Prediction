from __future__ import annotations

from typing import Dict, Any, Optional, List

from src.nlp.embedder import TextEmbedder
from src.nlp.retriever import FAISSRetriever
from src.nlp.reader import QAReader
from src.nlp.intent_classifier import get_intent
from src.utils.logger import get_logger

logger = get_logger(__name__)

_NO_MATCH_RESPONSE = (
    "I don't have enough information on that topic in my knowledge base. "
    "Please consult a local agronomist or agricultural extension service."
)


class RAGPipeline:
    def __init__(
        self,
        embedder: TextEmbedder,
        retriever: FAISSRetriever,
        reader: QAReader,
    ):
        self.embedder = embedder
        self.retriever = retriever
        self.reader = reader
        logger.info("RAGPipeline initialized")

    def _build_enriched_query(self, question: str, disease_context: Optional[str]) -> str:
        if disease_context and "healthy" not in disease_context.lower():
            disease_label = disease_context.replace("___", " ").replace("_", " ")
            return f"For {disease_label}: {question}"
        return question

    def _build_context_string(self, chunks: list) -> str:
        return " ".join(chunk["text"] for chunk in chunks)

    def _disease_terms(self, disease_context: Optional[str]) -> List[str]:
        if not disease_context:
            return []
        normalized = disease_context.replace("___", " ").replace("_", " ").lower()
        return [term for term in normalized.split() if len(term) > 2 and term not in {"including"}]

    def _rerank_chunks_for_disease(
        self,
        chunks: List[Dict[str, Any]],
        disease_context: Optional[str],
        intent: str,
    ) -> List[Dict[str, Any]]:
        disease_terms = self._disease_terms(disease_context)
        intent_terms = self._intent_terms(intent)
        if not disease_terms and not intent_terms:
            return chunks

        def chunk_rank(chunk: Dict[str, Any]) -> tuple:
            text = chunk.get("text", "").lower()
            keyword_hits = sum(1 for term in disease_terms if term in text)
            intent_hits = sum(1 for term in intent_terms if term in text)
            return (keyword_hits, intent_hits, float(chunk.get("similarity", 0.0)))

        ranked = sorted(chunks, key=chunk_rank, reverse=True)
        positive_hits = [c for c in ranked if chunk_rank(c)[0] > 0]
        if positive_hits:
            return positive_hits[:3]
        return ranked[:3]

    def _intent_terms(self, intent: str) -> List[str]:
        if intent == "treatment":
            return ["treat", "treatment", "fungicide", "spray", "application", "dose"]
        if intent == "prevention":
            return ["prevent", "prevention", "avoid", "sanitation", "rotation", "certified", "seed"]
        if intent == "management":
            return ["management", "monitor", "remove", "debris", "irrigation", "nutrition"]
        if intent == "cause":
            return ["cause", "caused", "pathogen", "fungus", "spreads", "favored by"]
        return []

    def _extract_sentence_fallback(self, chunks: List[Dict[str, Any]], intent: str) -> Optional[str]:
        if not chunks:
            return None

        intent_terms = self._intent_terms(intent)
        sentence_pool: List[str] = []
        for chunk in chunks:
            text = chunk.get("text", "")
            if not text:
                continue
            sentence_pool.extend([s.strip() for s in text.replace("\n", " ").split(".") if s.strip()])

        if not sentence_pool:
            return None

        def sentence_score(sentence: str) -> tuple:
            lowered = sentence.lower()
            term_hits = sum(1 for term in intent_terms if term in lowered)
            length_bonus = min(len(sentence.split()), 18)
            penalty = 0
            if intent == "treatment" and "management includes" in lowered:
                penalty -= 2
            if intent == "management" and "certified disease - free seed" in lowered:
                penalty -= 1
            return (term_hits + penalty, length_bonus)

        ranked = sorted(sentence_pool, key=sentence_score, reverse=True)
        candidates: List[str] = []
        for sentence in ranked:
            lowered = sentence.lower()
            if intent_terms and not any(term in lowered for term in intent_terms):
                continue
            if sentence not in candidates:
                candidates.append(sentence)
            if len(candidates) >= 2:
                break

        if candidates:
            return " ".join(f"{s}." for s in candidates)

        return sentence_pool[0] + "."

    def answer(self, question: str, disease_context: Optional[str] = None) -> Dict[str, Any]:
        enriched_query = self._build_enriched_query(question, disease_context)
        logger.info(f"RAG query: {enriched_query}")
        intent = get_intent(question)

        query_embedding = self.embedder.encode(enriched_query)
        retrieved_chunks = self.retriever.retrieve(query_embedding, top_k=8)
        retrieved_chunks = self._rerank_chunks_for_disease(retrieved_chunks, disease_context, intent)
        retrieved_chunks = retrieved_chunks[:4]

        if not retrieved_chunks:
            logger.warning("No chunks retrieved above threshold — returning no-match response")
            return {
                "answer": _NO_MATCH_RESPONSE,
                "sources": [],
                "score": 0.0,
                "retrieved_chunks": [],
            }

        context = self._build_context_string(retrieved_chunks)

        # Preferred path: retrieval + generation for intent-aware responses.
        try:
            from src.nlp.llm_generator import generate_answer

            disease_label = (disease_context or "Unknown").replace("___", " ").replace("_", " ")
            answer_text = generate_answer(
                query=question,
                context=context[:4000],
                disease=disease_label,
                intent=intent,
            )
            if answer_text:
                return {
                    "answer": answer_text,
                    "sources": [chunk.get("source", "Unknown") for chunk in retrieved_chunks],
                    "score": 1.0,
                    "retrieved_chunks": retrieved_chunks,
                }
        except Exception as exc:
            logger.warning(f"LLM generation unavailable, falling back to extractive QA: {exc}")

        # Fallback path: retrieval + extraction to keep app usable without API key.
        # For short intent queries, sentence synthesis works better than extractive span QA.
        if len(question.split()) <= 2 and intent in {"treatment", "prevention", "management", "cause"}:
            intent_fallback = self._extract_sentence_fallback(retrieved_chunks, intent)
            if intent_fallback:
                return {
                    "answer": intent_fallback,
                    "sources": [chunk.get("source", "Unknown") for chunk in retrieved_chunks],
                    "score": 0.2,
                    "retrieved_chunks": retrieved_chunks,
                }

        reader_output = self.reader.extract_answer(question, context)
        answer_text = reader_output["answer"]
        answer_score = float(reader_output["score"])

        if (
            answer_score < 0.08
            or len(answer_text.split()) < 3
            or "don't have enough information" in answer_text.lower()
        ):
            chunk_fallback = self._extract_sentence_fallback(retrieved_chunks, intent)
            if chunk_fallback:
                logger.info("Using chunk-based fallback answer due to low QA confidence")
                answer_text = chunk_fallback
                answer_score = max(answer_score, 0.1)

        return {
            "answer": answer_text,
            "sources": [chunk.get("source", "Unknown") for chunk in retrieved_chunks],
            "score": answer_score,
            "retrieved_chunks": retrieved_chunks,
        }
