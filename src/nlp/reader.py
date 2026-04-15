from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
from src.utils.config import DISTILBERT_QA_PATH, DISTILBERT_QA_MODEL_NAME
from src.utils.logger import get_logger

logger = get_logger(__name__)

_FALLBACK_ANSWER = "I don't have enough information on that. Please consult a local agronomist."


class QAReader:
    def __init__(self, model_path: Path = DISTILBERT_QA_PATH):
        model_path = Path(model_path)

        if model_path.exists():
            model_source = str(model_path)
            logger.info(f"Loading fine-tuned QA model from {model_path}")
        else:
            model_source = DISTILBERT_QA_MODEL_NAME
            logger.warning(
                f"Fine-tuned model not found at {model_path}. "
                f"Falling back to pretrained {DISTILBERT_QA_MODEL_NAME}"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(model_source)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_source)
        self.model.eval()
        logger.info("QAReader pipeline initialized")

    def extract_answer(self, question: str, context: str) -> Dict[str, Any]:
        if not context.strip():
            logger.warning("Empty context passed to QAReader — returning fallback")
            return {"answer": _FALLBACK_ANSWER, "score": 0.0}

        question = question[:512]

        try:
            encoded = self.tokenizer(
                question,
                context,
                return_tensors="pt",
                return_offsets_mapping=True,
                truncation="only_second",
                max_length=512,
            )

            model_inputs = {k: v for k, v in encoded.items() if k != "offset_mapping"}

            with torch.no_grad():
                outputs = self.model(**model_inputs)

            start_logits = outputs.start_logits[0]
            end_logits = outputs.end_logits[0]

            sequence_ids = encoded.sequence_ids(0)
            context_positions = [idx for idx, sid in enumerate(sequence_ids) if sid == 1]
            if not context_positions:
                logger.warning("No context tokens found for QA span extraction")
                return {"answer": _FALLBACK_ANSWER, "score": 0.0}

            max_answer_len = 30
            top_k = 20
            start_candidates = torch.topk(start_logits, k=min(top_k, len(start_logits))).indices.tolist()
            end_candidates = torch.topk(end_logits, k=min(top_k, len(end_logits))).indices.tolist()

            valid_context = set(context_positions)
            best_span = None
            best_logit_score = float("-inf")

            for s in start_candidates:
                if s not in valid_context:
                    continue
                for e in end_candidates:
                    if e not in valid_context:
                        continue
                    if e < s or (e - s + 1) > max_answer_len:
                        continue
                    score = float(start_logits[s] + end_logits[e])
                    if score > best_logit_score:
                        best_logit_score = score
                        best_span = (s, e)

            if best_span is None:
                logger.warning("No valid QA span found in context tokens")
                return {"answer": _FALLBACK_ANSWER, "score": 0.0}

            start_idx, end_idx = best_span
            input_ids = model_inputs["input_ids"][0]
            answer_ids = input_ids[start_idx:end_idx + 1]
            answer = self.tokenizer.decode(answer_ids, skip_special_tokens=True).strip()

            start_prob = torch.softmax(start_logits, dim=0)[start_idx].item()
            end_prob = torch.softmax(end_logits, dim=0)[end_idx].item()
            score = float((start_prob + end_prob) / 2.0)

            if not answer or score < 0.05:
                logger.info("QA score too low — returning fallback answer")
                return {"answer": _FALLBACK_ANSWER, "score": score}

            logger.info(f"Extracted answer (score={score:.3f}): {answer[:80]}...")
            return {"answer": answer, "score": score}

        except Exception as exc:
            logger.error(f"QA extraction failed: {exc}")
            return {"answer": _FALLBACK_ANSWER, "score": 0.0}
