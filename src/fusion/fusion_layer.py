from __future__ import annotations

from typing import Dict, Any, Optional
from src.utils.logger import get_logger

logger = get_logger(__name__)


class FusionLayer:
    def fuse(
        self,
        vision_result: Optional[Dict[str, Any]],
        rag_result: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        has_vision = vision_result is not None
        has_rag = rag_result is not None

        response: Dict[str, Any] = {
            "has_vision": has_vision,
            "has_rag": has_rag,
            "disease_label": None,
            "display_label": None,
            "confidence": None,
            "is_low_confidence": False,
            "is_ambiguous": False,
            "is_healthy": False,
            "top5": [],
            "answer": None,
            "sources": [],
            "rag_score": 0.0,
            "status": "ok",
        }

        if has_vision:
            label = vision_result["label"]
            response["disease_label"] = label
            response["display_label"] = label.replace("___", " — ").replace("_", " ")
            response["confidence"] = vision_result["confidence"]
            response["is_low_confidence"] = vision_result["is_low_confidence"]
            response["is_ambiguous"] = vision_result["is_ambiguous"]
            response["is_healthy"] = vision_result["is_healthy"]
            response["top5"] = vision_result.get("top5", [])

            if vision_result["is_low_confidence"]:
                response["status"] = "low_confidence"
            elif vision_result["is_ambiguous"]:
                response["status"] = "ambiguous"

        if has_rag:
            response["answer"] = rag_result["answer"]
            response["sources"] = rag_result["sources"]
            response["rag_score"] = rag_result["score"]

        logger.info(
            f"Fusion complete — status={response['status']} | "
            f"label={response['display_label']} | "
            f"confidence={response['confidence']}"
        )
        return response
