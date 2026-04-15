from __future__ import annotations

import torch
import torch.nn.functional as F
from PIL import Image
from pathlib import Path
from typing import Dict, Any, List

from src.vision.model import load_model
from src.vision.transforms import get_inference_transforms
from src.utils.config import (
    VISION_MODEL_PATH,
    IDX_TO_CLASS,
    NUM_CLASSES,
    CONFIDENCE_THRESHOLD,
    AMBIGUITY_MARGIN,
    HEALTHY_KEYWORDS,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class PlantDiseasePredictor:
    def __init__(self, model_path: Path = VISION_MODEL_PATH):
        self.model = load_model(model_path, num_classes=NUM_CLASSES)
        self.transforms = get_inference_transforms()
        self.device = torch.device("cpu")
        self.model.to(self.device)
        logger.info("PlantDiseasePredictor initialized")

    def predict(self, image: Image.Image) -> Dict[str, Any]:
        try:
            tensor = self.transforms(image.convert("RGB")).unsqueeze(0).to(self.device)
        except Exception as exc:
            logger.error(f"Image preprocessing failed: {exc}")
            raise ValueError(f"Could not process the uploaded image: {exc}") from exc

        with torch.no_grad():
            logits = self.model(tensor)
            probabilities = F.softmax(logits, dim=1).squeeze()

        top5_probs, top5_indices = torch.topk(probabilities, k=5)
        top5: List[Dict[str, Any]] = [
            {"label": IDX_TO_CLASS[idx.item()], "confidence": prob.item()}
            for prob, idx in zip(top5_probs, top5_indices)
        ]

        top_label = top5[0]["label"]
        top_confidence = top5[0]["confidence"]

        is_low_confidence = top_confidence < CONFIDENCE_THRESHOLD
        is_ambiguous = (
            len(top5) >= 2
            and abs(top5[0]["confidence"] - top5[1]["confidence"]) < AMBIGUITY_MARGIN
        )
        is_healthy = any(kw in top_label.lower() for kw in HEALTHY_KEYWORDS)

        result = {
            "label": top_label,
            "confidence": top_confidence,
            "top5": top5,
            "is_low_confidence": is_low_confidence,
            "is_ambiguous": is_ambiguous,
            "is_healthy": is_healthy,
        }

        logger.info(
            f"Prediction: {top_label} ({top_confidence:.3f}) | "
            f"low_conf={is_low_confidence} | ambiguous={is_ambiguous} | healthy={is_healthy}"
        )
        return result
