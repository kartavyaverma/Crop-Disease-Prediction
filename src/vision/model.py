import torch
import torch.nn as nn
from torchvision import models
from pathlib import Path
from src.utils.config import NUM_CLASSES, DROPOUT_RATE
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=DROPOUT_RATE, inplace=True),
        nn.Linear(in_features, num_classes),
    )

    logger.info(f"Built EfficientNet-B0 with {num_classes} output classes (pretrained={pretrained})")
    return model


def freeze_backbone(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        if "classifier" not in name:
            param.requires_grad = False
    logger.info("Backbone frozen — only classifier head is trainable (Phase 1)")


def unfreeze_top_blocks(model: nn.Module, num_blocks: int = 3) -> None:
    features = list(model.features.children())
    blocks_to_unfreeze = features[-num_blocks:]

    for block in blocks_to_unfreeze:
        for param in block.parameters():
            param.requires_grad = True

    logger.info(f"Unfrozen top {num_blocks} MBConv blocks (Phase 2)")


def load_model(path: Path, num_classes: int = NUM_CLASSES) -> nn.Module:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model weights not found at {path}. "
            "Run the training notebook first and download the artifacts."
        )

    model = build_model(num_classes=num_classes, pretrained=False)
    state_dict = torch.load(path, map_location=torch.device("cpu"))
    model.load_state_dict(state_dict)
    model.eval()

    logger.info(f"Loaded model weights from {path}")
    return model
