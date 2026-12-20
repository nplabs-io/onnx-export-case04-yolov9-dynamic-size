"""The official YOLOv9t detector, prepared for ONNX export.

No wrapper and no code change: the model is exported exactly as ultralytics
builds it. Only the way the dynamic input size is DECLARED changes.
Output: raw [1, 84, N] (cx, cy, w, h in pixels + 80 class scores).
"""
import torch
from torch import nn

WEIGHTS = "yolov9t.pt"


def load_detector(weights: str = WEIGHTS) -> nn.Module:
    from ultralytics import YOLO

    det = YOLO(weights).model.float().eval()
    head = det.model[-1]
    head.export = True   # head returns one tensor [1, 84, N]
    head.format = "onnx"
    head.dynamic = True  # anchors are recomputed from the real feature-map size
    for p in det.parameters():
        p.requires_grad_(False)
    return det


class Detector(nn.Module):
    """Thin pass-through so the input is called `x` and the output is one tensor."""

    def __init__(self, det: nn.Module):
        super().__init__()
        self.det = det

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.det(x)
        return y[0] if isinstance(y, (tuple, list)) else y


def get_model(weights: str = WEIGHTS) -> nn.Module:
    return Detector(load_detector(weights)).eval()
