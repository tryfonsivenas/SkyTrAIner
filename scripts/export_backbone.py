"""Make tello_gesture/assets/mobilenet_v2_features.onnx from torchvision.

Run once on a computer with internet and torch (the setup script installs it):
    python scripts/export_backbone.py
Pass --random to make a file with untrained weights (tests only).
"""

import sys
from pathlib import Path

import torch
import torchvision

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tello_gesture" / "assets" / "mobilenet_v2_features.onnx"


class Features(torch.nn.Module):
    def __init__(self, random=False):
        super().__init__()
        w = None if random else torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V2
        self.f = torchvision.models.mobilenet_v2(weights=w).features

    def forward(self, x):
        return self.f(x).mean(dim=(2, 3))


def main():
    m = Features(random="--random" in sys.argv).eval()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(m, torch.zeros(1, 3, 224, 224), str(OUT), input_names=["image"],
                      output_names=["features"], dynamic_axes={"image": {0: "n"}, "features": {0: "n"}},
                      opset_version=17, dynamo=False)
    print("saved", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
