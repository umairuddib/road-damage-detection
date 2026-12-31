"""Export trained CNN to ONNX for in-browser prediction (Netlify static site).
Outputs: logits (3) and feature vector (576) for the road similarity check.
Also writes web/ref_feature.json (mean normalized feature of sample road images).
"""
import json
from pathlib import Path

import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image

BASE = Path(__file__).resolve().parent


class Wrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        f = self.model.avgpool(self.model.features(x)).flatten(1)
        logits = self.model.classifier(f)
        return logits, f


def main():
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 3)
    model.load_state_dict(torch.load(BASE / "road_damage_cnn.pth", map_location="cpu"))
    model.eval()
    wrapper = Wrapper(model).eval()

    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        wrapper, dummy, BASE / "web" / "road_damage_cnn.onnx",
        input_names=["input"], output_names=["logits", "features"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}, "features": {0: "batch"}},
        opset_version=17, dynamo=False,
    )

    tf = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    feats = []
    for p in sorted((BASE / "sample_test_images").glob("*.jpg")):
        x = tf(Image.open(p).convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            _, f = wrapper(x)
        feats.append(nn.functional.normalize(f, dim=1))
    ref = nn.functional.normalize(torch.cat(feats).mean(0, keepdim=True), dim=1)[0]
    (BASE / "web" / "ref_feature.json").write_text(
        json.dumps([round(float(v), 6) for v in ref]), encoding="utf-8")
    print("ONNX exported, ref feature dim:", len(ref))


if __name__ == "__main__":
    main()
