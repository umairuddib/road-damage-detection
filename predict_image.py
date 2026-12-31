"""Ek image par CNN prediction test karne ke liye.

Run:
    python predict_image.py meri_road_photo.jpg
"""

import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent
CLASS_NAMES = ["Pothole", "Crack", "Manhole"]


def main():
    if len(sys.argv) < 2:
        print("Image ka path do, maslan: python predict_image.py photo.jpg")
        return
    image_path = Path(sys.argv[1])
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 3)
    model.load_state_dict(
        torch.load(BASE_DIR / "road_damage_cnn.pth", map_location="cpu")
    )
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    tensor = transform(Image.open(image_path).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probabilities = torch.sigmoid(model(tensor))[0].tolist()

    thresholds = [0.5, 0.5, 0.5]
    info_path = BASE_DIR / "model_info.json"
    if info_path.exists():
        thresholds = json.loads(info_path.read_text(encoding="utf-8")).get(
            "thresholds", thresholds
        )

    print("Image:", image_path)
    found = []
    for name, probability, threshold in zip(CLASS_NAMES, probabilities, thresholds):
        print(f"{name}: {probability * 100:.1f}%")
        if probability >= threshold:
            found.append(name)
    if found:
        print("CNN ke mutabiq is image mein hai:", ", ".join(found))
    else:
        print("Model ko koi clear Pothole, Crack ya Manhole nazar nahi aya.")


if __name__ == "__main__":
    main()
