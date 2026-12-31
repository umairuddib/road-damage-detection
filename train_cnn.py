"""
Road Damage CNN training (multi-label).

Ek image mein ek se zyada damage ho sakta hai (maslan pothole + crack),
is liye model 3 alag probabilities deta hai:
    Pothole | Crack | Manhole

Model: MobileNetV3-Small CNN (pretrained backbone, trained classifier head)
Dataset: Kaggle Road Damage dataset ke images + YOLO labels.

Run:
    python train_cnn.py
    python train_cnn.py --data-dir data/raw/data --epochs 40
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CLASS_NAMES = ["Pothole", "Crack", "Manhole"]
BASE_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def read_labels(data_dir: Path):
    image_dir = data_dir / "images"
    label_dir = data_dir / "labels-YOLO"
    items = []
    for image_path in sorted(image_dir.glob("*.jpg")):
        label_path = label_dir / (image_path.stem + ".txt")
        if not label_path.exists():
            continue
        target = np.zeros(3, dtype=np.float32)
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 5:
                class_id = int(float(parts[0]))
                if 0 <= class_id < 3:
                    target[class_id] = 1.0
        if target.sum() > 0:
            items.append((image_path, target))
    return items


def split_items(items, seed=42):
    """split_manifest.csv ho to wahi split, warna 70/15/15 random split."""
    manifest = BASE_DIR / "split_manifest.csv"
    if manifest.exists():
        import csv

        split_of = {}
        with open(manifest, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                split_of[row["Image_Name"]] = row["Split"].strip().lower()
        train = [x for x in items if split_of.get(x[0].name) == "train"]
        val = [x for x in items if split_of.get(x[0].name) in ("val", "validation")]
        test = [x for x in items if split_of.get(x[0].name) == "test"]
        if train and val and test:
            return train, val, test
    rng = random.Random(seed)
    shuffled = items[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    return shuffled[: int(n * 0.70)], shuffled[int(n * 0.70): int(n * 0.85)], shuffled[int(n * 0.85):]


class RoadDataset(Dataset):
    def __init__(self, items, train=False):
        self.items = items
        steps = [transforms.Resize((224, 224))]
        if train:
            steps += [
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.25, contrast=0.25),
            ]
        steps += [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ]
        self.transform = transforms.Compose(steps)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, target = self.items[index]
        image = Image.open(path).convert("RGB")
        return self.transform(image), torch.tensor(target)


def build_model():
    model = models.mobilenet_v3_small(
        weights=models.MobileNet_V3_Small_Weights.DEFAULT
    )
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, 3)
    return model


@torch.no_grad()
def predict_all(model, loader):
    model.eval()
    probs, targets = [], []
    for images, labels in loader:
        logits = model(images.to(DEVICE))
        probs.append(torch.sigmoid(logits).cpu().numpy())
        targets.append(labels.numpy())
    return np.vstack(probs), np.vstack(targets)


def best_thresholds(probs, targets):
    thresholds = []
    for i in range(3):
        best_t, best_f1 = 0.5, -1.0
        for t in np.arange(0.40, 0.81, 0.05):
            pred = (probs[:, i] >= t).astype(int)
            tp = int(((pred == 1) & (targets[:, i] == 1)).sum())
            fp = int(((pred == 1) & (targets[:, i] == 0)).sum())
            fn = int(((pred == 0) & (targets[:, i] == 1)).sum())
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            if f1 > best_f1:
                best_t, best_f1 = float(t), float(f1)
        thresholds.append(round(best_t, 2))
    return thresholds


def metrics(probs, targets, thresholds):
    pred = (probs >= np.array(thresholds)).astype(int)
    result = {}
    for i, name in enumerate(CLASS_NAMES):
        tp = int(((pred[:, i] == 1) & (targets[:, i] == 1)).sum())
        fp = int(((pred[:, i] == 1) & (targets[:, i] == 0)).sum())
        fn = int(((pred[:, i] == 0) & (targets[:, i] == 1)).sum())
        tn = int(((pred[:, i] == 0) & (targets[:, i] == 0)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        result[name] = {
            "accuracy": round(float((tp + tn) / max(tp + tn + fp + fn, 1)), 4),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "support_positive": int(targets[:, i].sum()),
        }
    result["exact_match_accuracy"] = round(
        float((pred == targets).all(axis=1).mean()), 4
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(BASE_DIR / "data" / "raw" / "data"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", default=str(BASE_DIR / "road_damage_cnn.pth"))
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    items = read_labels(Path(args.data_dir))
    train_items, val_items, test_items = split_items(items)
    print(f"Images: total={len(items)} train={len(train_items)} "
          f"val={len(val_items)} test={len(test_items)}")
    print("Device:", DEVICE)

    # Tez training: frozen CNN backbone se features ek dafa nikaal lo,
    # phir sirf classifier head train karo. Train images ki 3 copies
    # (original, flipped, brightness change) augmentation ke liye hain.
    model = build_model().to(DEVICE)
    for param in model.features.parameters():
        param.requires_grad = False
    model.eval()

    def extract_features(items, variants=1):
        features, targets = [], []
        base = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
        batch_images, batch_targets = [], []

        def flush():
            if not batch_images:
                return
            with torch.no_grad():
                tensor = torch.stack(batch_images).to(DEVICE)
                feats = model.avgpool(model.features(tensor)).flatten(1)
            features.append(feats.cpu())
            targets.append(torch.tensor(np.vstack(batch_targets)))
            batch_images.clear(); batch_targets.clear()

        for path, target in items:
            image = Image.open(path).convert("RGB")
            copies = [image]
            if variants >= 2:
                copies.append(image.transpose(Image.FLIP_LEFT_RIGHT))
            if variants >= 3:
                from PIL import ImageEnhance
                copies.append(ImageEnhance.Brightness(image).enhance(1.25))
            for copy in copies:
                batch_images.append(base(copy))
                batch_targets.append(target)
                if len(batch_images) >= 64:
                    flush()
        flush()
        return torch.vstack(features), torch.vstack(targets)

    print("CNN features nikaal raha hun...")
    train_x, train_y = extract_features(train_items, variants=3)
    val_x, val_y = extract_features(val_items)
    test_x, test_y = extract_features(test_items)
    print("Features ready:", tuple(train_x.shape), tuple(val_x.shape), tuple(test_x.shape))

    head = model.classifier.to(DEVICE)
    train_targets = train_y.numpy()
    pos = train_targets.sum(axis=0)
    neg = len(train_targets) - pos
    pos_weight = torch.tensor(neg / np.maximum(pos, 1), dtype=torch.float32).to(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    def head_probs(features):
        head.eval()
        with torch.no_grad():
            return torch.sigmoid(head(features.to(DEVICE))).cpu().numpy()

    best_val_f1, best_state = -1.0, None
    train_x_dev, train_y_dev = train_x.to(DEVICE), train_y.to(DEVICE)
    for epoch in range(1, args.epochs + 1):
        head.train()
        permutation = torch.randperm(len(train_x_dev), device=DEVICE)
        total_loss = 0.0
        for start in range(0, len(train_x_dev), args.batch_size):
            idx = permutation[start:start + args.batch_size]
            optimizer.zero_grad()
            loss = loss_fn(head(train_x_dev[idx]), train_y_dev[idx])
            loss.backward()
            optimizer.step()
            total_loss += float(loss) * len(idx)
        scheduler.step()
        val_probs = head_probs(val_x)
        val_targets = val_y.numpy()
        thresholds = best_thresholds(val_probs, val_targets)
        val_metrics = metrics(val_probs, val_targets, thresholds)
        mean_f1 = float(np.mean([val_metrics[n]["f1"] for n in CLASS_NAMES]))
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:02d}/{args.epochs} loss={total_loss/len(train_x):.4f} "
                  f"val_mean_F1={mean_f1:.4f} thresholds={thresholds}")
        if mean_f1 > best_val_f1:
            best_val_f1 = mean_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    head = model.classifier.to(DEVICE)
    val_probs, val_targets = head_probs(val_x), val_y.numpy()
    thresholds = best_thresholds(val_probs, val_targets)
    test_probs, test_targets = head_probs(test_x), test_y.numpy()

    info = {
        "model": "MobileNetV3-Small CNN, multi-label classifier",
        "classes": CLASS_NAMES,
        "thresholds": thresholds,
        "train_images": len(train_items),
        "validation_images": len(val_items),
        "test_images": len(test_items),
        "validation_metrics": metrics(val_probs, val_targets, thresholds),
        "test_metrics": metrics(test_probs, test_targets, thresholds),
        "note": "Dataset ki har image mein damage hai, normal road class nahi hai. "
                "Low confidence ka matlab hai model ko clear damage nazar nahi aya, "
                "ye guarantee nahi ke road bilkul theek hai.",
    }
    torch.save(model.state_dict(), args.output)
    info_path = Path(args.output).with_name("model_info.json")
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    print("Saved:", args.output)
    print("Saved:", info_path)


if __name__ == "__main__":
    main()
