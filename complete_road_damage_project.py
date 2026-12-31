"""
Road Damage Detection Dataset - complete data extraction and balancing pipeline.

Source: Kaggle dataset
  lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes
  https://www.kaggle.com/datasets/lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes

What this script does
---------------------
1. Downloads the dataset from Kaggle (only if the ZIP is not already present).
2. Extracts it and reads the YOLO annotation text files.
3. Cleans invalid annotations (for example a box with zero height).
4. Saves the cleaned annotations as a CSV file.
5. Checks class imbalance.
6. Creates an exactly balanced annotation CSV by random oversampling of the
   minority classes. Copied rows are clearly marked in the Record_Source
   column. This file is for tabular analysis and assignment checking.
7. Splits images into train / validation / test (70 / 15 / 15), stratified by
   the combination of classes present in each image. The split is done BEFORE
   balancing so that augmented copies cannot leak into validation or test.
8. Balances only the training set for YOLO object detection by adding
   augmented copies of training images (horizontal flip and brightness /
   contrast changes). Validation and test data are left unchanged, so model
   evaluation stays honest.
9. Writes charts, a split manifest, an augmentation manifest and a summary.

Why not SMOTE?
--------------
SMOTE creates synthetic rows in a table. It cannot create a real road image
with a correct bounding box, so it is not suitable for YOLO object detection.
For images, augmented copies of minority-class training images are used.

Example (local or Google Colab):
    python complete_road_damage_project.py --output-dir road_damage_output

If the Kaggle ZIP is already downloaded:
    python complete_road_damage_project.py \
        --data-zip road-damage-kaggle.zip \
        --output-dir road_damage_output
"""

import argparse
import collections
import csv
import json
import math
import os
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image, ImageEnhance

KAGGLE_DATASET = "lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes"
KAGGLE_DOWNLOAD_URL = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET}"
CLASS_NAMES = {0: "pothole", 1: "crack", 2: "manhole"}
RANDOM_SEED = 42
MAX_AUGMENTED_COPIES_PER_IMAGE = 3


def download_dataset(zip_path: Path) -> None:
    """Download the public Kaggle dataset ZIP if it is not already present."""
    if zip_path.exists() and zip_path.stat().st_size > 0:
        print(f"Using existing ZIP: {zip_path}")
        return
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading from Kaggle: {KAGGLE_DATASET}")
    urllib.request.urlretrieve(KAGGLE_DOWNLOAD_URL, zip_path)
    print(f"Downloaded: {zip_path} ({zip_path.stat().st_size / 1024 / 1024:.1f} MB)")


def extract_dataset(zip_path: Path, raw_dir: Path) -> Path:
    """Extract the ZIP and return the folder that contains images/ and labels-YOLO/."""
    marker = raw_dir / "data" / "labels-YOLO"
    if not marker.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(raw_dir)
    for candidate in [raw_dir / "data", raw_dir]:
        if (candidate / "images").exists() and (candidate / "labels-YOLO").exists():
            return candidate
    raise FileNotFoundError("Could not find images/ and labels-YOLO/ after extraction.")


def parse_annotations(data_dir: Path):
    """Read YOLO labels, clean invalid rows and return records plus quality info."""
    image_dir = data_dir / "images"
    label_dir = data_dir / "labels-YOLO"
    image_files = sorted(image_dir.glob("*.jpg"))
    label_files = sorted(label_dir.glob("*.txt"))
    image_stems = {p.stem for p in image_files}
    label_stems = {p.stem for p in label_files}

    records = []
    invalid_rows = []
    per_image = {}

    for label_file in label_files:
        stem = label_file.stem
        counts = collections.Counter()
        with open(label_file, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                parts = line.split()
                if len(parts) != 5:
                    invalid_rows.append(
                        {"Image_Name": stem + ".jpg", "Line": line_number,
                         "Row": line.strip(), "Reason": "not 5 values"})
                    continue
                class_id = int(float(parts[0]))
                x_center, y_center, width, height = map(float, parts[1:])
                values = [x_center, y_center, width, height]
                if class_id not in CLASS_NAMES:
                    invalid_rows.append(
                        {"Image_Name": stem + ".jpg", "Line": line_number,
                         "Row": line.strip(), "Reason": "unknown class id"})
                    continue
                if any(v < 0 or v > 1 for v in values) or width <= 0 or height <= 0:
                    invalid_rows.append(
                        {"Image_Name": stem + ".jpg", "Line": line_number,
                         "Row": line.strip(),
                         "Reason": "coordinate outside 0-1 or zero/negative box size"})
                    continue
                records.append({
                    "Image_Name": stem + ".jpg",
                    "Class_ID": class_id,
                    "Damage_Type": CLASS_NAMES[class_id],
                    "X_Center": x_center,
                    "Y_Center": y_center,
                    "Width": width,
                    "Height": height,
                })
                counts[class_id] += 1
        per_image[stem] = counts

    quality = {
        "image_files": len(image_files),
        "label_files": len(label_files),
        "images_without_label": len(image_stems - label_stems),
        "labels_without_image": len(label_stems - image_stems),
        "empty_label_files": sum(1 for c in per_image.values() if sum(c.values()) == 0),
        "raw_annotation_rows": len(records) + len(invalid_rows),
        "invalid_rows_removed": len(invalid_rows),
        "invalid_row_details": invalid_rows,
        "clean_annotation_rows": len(records),
    }
    return pd.DataFrame(records), per_image, quality


def class_counts(df: pd.DataFrame) -> dict:
    counts = df["Damage_Type"].value_counts().to_dict()
    return {CLASS_NAMES[i]: int(counts.get(CLASS_NAMES[i], 0)) for i in range(3)}


def make_exactly_balanced_csv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Random oversampling of minority classes up to the majority class count.

    Every original row is kept once. Extra copied rows are marked as
    Oversampled_Copy so nobody mistakes them for new real annotations.
    """
    target = df["Damage_Type"].value_counts().max()
    parts = []
    for damage_type, group in df.groupby("Damage_Type"):
        original = group.copy()
        original["Record_Source"] = "Original"
        parts.append(original)
        missing = int(target - len(group))
        if missing > 0:
            copied = group.sample(n=missing, replace=True, random_state=RANDOM_SEED).copy()
            copied["Record_Source"] = "Oversampled_Copy"
            parts.append(copied)
    balanced = pd.concat(parts, ignore_index=True)
    balanced = balanced.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    return balanced


def stratified_image_split(per_image: dict):
    """
    70/15/15 image split, stratified by the combination of classes in an image.

    Example combinations: crack only, pothole+crack, pothole+crack+manhole.
    Splitting by image (not by annotation row) prevents the same image from
    appearing in both training and test data.
    """
    rng = random.Random(RANDOM_SEED)
    combinations = collections.defaultdict(list)
    for stem, counts in per_image.items():
        combinations[tuple(sorted(counts.keys()))].append(stem)

    splits = {"train": [], "val": [], "test": []}
    for combination in sorted(combinations):
        stems = sorted(combinations[combination])
        rng.shuffle(stems)
        n = len(stems)
        raw = [n * 0.70, n * 0.15, n * 0.15]
        allocation = [math.floor(x) for x in raw]
        remainder = n - sum(allocation)
        order = sorted(range(3), key=lambda i: raw[i] - allocation[i], reverse=True)
        for i in order[:remainder]:
            allocation[i] += 1
        splits["train"].extend(stems[:allocation[0]])
        splits["val"].extend(stems[allocation[0]:allocation[0] + allocation[1]])
        splits["test"].extend(stems[allocation[0] + allocation[1]:])

    for name in splits:
        splits[name] = sorted(splits[name])
    return splits


def counts_for_stems(stems, per_image) -> collections.Counter:
    total = collections.Counter()
    for stem in stems:
        total.update(per_image[stem])
    return total


def plan_training_augmentation(train_stems, per_image):
    """
    Greedily choose augmented copies of training images.

    At each step the image copy that most reduces the variance between the
    three class counts is selected. At most 3 augmented copies of any one
    original image are allowed. The process stops when no copy improves
    the balance.
    """
    counts = counts_for_stems(train_stems, per_image)
    used = collections.Counter()
    plan = []  # list of (stem, copy_number)

    def variance_score(counter):
        values = [counter[i] for i in range(3)]
        mean = sum(values) / 3
        return sum((value - mean) ** 2 for value in values)

    current_score = variance_score(counts)
    while True:
        best_stem = None
        best_counts = None
        best_score = current_score
        for stem in train_stems:  # train_stems is sorted: deterministic ties
            if used[stem] >= MAX_AUGMENTED_COPIES_PER_IMAGE:
                continue
            trial = counts.copy()
            trial.update(per_image[stem])
            score = variance_score(trial)
            if score < best_score - 1e-9:
                best_stem = stem
                best_counts = trial
                best_score = score
        if best_stem is None:
            break
        used[best_stem] += 1
        plan.append((best_stem, used[best_stem]))
        counts = best_counts
        current_score = best_score

    return plan, counts


def augmented_label_lines(label_path: Path, flip: bool):
    """Return cleaned YOLO label lines, flipping x_center when needed."""
    lines = []
    with open(label_path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) != 5:
                continue
            class_id = int(float(parts[0]))
            x_center, y_center, width, height = map(float, parts[1:])
            if width <= 0 or height <= 0:
                continue
            if flip:
                x_center = 1.0 - x_center
            lines.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    return lines


def save_augmented_copy(data_dir: Path, stem: str, copy_number: int,
                        out_image: Path, out_label: Path) -> str:
    """
    Create one augmented image and its matching label file.

    Copy 1: horizontal flip
    Copy 2: brightness and contrast increase
    Copy 3: horizontal flip with brightness and contrast decrease
    """
    source_image = data_dir / "images" / f"{stem}.jpg"
    source_label = data_dir / "labels-YOLO" / f"{stem}.txt"
    with Image.open(source_image) as image:
        image = image.convert("RGB")
        if copy_number == 1:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            transform = "horizontal_flip"
            flip = True
        elif copy_number == 2:
            image = ImageEnhance.Brightness(image).enhance(1.15)
            image = ImageEnhance.Contrast(image).enhance(1.10)
            transform = "brightness_1.15_contrast_1.10"
            flip = False
        else:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            image = ImageEnhance.Brightness(image).enhance(0.85)
            image = ImageEnhance.Contrast(image).enhance(0.95)
            transform = "horizontal_flip_brightness_0.85_contrast_0.95"
            flip = True
        out_image.parent.mkdir(parents=True, exist_ok=True)
        image.save(out_image, quality=92)

    out_label.parent.mkdir(parents=True, exist_ok=True)
    lines = augmented_label_lines(source_label, flip=flip)
    out_label.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return transform


def link_or_copy(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    if mode == "copy":
        shutil.copy2(source, destination)
    else:
        os.symlink(source.resolve(), destination)


def write_clean_label(source_label: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = augmented_label_lines(source_label, flip=False)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_yolo_dataset(data_dir: Path, output_dir: Path, splits: dict,
                       augmentation_plan, mode: str):
    """Create a YOLO-ready folder and return the augmentation manifest rows."""
    yolo_dir = output_dir / "yolo_dataset"
    manifest_rows = []

    for split_name, stems in splits.items():
        for stem in stems:
            link_or_copy(data_dir / "images" / f"{stem}.jpg",
                         yolo_dir / "images" / split_name / f"{stem}.jpg", mode)
            write_clean_label(data_dir / "labels-YOLO" / f"{stem}.txt",
                              yolo_dir / "labels" / split_name / f"{stem}.txt")

    for stem, copy_number in augmentation_plan:
        new_stem = f"{stem}__aug{copy_number}"
        transform = save_augmented_copy(
            data_dir, stem, copy_number,
            yolo_dir / "images" / "train" / f"{new_stem}.jpg",
            yolo_dir / "labels" / "train" / f"{new_stem}.txt")
        manifest_rows.append({
            "Augmented_Image": new_stem + ".jpg",
            "Source_Image": stem + ".jpg",
            "Copy_Number": copy_number,
            "Transform": transform,
            "Split": "train",
        })

    (yolo_dir / "data.yaml").write_text(
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: pothole\n"
        "  1: crack\n"
        "  2: manhole\n",
        encoding="utf-8")
    return manifest_rows


def summary_rows(stage: str, counts: dict):
    total = sum(counts.values())
    return [{
        "Stage": stage,
        "Damage_Type": name,
        "Annotation_Count": counts[name],
        "Percentage": round(counts[name] / total * 100, 2) if total else 0,
    } for name in ["pothole", "crack", "manhole"]]


def make_charts(output_dir: Path, before: dict, after_csv: dict,
                train_before: dict, train_after: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Pothole", "Crack", "Manhole"]
    keys = ["pothole", "crack", "manhole"]
    colours = ["#2563eb", "#f59e0b", "#16a34a"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for axis, title, first, second, first_label, second_label in [
        (axes[0], "Full dataset annotations", before, after_csv,
         "Original cleaned", "Balanced CSV"),
        (axes[1], "Training set annotations", train_before, train_after,
         "Train before balancing", "Train after augmentation"),
    ]:
        x = range(3)
        width = 0.38
        bars1 = axis.bar([i - width / 2 for i in x], [first[k] for k in keys],
                         width=width, label=first_label, color="#94a3b8")
        bars2 = axis.bar([i + width / 2 for i in x], [second[k] for k in keys],
                         width=width, label=second_label, color="#2563eb")
        axis.set_xticks(list(x))
        axis.set_xticklabels(labels)
        axis.set_title(title)
        axis.set_ylabel("Annotation count")
        axis.legend(fontsize=8)
        axis.spines[["top", "right"]].set_visible(False)
        for bars in [bars1, bars2]:
            for bar in bars:
                axis.annotate(f"{int(bar.get_height()):,}",
                              (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                              ha="center", va="bottom", fontsize=8)
        axis.set_ylim(0, max(max(first.values()), max(second.values())) * 1.18)
    fig.tight_layout()
    fig.savefig(output_dir / "class_balance_before_after.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-zip", default="road-damage-kaggle.zip",
                        help="Path to the Kaggle ZIP (downloaded if missing)")
    parser.add_argument("--raw-dir", default="road_damage_raw",
                        help="Folder where the ZIP is extracted")
    parser.add_argument("--output-dir", default="road_damage_output",
                        help="Folder for CSV files, charts and the YOLO dataset")
    parser.add_argument("--yolo-mode", choices=["symlink", "copy", "none"],
                        default="symlink",
                        help="How original images are placed in yolo_dataset")
    args = parser.parse_args()

    zip_path = Path(args.data_zip)
    raw_dir = Path(args.raw_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    download_dataset(zip_path)
    data_dir = extract_dataset(zip_path, raw_dir)

    df, per_image, quality = parse_annotations(data_dir)
    original_counts = class_counts(df)
    print("Cleaned class counts:", original_counts)

    df.to_csv(output_dir / "road_damage_annotations_cleaned.csv", index=False)

    balanced_df = make_exactly_balanced_csv(df)
    balanced_counts = class_counts(balanced_df)
    balanced_df.to_csv(output_dir / "road_damage_balanced_annotations.csv", index=False)
    print("Balanced CSV class counts:", balanced_counts)

    splits = stratified_image_split(per_image)
    split_rows = []
    split_counts = {}
    for split_name, stems in splits.items():
        counter = counts_for_stems(stems, per_image)
        split_counts[split_name] = {CLASS_NAMES[i]: int(counter[i]) for i in range(3)}
        for stem in stems:
            split_rows.append({
                "Image_Name": stem + ".jpg",
                "Split": split_name,
                "Pothole_Count": int(per_image[stem][0]),
                "Crack_Count": int(per_image[stem][1]),
                "Manhole_Count": int(per_image[stem][2]),
                "Total_Annotations": int(sum(per_image[stem].values())),
            })
    pd.DataFrame(split_rows).sort_values(["Split", "Image_Name"]).to_csv(
        output_dir / "split_manifest.csv", index=False)

    augmentation_plan, balanced_train_counter = plan_training_augmentation(
        splits["train"], per_image)
    train_before = split_counts["train"]
    train_after = {CLASS_NAMES[i]: int(balanced_train_counter[i]) for i in range(3)}
    print("Train before balancing:", train_before)
    print("Augmented training copies added:", len(augmentation_plan))
    print("Train after balancing:", train_after)

    if args.yolo_mode != "none":
        manifest_rows = build_yolo_dataset(
            data_dir, output_dir, splits, augmentation_plan, args.yolo_mode)
    else:
        # Still write the manifest so the plan can be checked without images.
        transforms = {1: "horizontal_flip",
                      2: "brightness_1.15_contrast_1.10",
                      3: "horizontal_flip_brightness_0.85_contrast_0.95"}
        manifest_rows = [{
            "Augmented_Image": f"{stem}__aug{copy_number}.jpg",
            "Source_Image": stem + ".jpg",
            "Copy_Number": copy_number,
            "Transform": transforms[copy_number],
            "Split": "train",
        } for stem, copy_number in augmentation_plan]

    pd.DataFrame(manifest_rows).to_csv(
        output_dir / "augmented_train_manifest.csv", index=False)

    rows = []
    rows += summary_rows("Original cleaned full dataset", original_counts)
    rows += summary_rows("Balanced annotation CSV", balanced_counts)
    rows += summary_rows("Train before balancing", train_before)
    rows += summary_rows("Train after augmentation balancing", train_after)
    rows += summary_rows("Validation (unchanged)", split_counts["val"])
    rows += summary_rows("Test (unchanged)", split_counts["test"])
    pd.DataFrame(rows).to_csv(output_dir / "class_balance_summary.csv", index=False)

    make_charts(output_dir, original_counts, balanced_counts, train_before, train_after)

    total_clean = sum(original_counts.values())
    class_weights = {
        name: round(total_clean / (3 * count), 3)
        for name, count in original_counts.items()
    }
    summary = {
        "source": KAGGLE_DATASET,
        "quality": quality,
        "original_cleaned_counts": original_counts,
        "imbalance_ratio_max_to_min": round(
            max(original_counts.values()) / min(original_counts.values()), 2),
        "balanced_csv_counts": balanced_counts,
        "balanced_csv_total_rows": int(len(balanced_df)),
        "oversampled_copies_added": int(
            (balanced_df["Record_Source"] == "Oversampled_Copy").sum()),
        "split_images": {name: len(stems) for name, stems in splits.items()},
        "split_annotation_counts": split_counts,
        "augmented_training_copies_added": len(augmentation_plan),
        "balanced_train_counts": train_after,
        "balanced_train_total_annotations": int(sum(train_after.values())),
        "balanced_train_total_images": len(splits["train"]) + len(augmentation_plan),
        "suggested_class_weights": class_weights,
        "random_seed": RANDOM_SEED,
    }
    with open(output_dir / "project_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Done. Outputs are in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
