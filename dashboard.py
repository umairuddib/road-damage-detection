"""
Road Damage Detection Dashboard (Streamlit)

Run in PowerShell, from the project folder:
    python -m pip install streamlit pandas pillow matplotlib
    python -m streamlit run dashboard.py

The dashboard shows verified project results even before the dataset code
is run. If the road_damage_output folder exists beside this file, it also
shows the generated CSV files and chart.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "road_damage_output"

st.set_page_config(page_title="Road Damage Dashboard", page_icon="🛣️", layout="wide")

st.title("🛣️ Road Damage Detection Dashboard")
st.caption(
    "Data Scraping, Extraction and Class Balancing  |  "
    "HAMZA HUSSAIN KHAN (BSE-25F-028)  |  Data Structures Theory SE-3A  |  "
    "Instructor: Sir Ameen Chhajro"
)
st.write(
    "Source: Kaggle dataset "
    "[Road Damage Dataset: Potholes, Cracks and Manholes]"
    "(https://www.kaggle.com/datasets/lorenzoarcioni/"
    "road-damage-dataset-potholes-cracks-and-manholes)"
)

# ---------------------------------------------------------------
# CNN Prediction: user image upload kare, model bataye kya hai
# ---------------------------------------------------------------
CLASS_NAMES = ["Pothole", "Crack", "Manhole"]
CLASS_ROMAN = {
    "Pothole": "Pothole",
    "Crack": "Crack",
    "Manhole": "Manhole",
}
MODEL_PATH = BASE_DIR / "road_damage_cnn.pth"
MODEL_INFO_PATH = BASE_DIR / "model_info.json"


@st.cache_resource(show_spinner="Loading CNN model...")
def load_cnn_model():
    import torch
    from torch import nn
    from torchvision import models

    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 3)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model


def predict_image(image):
    import torch
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    tensor = transform(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probabilities = torch.sigmoid(load_cnn_model()(tensor))[0].tolist()
    return probabilities



def road_similarity(image):
    import torch
    from torchvision import transforms
    refs = sorted((BASE_DIR / "sample_test_images").glob("*.jpg")) or sorted(BASE_DIR.glob("test_*.jpg"))
    if not refs:
        return None
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    model = load_cnn_model()
    def feat(img):
        x = tf(img.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            f = model.avgpool(model.features(x)).flatten(1)
        return torch.nn.functional.normalize(f, dim=1)
    ref = torch.cat([feat(Image.open(r)) for r in refs])
    ref = torch.nn.functional.normalize(ref.mean(0, keepdim=True), dim=1)
    return float((feat(image) @ ref.T)[0, 0])

st.header("📷 Upload an Image, CNN Will Predict")
st.write(
    "Upload a road photo. The CNN model will tell whether the image contains a "
    "**Pothole**, **Crack** or **Manhole**, "
    "with a confidence percentage for each. An image can contain more than "
    "one type of damage."
)

thresholds = [0.5, 0.5, 0.5]
if MODEL_INFO_PATH.exists():
    try:
        thresholds = json.loads(
            MODEL_INFO_PATH.read_text(encoding="utf-8")
        ).get("thresholds", thresholds)
    except Exception:
        pass

uploaded_file = st.file_uploader(
    "Choose a road image (JPG / PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    uploaded_image = Image.open(uploaded_file)
    left_img, right_result = st.columns([1, 1])
    with left_img:
        st.image(uploaded_image, caption="Uploaded image",
                 use_container_width=True)
    with right_result:
        if not MODEL_PATH.exists():
            st.error(
                "Model file road_damage_cnn.pth was not found. "
                "First run python train_cnn.py to create the model, "
                "or keep the model file in the same folder as dashboard.py."
            )
        else:
            try:
                probabilities = predict_image(uploaded_image)
            except ImportError:
                st.error(
                    "PyTorch is not installed. Run this command in PowerShell: "
                    "python -m pip install torch torchvision "
                    "--index-url https://download.pytorch.org/whl/cpu"
                )
                probabilities = None
            if probabilities is not None:
                sim = road_similarity(uploaded_image)
                if sim is not None and sim < 0.55:
                    st.error('Error: This does not look like a road image. Please upload only a road image.')
                    st.write(f'Road similarity: {sim * 100:.1f}% (at least 55% is required)')
                    probabilities = None
            if probabilities is not None:
                found = []
                for name, probability, threshold in zip(
                        CLASS_NAMES, probabilities, thresholds):
                    percent = probability * 100
                    st.write(f"**{CLASS_ROMAN[name]}: {percent:.1f}%**")
                    st.progress(min(max(probability, 0.0), 1.0))
                    if probability >= threshold:
                        found.append((name, percent))
                if found:
                    names_text = ", ".join(
                        f"{CLASS_ROMAN[name]} ({percent:.1f}%)"
                        for name, percent in found
                    )
                    st.success(f"✅ According to the CNN, this image contains: {names_text}")
                else:
                    st.warning(
                        "⚠️ The model did not find any clear Pothole, Crack "
                        "or Manhole in this image. Note: the training data had "
                        "no normal road class, so this does not "
                        "guarantee that the road is completely fine."
                    )

st.divider()

# KPI cards (verified results)
col1, col2, col3, col4 = st.columns(4)
col1.metric("Road Images", "2,009")
col2.metric("Clean Annotations", "4,736", help="4,737 raw minus 1 invalid zero-height box")
col3.metric("Balanced CSV Rows", "7,554", help="2,518 records per class")
col4.metric("Balanced Train Images", "2,574", help="1,407 original + 1,167 augmented")

st.divider()

# Class imbalance before and after balancing
st.header("Class Imbalance: Before and After Balancing")
balance_df = pd.DataFrame({
    "Class": ["Pothole", "Crack", "Manhole"],
    "Original Cleaned": [1261, 2518, 957],
    "Original %": [26.63, 53.17, 20.20],
    "Balanced CSV": [2518, 2518, 2518],
    "Train Before": [854, 1759, 664],
    "Train After Augmentation": [1848, 1849, 1848],
})
left, right = st.columns([1, 1])
with left:
    st.dataframe(balance_df, use_container_width=True, hide_index=True)
    st.info(
        "Original imbalance ratio: 2.63 (crack / manhole). "
        "After balancing, every class is almost exactly one third of the data."
    )
with right:
    chart_data = balance_df.set_index("Class")[["Original Cleaned", "Balanced CSV"]]
    st.bar_chart(chart_data)

chart_path = OUTPUT_DIR / "class_balance_before_after.png"
if not chart_path.exists():
    chart_path = BASE_DIR / "class_balance_before_after.png"
if chart_path.exists():
    st.image(str(chart_path), caption="Class counts before and after balancing",
             use_container_width=True)

st.divider()

# Dataset split
st.header("Train / Validation / Test Split")
st.write(
    "Images were split **before** balancing, so augmented copies cannot leak "
    "into validation or test data. Only the training set was balanced."
)
split_df = pd.DataFrame({
    "Split": ["Train", "Validation", "Test", "Total"],
    "Images": [1407, 303, 299, 2009],
    "Pothole": [854, 215, 192, 1261],
    "Crack": [1759, 388, 371, 2518],
    "Manhole": [664, 147, 146, 957],
    "Total Annotations": [3277, 750, 709, 4736],
})
st.dataframe(split_df, use_container_width=True, hide_index=True)

st.success(
    "Balanced training set: 2,574 images and 5,545 annotations "
    "(Pothole 1,848 | Crack 1,849 | Manhole 1,848). "
    "Validation and test sets are unchanged."
)

# Sample images
sample_path = BASE_DIR / "sample_annotated_images.jpg"
if sample_path.exists():
    st.header("Sample Annotated Images")
    st.image(str(sample_path),
             caption="Pothole, crack and manhole bounding boxes",
             use_container_width=True)

st.divider()

# Generated files, if the main code has been run
st.header("Generated Data Files")
csv_files = [
    "road_damage_annotations_cleaned.csv",
    "road_damage_balanced_annotations.csv",
    "split_manifest.csv",
    "augmented_train_manifest.csv",
    "class_balance_summary.csv",
]
found_any = False
for filename in csv_files:
    path = OUTPUT_DIR / filename
    if not path.exists():
        path = BASE_DIR / filename
    if path.exists():
        found_any = True
        with st.expander(filename):
            try:
                preview = pd.read_csv(path, nrows=10)
                st.dataframe(preview, use_container_width=True)
            except Exception as error:
                st.warning(f"Preview could not be loaded: {error}")
            st.download_button(
                label=f"Download {filename}",
                data=path.read_bytes(),
                file_name=filename,
                mime="text/csv",
                key=filename,
            )

if not found_any:
    st.warning(
        "CSV files were not found beside dashboard.py. "
        "Run complete_road_damage_project.py first, or keep the CSV files "
        "in the same folder as dashboard.py."
    )

st.divider()
st.header("Method Summary")
st.markdown(
    """
    - Downloaded the Road Damage dataset from **Kaggle**.
    - Extracted **4,737** YOLO annotation rows from 2,009 label files.
    - Removed **1 invalid** annotation with zero height.
    - Measured imbalance: crack 53.17%, pothole 26.63%, manhole 20.20%.
    - Created an exactly balanced CSV by **random oversampling**,
      with copied rows marked as `Oversampled_Copy`.
    - Split images **70% train / 15% validation / 15% test** before balancing.
    - Balanced only the training set with **1,167 augmented images**
      (horizontal flip and brightness/contrast changes).
    - **SMOTE was not used** for images, because it cannot create a real
      road image with a correct bounding box.
    - No model was trained in this stage and no accuracy is claimed.
      The balanced YOLO dataset is ready for future training.
    """
)
