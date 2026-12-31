# Road Damage Detection

A CNN project that detects **Pothole**, **Crack** and **Manhole** damage in road images.

- Dataset: Kaggle "Road Damage Dataset: Potholes, Cracks and Manholes" — 2,009 road images, 4,736 clean annotations.
- Class imbalance (Pothole 26.63% / Crack 53.17% / Manhole 20.20%) was fixed by balancing to 2,518 records per class (7,554 total) and augmenting the training set to 2,574 images.
- Split before balancing to avoid data leakage: 1,407 train / 303 validation / 299 test.
- Model: MobileNetV3-Small CNN, multi-label classifier (one image can contain more than one damage type).
- Test accuracy: Pothole 64.9%, Crack 80.9%, Manhole 76.6%. Road / non-road check: 97.5% — non-road images are rejected with an error.

## Live web version

`index.html` + `road_damage_cnn.onnx` run the CNN directly in the browser (ONNX Runtime Web), so the site works on static hosting such as Netlify. Upload a road image or click a sample image to get prediction percentages.

## Run locally (Streamlit dashboard)

```powershell
python -m pip install streamlit pandas pillow matplotlib
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m streamlit run dashboard.py
```

Then open http://localhost:8501

## Files

- `dashboard.py` — Streamlit dashboard with image-upload CNN prediction and road check
- `complete_road_damage_project.py` — dataset extraction, cleaning and class balancing pipeline
- `train_cnn.py` — CNN training code
- `predict_image.py` — predict a single image from the command line
- `export_onnx.py` — export the trained model to ONNX for the web version
- `road_damage_cnn.pth` — trained PyTorch model
- `road_damage_cnn.onnx` — trained model for in-browser prediction
- `model_info.json` — thresholds and measured metrics
- `Road_Damage_Project_Report_English_With_Diagrams.pdf` — project report with diagrams

Note: the training data contains damaged road images only; there is no normal-road class, so low damage confidence does not guarantee a road is completely fine.
