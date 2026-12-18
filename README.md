<<<<<<< HEAD
# AttireAI — Outfit Suggestion, Color Analysis & Segmentation Web App

A complete machine learning & computer vision mini-project combining **Image Segmentation**, **Random Forest Classification**, **Linear Regression**, a **FastAPI** web application (with **Image Upload** & **Live Webcam** capture), and an interactive **Jupyter Notebook**.

---

## Key Features

1. **Dual Input Modes (Upload & Live Webcam)**
   - Upload any outfit image (drag-and-drop or file picker) or use your **Live Webcam** while getting ready.
   - Includes an **Auto-check every 3.5s** mirror mode plus 3 one-click sample outfit presets (`Formal Classic`, `Neon Clash`, `Party Look`).
2. **Computer Vision Segmentation (`app/vision.py`)**
   - Uses **OpenCV GrabCut** foreground segmentation + skin-tone exclusion + spatial body partitioning to separate **Upper Garment** and **Lower Garment** zones.
   - Applies **K-Means clustering** to extract dominant RGB/HSV colors and Canny edge density to measure pattern/texture complexity.
   - Renders a live **Segmentation Overlay Image** highlighting the segmented silhouette and upper/lower zones.
3. **Random Forest Occasion Classifier (`app/ml_core.py`, `app/analyzer.py`)**
   - Classifies the outfit across 5 occasions: `Formal Meeting`, `Business Casual`, `Casual / Daily`, `Party / Night Out`, and `Traditional / Festive`.
   - Flags event mismatches with clear styling advice (*"If you are going to a Formal Meeting, you shouldn't wear..."* and *"Wear this instead..."*).
4. **Linear Regression Outfit Rating (0–10)**
   - Combines color harmony, contrast balance, garment neutrality, texture neatness, and Random Forest occasion alignment to predict an interpretable **Outfit Rating (0–10)**.
5. **Color Combination Critique**
   - Evaluates color wheel harmony (Classic Neutral, Monochromatic, Analogous, Complementary, or Clashing High-Saturation) and explains how to improve the pairing.

---

## Project Structure

```text
outfit-suggestion-app/
├── .vscode/
│   ├── launch.json                  # Press F5 in VS Code to run FastAPI or training script
│   └── settings.json
├── app/
│   ├── __init__.py
│   ├── main.py                      # FastAPI server & API routes
│   ├── ml_core.py                   # Feature schema, color theory, dataset & training pipeline
│   ├── vision.py                    # GrabCut segmentation, skin removal & K-Means color extraction
│   ├── analyzer.py                  # RF + LR inference and natural-language outfit suggestions
│   ├── templates/
│   │   └── index.html               # Web studio UI
│   └── static/
│       ├── styles.css
│       └── app.js                   # Upload, Drag-and-Drop, & Live Webcam capture logic
├── data/
│   └── outfit_dataset.csv           # Generated 1,800-sample fashion ML dataset
├── models/
│   ├── rf_occasion_classifier.joblib
│   ├── lr_rating_regressor.joblib
│   └── model_metadata.json
├── notebooks/
│   └── 01_outfit_ml_pipeline.ipynb  # Full EDA, RF & LR training, plots, and vision demo
├── train_models.py                  # Standalone script to regenerate data & retrain models
└── requirements.txt
```

---

## Running in VS Code

1. Open the folder `outfit-suggestion-app` in **VS Code** (`File -> Open Folder...`).
2. Install dependencies (if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```
3. *(Optional)* Open and run `notebooks/01_outfit_ml_pipeline.ipynb` in VS Code's Jupyter extension to inspect the EDA plots, Confusion Matrix, Feature Importances, and Linear Regression diagnostics.
4. *(Optional)* Retrain models from terminal:
   ```powershell
   python train_models.py
   ```
5. Start the web application (either press **F5** in VS Code using *"Run AttireAI Web App (FastAPI + Uvicorn)"*, or run in terminal):
   ```powershell
   uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
   ```
6. Open your browser at **http://127.0.0.1:8000**.
=======
# AttireAi
>>>>>>> 0ea3c2ba4beaf6e881c69926d8057dfef9937a5e
