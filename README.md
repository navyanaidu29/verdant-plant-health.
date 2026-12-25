# Verdant — Plant disease screening

Verdant is a Streamlit computer-vision demo that screens leaf photos against
the classes present in its PlantVillage training data. The current model
supports 15 tomato, potato, and bell pepper classes. Results are screening
signals—not confirmed diagnoses or chemical-treatment instructions.

## Features

- JPG and PNG uploads (10 MB limit), image preview, confidence, and a top-three
  prediction chart.
- General care and prevention guidance, plus an optional Grad-CAM attention
  overlay.
- Model accuracy, holdout sample size, and the complete saved class list.
- Images are processed for the current app session and are not saved to an
  app history.

## Local setup

Use 64-bit Python 3.12. From the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The app expects these trained artifacts in `models\`:

- `plant_disease_model.keras`
- `class_names.json`
- `evaluation.json` (optional; used for the displayed test summary)

If the model is missing, put the provided trained model artifacts in `models\`,
or train locally as described below.

## Train the model

Training requires `archive.zip` in the project root and internet access to
download MobileNetV2 ImageNet weights on the first run. The default run samples
up to 150 images per class, performs a stratified 80/20 split, applies random
flips, rotations, zoom crops, and color adjustments to training images, and
uses early stopping to keep the best classifier weights.

```powershell
python train_model.py
```

Use every supported image with `--images-per-class 0`; this requires more time
and memory. Optional settings include `--epochs` and `--batch-size`. Training
saves the best model, class labels, validation metrics, and confusion-matrix
files under `models\`.

The model accepts 224 × 224 RGB values in the 0–255 range. Its saved
preprocessing layer rescales inputs to [-1, 1]. The app converts uploads to RGB
and uses TensorFlow bilinear resizing to the same dimensions before inference.

## Run locally

```powershell
python -m streamlit run app.py
```

Open the local address printed by Streamlit (normally
`http://127.0.0.1:8501`).

## Deploy on Streamlit Community Cloud

1. Push the app source, `requirements.txt`, `.streamlit/config.toml`, and the
   three deployable artifacts listed above to a GitHub repository.
2. Do **not** commit `archive.zip`, extracted training data, or `.venv`; these
   are excluded by `.gitignore`. The trained `.keras` model is intentionally
   included because the deployed app needs it to make predictions.
3. In Streamlit Community Cloud, create an app from that repository, select the
   branch and `app.py`, and choose Python 3.12 in the advanced settings.
4. Deploy. Cloud installs the packages from `requirements.txt`; it does not
   need the training archive and does not train the model at startup.

The included model is about 10 MB. Keep GitHub file-size limits in mind if you
replace it with a much larger model.

## Evaluation and limitations

The saved validation score is measured on a held-out split from the included
dataset. It is not independent field validation and may not predict performance
on different cameras, lighting, crops, or growing conditions. Recommendations
are general, low-risk care guidance. Confirm diagnosis and treatment decisions
with a qualified local agricultural specialist and follow local regulations.
