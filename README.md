# Mask Detection Pro (PyTorch + OpenCV + Desktop UI)

## What this project does
- Trains a CNN (MobileNetV2 transfer learning) to classify Mask vs No Mask
- Uses OpenCV for real-time webcam face detection
- Provides a professional desktop UI to start/stop detection
- Clean project structure, ready for resume/portfolio

## Setup (Beginner Friendly)
1. Install Python 3.10+ and check 'Add to PATH'
2. Open terminal in this folder
3. Create venv:
   python -m venv venv
   venv\Scripts\activate  (Windows)
4. Install deps:
   pip install -r requirements.txt

## Dataset
Download a face mask dataset (Kaggle: Face Mask Dataset) and put images into:
dataset/with_mask/
dataset/without_mask/

## Train
python train.py

## Run App (Professional UI)
python ui/app.py

Press Q to quit webcam window.

## Notes
- If camera doesn’t open, change VideoCapture(0) to VideoCapture(1)
- Improve accuracy by increasing epochs in train.py
