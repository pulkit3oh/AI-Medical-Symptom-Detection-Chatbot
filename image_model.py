import numpy as np
import cv2
from tensorflow.keras.models import load_model
import os

# Load trained image model
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "image_model.h5")

model = load_model(MODEL_PATH)

# Example labels (change according to dataset)
labels = ["Fungal infection", "Allergy", "Eczema", "Psoriasis"]

def predict_image(image_path):
    # Read image
    img = cv2.imread(image_path)

    # Resize
    img = cv2.resize(img, (224, 224))

    # Normalize
    img = img / 255.0

    # Expand dims
    img = np.expand_dims(img, axis=0)

    # Predict
    pred = model.predict(img)
    idx = np.argmax(pred)

    return labels[idx], float(np.max(pred))