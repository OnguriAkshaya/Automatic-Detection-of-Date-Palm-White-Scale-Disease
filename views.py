import os
import cv2
import numpy as np
import joblib

from django.conf import settings
from django.shortcuts import render
from django.core.files.storage import FileSystemStorage

from skimage.feature import graycomatrix, graycoprops


# 🔹 Load model and scaler (loads once when server starts)
model = joblib.load(os.path.join(settings.BASE_DIR, "final_wsd_model.pkl"))
scaler = joblib.load(os.path.join(settings.BASE_DIR, "final_scaler.pkl"))


# 🔹 SAME feature extraction used during training (7 features)
def extract_features(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (256, 256))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    glcm = graycomatrix(gray, [1], [0], 256, symmetric=True, normed=True)

    contrast = graycoprops(glcm, 'contrast')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h_mean = np.mean(hsv[:, :, 0])
    s_mean = np.mean(hsv[:, :, 1])
    v_mean = np.mean(hsv[:, :, 2])

    return [contrast, correlation, energy, homogeneity,
            h_mean, s_mean, v_mean]


# 🔹 Main view
def upload_image(request):
    if request.method == 'POST' and request.FILES.get('image'):
        image_file = request.FILES['image']

        fs = FileSystemStorage()
        filename = fs.save(image_file.name, image_file)
        file_path = fs.path(filename)

        # Extract SAME 7 features
        features = extract_features(file_path)
        features = np.array(features).reshape(1, -1)

        # Scale features
        features_scaled = scaler.transform(features)

        # Predict disease level
        prediction = model.predict(features_scaled)[0]
        prediction = int(prediction)

        # Convert level to disease message
        if prediction == 0:
            result_text = "No White Scale Disease detected (Level 0)"
        elif prediction == 1:
            result_text = "Early / Starting stage of White Scale Disease (Level 1)"
        elif prediction == 2:
            result_text = "Moderate White Scale Disease present (Level 2)"
        elif prediction == 3:
            result_text = "Severe White Scale Disease detected (Level 3)"
        else:
            result_text = "Unknown Result"

        return render(request, 'result.html', {'prediction': result_text})

    return render(request, 'upload.html')
