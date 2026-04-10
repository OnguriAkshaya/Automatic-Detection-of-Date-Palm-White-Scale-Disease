#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip install numpy opencv-python scikit-image scikit-learn matplotlib joblib')


# In[2]:


import os
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import pandas as pd


# In[4]:


DATASET_PATH = "dataset3"

LABELS = {
    "Healthy": 0,
    "Low": 1,
    "Medium": 2,
    "High": 3
}


# In[5]:


def extract_features(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None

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


# In[6]:


X, y = [], []

for folder in os.listdir(DATASET_PATH):
    if folder in LABELS:
        for img in os.listdir(os.path.join(DATASET_PATH, folder)):
            path = os.path.join(DATASET_PATH, folder, img)
            features = extract_features(path)
            if features is not None:
                X.append(features)
                y.append(LABELS[folder])

X = np.array(X)
y = np.array(y)

print("Total samples:", X.shape[0])


# In[7]:


import matplotlib.pyplot as plt
import numpy as np

labels = ["Healthy", "Low", "Medium", "High"]
counts = np.bincount(y)

plt.figure()
plt.pie(counts, labels=labels, autopct='%1.1f%%')
plt.title("Dataset Class Distribution")
plt.show()


# In[8]:


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# In[9]:


models = {
    "SVM": SVC(kernel='rbf'),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Random Forest": RandomForestClassifier(n_estimators=200),
    "LightGBM": lgb.LGBMClassifier()
}


# In[10]:


results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    results.append([name, acc])

    print(f"\n{name} Classification Report:\n")
    print(classification_report(y_test, preds))


# In[11]:


import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

# Store predictions for each model
model_predictions = {}

for name, model in models.items():
    preds = model.predict(X_test)
    model_predictions[name] = preds


# In[12]:


# Accuracy bar chart
model_names = [r[0] for r in results]
accuracies = [r[1]*100 for r in results]

plt.figure(figsize=(8,5))
plt.bar(model_names, accuracies)
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

for i, v in enumerate(accuracies):
    plt.text(i, v + 1, f"{v:.2f}%", ha='center')

plt.show()


# In[13]:


for name, preds in model_predictions.items():
    cm = confusion_matrix(y_test, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=["Healthy","Low","Medium","High"])
    
    disp.plot(cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.show()


# In[14]:


from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
from itertools import cycle


# In[15]:


# Binarize the output labels (needed for multiclass ROC)
classes = [0, 1, 2, 3]
y_test_bin = label_binarize(y_test, classes=classes)
n_classes = y_test_bin.shape[1]

# Colors for plotting
colors = cycle(["green", "gold", "orange", "red"])

for name, model in models.items():
    print(f"📈 Generating ROC Curve for {name}...")

    # Some models use predict_proba, SVM may use decision_function
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)
    else:
        y_score = model.decision_function(X_test)

    fpr = dict()
    tpr = dict()
    roc_auc = dict()

    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Plot all 4 class ROC curves
    plt.figure()
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color,
                 label=f"Class {i} (AUC = {roc_auc[i]:.2f})")

    plt.plot([0, 1], [0, 1], 'k--')  # Diagonal line
    plt.title(f"{name} ROC Curve (4-Class)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.show()


# In[16]:


from sklearn.metrics import precision_score, recall_score, f1_score

metrics = []

for name, preds in model_predictions.items():
    precision = precision_score(y_test, preds, average='weighted') * 100
    recall = recall_score(y_test, preds, average='weighted') * 100
    f1 = f1_score(y_test, preds, average='weighted') * 100
    
    metrics.append([name, precision, recall, f1])

metrics_df = pd.DataFrame(metrics, columns=["Model","Precision","Recall","F1 Score"])
metrics_df


# In[17]:


# Plot metrics
metrics_df.set_index("Model").plot(kind="bar", figsize=(8,5))
plt.title("Model Performance Metrics")
plt.ylabel("Score (%)")
plt.ylim(0,100)
plt.xticks(rotation=0)
plt.show()


# In[18]:


import matplotlib.pyplot as plt

models_names = [r[0] for r in results]
accuracies = [r[1] for r in results]

plt.figure()
plt.bar(models_names, accuracies)
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.show()


# In[19]:


results_df = pd.DataFrame(results, columns=["Model", "Accuracy"])
results_df


# In[20]:


from sklearn.preprocessing import StandardScaler


# In[21]:


X_full = []
y_full = []

for folder in os.listdir(DATASET_PATH):
    if folder in LABELS:
        folder_path = os.path.join(DATASET_PATH, folder)
        for img_file in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_file)
            features = extract_features(img_path)
            if features is not None:
                X_full.append(features)
                y_full.append(LABELS[folder])

X_full = np.array(X_full)
y_full = np.array(y_full)

print("Final training samples:", X_full.shape[0])


# In[22]:


scaler = StandardScaler()
X_full_scaled = scaler.fit_transform(X_full)


# In[23]:


import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df_features = pd.DataFrame(X_full_scaled, columns=[
    "Contrast", "Correlation", "Energy", "Homogeneity",
    "Hue", "Saturation", "Value"
])

plt.figure()
sns.heatmap(df_features.corr(), annot=True)
plt.title("Feature Correlation Heatmap")
plt.show()


# In[24]:


final_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)


final_model.fit(X_full_scaled, y_full)


# In[25]:


from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

X_train, X_test, y_train, y_test = train_test_split(X_full_scaled, y_full, test_size=0.2, random_state=42)

final_model.fit(X_train, y_train)
y_pred = final_model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                              display_labels=["Healthy", "Low", "Medium", "High"])
disp.plot()
plt.title("Confusion Matrix - Final Model")
plt.show()


# In[26]:


from sklearn.metrics import classification_report
import pandas as pd

report = classification_report(y_test, y_pred, target_names=labels, output_dict=True)
df = pd.DataFrame(report).transpose()
print(df)

df.iloc[:-3, :-1].plot(kind='bar')
plt.title("Precision, Recall, F1-Score per Class")
plt.ylabel("Score")
plt.show()


# In[27]:


feature_names = ["Contrast", "Correlation", "Energy", "Homogeneity",
                 "Hue Mean", "Saturation Mean", "Value Mean"]

importances = final_model.feature_importances_

plt.figure()
plt.bar(feature_names, importances)
plt.xticks(rotation=45)
plt.title("Feature Importance from Random Forest")
plt.show()


# In[28]:


import joblib
joblib.dump(final_model, "final_wsd_model.pkl")
joblib.dump(scaler, "final_scaler.pkl")

print("Final model and scaler saved")


# In[29]:


final_model = joblib.load("final_wsd_model.pkl")
scaler = joblib.load("final_scaler.pkl")


# In[30]:


STAGES = {
    0: "Healthy",
    1: "Low",
    2: "Medium",
    3: "High"
}


# In[31]:


STAGE_DESCRIPTION = {
    0: ("Healthy", "No White Scale Disease detected"),
    1: ("Low", "Early / starting stage of White Scale Disease"),
    2: ("Medium", "Moderate White Scale Disease present"),
    3: ("High", "Severe White Scale Disease detected")
}


# In[32]:


def predict_leaf_stage(image_path):
    features = extract_features(image_path)
    features = np.array(features).reshape(1, -1)

    features = scaler.transform(features)

    prediction = final_model.predict(features)[0]

    STAGE_DESCRIPTION = {
        0: ("Healthy", "No White Scale Disease detected"),
        1: ("Low", "Early / starting stage of White Scale Disease"),
        2: ("Medium", "Moderate White Scale Disease present"),
        3: ("High", "Severe White Scale Disease detected")
    }

    return STAGE_DESCRIPTION[prediction]


# In[33]:


stage, msg = predict_leaf_stage("dataset3/Healthy/healthy-10.jpg")
print("Predicted Stage:", stage)
print("Interpretation:", msg)

stage, msg = predict_leaf_stage("dataset3/High/wsphase1-101.jpg")
print("Predicted Stage:", stage)
print("Interpretation:", msg)

stage, msg = predict_leaf_stage("dataset3/Low/brownspots-101.jpg")
print("Predicted Stage:", stage)
print("Interpretation:", msg)

stage, msg = predict_leaf_stage("dataset3/Medium/M3_14.jpg")
print("Predicted Stage:", stage)
print("Interpretation:", msg)


# In[34]:


stage, msg = predict_leaf_stage("dataset3/Medium/M3_14.jpg")
print(stage)
print(msg)


# In[35]:


import os
os.getcwd()


# In[ ]:





# In[ ]:




