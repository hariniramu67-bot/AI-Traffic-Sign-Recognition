
import numpy as np
import os
import joblib

from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

print("Loading traffic sign dataset...")

data = np.load("processed/traffic_sign_data.npz")

X_train = data["X_train"]
y_train = data["y_train"]
X_test = data["X_test"]
y_test = data["y_test"]

print("Training images:", X_train.shape)
print("Testing images:", X_test.shape)

def extract_hog_features(images):
    features = []

    for image in images:
        feature = hog(
            image,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            channel_axis=-1
        )
        features.append(feature)

    return np.array(features)

print("Extracting HOG features...")

X_train_hog = extract_hog_features(X_train)
X_test_hog = extract_hog_features(X_test)

print("HOG feature extraction completed.")

print("Training SVM model...")

model = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", C=10, gamma="scale", probability=True)
)

model.fit(X_train_hog, y_train)

print("Training completed!")

print("Evaluating model...")

predictions = model.predict(X_test_hog)

accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/traffic_sign_svm.pkl")

print("\nModel saved successfully!")
