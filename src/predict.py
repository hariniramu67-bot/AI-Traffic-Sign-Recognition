
import numpy as np
import joblib
from skimage.feature import hog
from PIL import Image

# Load trained model
model = joblib.load("models/traffic_sign_svm.pkl")

def predict_traffic_sign(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((32, 32))

    image_array = np.array(image) / 255.0

    features = hog(
        image_array,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        channel_axis=-1
    )

    features = features.reshape(1, -1)

    prediction = model.predict(features)

    print("Predicted Traffic Sign Class:", prediction[0])

if __name__ == "__main__":
    image_path = input("Enter traffic sign image path: ")
    predict_traffic_sign(image_path)
