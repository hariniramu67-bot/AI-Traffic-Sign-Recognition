from src.database import save_prediction
from src.class_names import get_sign_name, get_sign_description
from io import BytesIO
import streamlit as st
import numpy as np
import joblib
from PIL import Image
from skimage.feature import hog

st.set_page_config(
    page_title="AI Traffic Sign Recognition",
    page_icon="🚦",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load("models/traffic_sign_svm.pkl")

model = load_model()

st.title("🚦 AI Traffic Sign Recognition System")
st.write("Upload a traffic sign image to recognize its category.")

uploaded_file = st.file_uploader(
    "Upload Traffic Sign Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()

    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        st.image(image, caption="Uploaded Traffic Sign", width=300)

        if st.button("Recognize Traffic Sign"):
            resized_image = image.resize((32, 32))
            image_array = np.array(resized_image) / 255.0

            features = hog(
                image_array,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                channel_axis=-1
            )

            features = features.reshape(1, -1)

            prediction = model.predict(features)

            st.success("Prediction Completed!")

            sign_code = get_sign_name(int(prediction[0]))

            # Save prediction into SQLite database
            save_prediction(uploaded_file.name, sign_code)

            st.subheader(f"Predicted Traffic Sign: {sign_code}")

            sign_description = get_sign_description(sign_code)
            st.write(f"Description: {sign_description}")

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(features)
                confidence = np.max(probabilities) * 100
                st.metric("Model Confidence", f"{confidence:.2f}%")
            else:
                st.warning("Confidence score is unavailable.")

    except Exception as e:
        st.error(f"Error: {e}")
