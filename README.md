# AI Traffic Sign Recognition System
## Live Demo

Try the deployed application here:

[AI Traffic Sign Recognition – Live App](https://ai-traffic-sign-recognition-qmlbppwpp7t4xx84vzxk7n.streamlit.app/)
## 1. Project Overview

The AI Traffic Sign Recognition System is a machine learning application designed to identify traffic signs from uploaded images.

It uses image processing techniques and a Support Vector Machine (SVM) classifier to predict the traffic sign category.

The application provides an interactive interface using Streamlit and stores prediction records in an SQLite database.

## 2. Problem Statement

Recognising traffic signs is important for road safety. This project aims to automate traffic sign identification using machine learning and image processing techniques.

## 3. Objectives

- Recognise traffic signs from uploaded images.
- Extract image features using Histogram of Oriented Gradients (HOG).
- Train a machine learning model using SVM.
- Display predicted traffic sign results.
- Store prediction history in an SQLite database.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Numerical operations |
| OpenCV / Image Processing | Image preprocessing |
| Scikit-learn | Machine learning |
| HOG | Feature extraction |
| SVM | Traffic sign classification |
| Streamlit | Web application |
| SQLite | Prediction data storage |
| Joblib | Model saving and loading |

## 5. Project Structure

```text
AI_Traffic_Sign_Recognition/
│
├── Dataset/
├── database/
│   └── predictions.db
├── models/
│   └── traffic_sign_svm.pkl
├── processed/
├── src/
│   ├── class_names.py
│   ├── database.py
│   ├── inspect_dataset.py
│   ├── predict.py
│   ├── preprocessing.py
│   └── train.py
│
├── app.py
├── test_database.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 6. How the Project Works

1. The user uploads a traffic sign image.
2. The application preprocesses the image.
3. HOG extracts important image features.
4. The trained SVM model predicts the traffic sign class.
5. The predicted sign is displayed in Streamlit.
6. The prediction can be stored in the SQLite database.

## 7. Database Integration

SQLite is used to store traffic sign prediction records.

The predictions table contains:

- ID
- Image name
- Predicted traffic sign
- Prediction date

## 8. Model Information

**Algorithm:** Support Vector Machine (SVM)

**Feature Extraction:** Histogram of Oriented Gradients (HOG)

**Model File:** `traffic_sign_svm.pkl`

## 9. How to Run the Project

1. Clone or download the project.
2. Install the required Python packages.
3. Activate the Python virtual environment.
4. Run the Streamlit application.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## 10. Expected Output

The application is designed to:

- Accept traffic sign images.
- Predict the traffic sign category.
- Display prediction results.
- Store prediction history in SQLite.

## 11. Future Enhancements

- Improve model prediction performance.
- Add more traffic sign categories.
- Display prediction history.
- Integrate real-time traffic sign recognition.
- Improve the user interface.

## 12. Author

Developed as a Machine Learning and AI project using Python.