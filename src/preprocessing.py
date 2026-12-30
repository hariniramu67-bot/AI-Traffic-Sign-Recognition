

import os
import numpy as np
from pathlib import Path
from PIL import Image

# Project paths
DATASET_PATH = Path("dataset")
OUTPUT_PATH = Path("processed")

# Image dimensions
IMG_SIZE = (32, 32)


def find_class_folder(split_name):

    base_path = DATASET_PATH / split_name

    # ZIP extraction may create an extra nested folder
    possible_paths = [base_path, base_path / split_name]

    for path in possible_paths:

        if not path.exists():
            continue

        classes = [
            folder for folder in path.iterdir()
            if folder.is_dir() and folder.name.isdigit()
        ]

        if classes:
            return path

    raise FileNotFoundError(
        f"Could not find class folders inside {base_path}"
    )


def load_images(split_name):

    folder_path = find_class_folder(split_name)

    images = []
    labels = []

    class_folders = sorted(
        [f for f in folder_path.iterdir() if f.is_dir()]
    )

    print(f"\nLoading {split_name} images...")

    for class_folder in class_folders:

        label = int(class_folder.name)

        for image_file in class_folder.iterdir():

            if image_file.suffix.lower() != ".ppm":
                continue

            try:
                image = Image.open(image_file).convert("RGB")
                image = image.resize(IMG_SIZE)

                images.append(np.array(image))
                labels.append(label)

            except Exception as error:
                print("Skipped:", image_file, error)

    X = np.array(images, dtype=np.uint8)
    y = np.array(labels, dtype=np.int64)

    print("Images loaded:", len(X))
    print("Classes found:", len(np.unique(y)))
    print("Image shape:", X.shape)

    return X, y


# Load training and testing data
X_train, y_train = load_images("Training")
X_test, y_test = load_images("Testing")

# Normalize pixel values
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# Create output folder
OUTPUT_PATH.mkdir(exist_ok=True)

# Save processed data
np.savez_compressed(
    OUTPUT_PATH / "traffic_sign_data.npz",
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test
)

print("\nPreprocessing completed!")
print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)
print("Pixel range:", X_train.min(), "to", X_train.max())
print("Processed dataset saved successfully!")
