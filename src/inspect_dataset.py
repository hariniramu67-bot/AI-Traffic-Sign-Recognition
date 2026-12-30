

import os

# Dataset paths
train_path = "dataset/Training"
test_path = "dataset/Testing"

def inspect_data(folder_path, name):

    print("\n", "=" * 40)
    print(name, "DATASET")
    print("=" * 40)

    if not os.path.exists(folder_path):
        print("Folder not found:", folder_path)
        return

    classes = sorted(
        folder for folder in os.listdir(folder_path)
        if os.path.isdir(os.path.join(folder_path, folder))
    )

    print("Total Classes:", len(classes))

    total_images = 0

    for class_name in classes:
        class_path = os.path.join(folder_path, class_name)

        images = [
            f for f in os.listdir(class_path)
            if f.lower().endswith((".ppm", ".png", ".jpg", ".jpeg"))
        ]

        total_images += len(images)

    print("Total Images:", total_images)

    print("\nFirst 10 Classes:")

    for class_name in classes[:10]:
        print(class_name)

# Inspect training and testing data
inspect_data(train_path, "TRAINING")
inspect_data(test_path, "TESTING")