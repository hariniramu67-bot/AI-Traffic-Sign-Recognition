import sqlite3
import os

# Project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Database file path
DB_PATH = os.path.join(BASE_DIR, "database", "predictions.db")


def create_database():

    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_name TEXT NOT NULL,
            predicted_sign TEXT NOT NULL,
            prediction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()

    print("Database created successfully!")


def save_prediction(image_name, predicted_sign):

    # Ensure database and table exist
    create_database()

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO predictions (image_name, predicted_sign)
        VALUES (?, ?)
    """, (image_name, predicted_sign))

    conn.commit()
    conn.close()

    print("Prediction saved successfully!")


if __name__ == "__main__":
    create_database()