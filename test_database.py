

from src.database import create_database, save_prediction

create_database()

save_prediction("test_image.jpg", "Stop Sign")
