
from ultralytics import YOLO
import os

model = YOLO("models/best.pt")

image_path = "images/pothole_test.jpg"

results = model.predict(
    source=image_path,
    conf=0.10,
    imgsz=640,
    save=True,
    project=r"C:\Users\dursh\OneDrive\Desktop\road_damage_detection\outputs",
    name="image_detection",
    exist_ok=True
)

for result in results:
    print("\nDetected objects:", len(result.boxes))

    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print("Damage:", model.names[class_id])
        print("Confidence:", round(confidence, 3))

print("\nDetection completed!")


