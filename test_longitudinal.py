
print("LONGITUDINAL CRACK TEST STARTED")

from ultralytics import YOLO

model = YOLO("models/best.pt")

print("Model loaded:", model.names)

results = model.predict(
    source="images/longitudinal_test.jpg",
    conf=0.01,
    imgsz=640
)

result = results[0]

print("Detected objects:", len(result.boxes))

for box in result.boxes:
    class_id = int(box.cls[0])
    confidence = float(box.conf[0])

    print("Damage:", model.names[class_id])
    print("Confidence:", round(confidence, 3))

result.save(filename="longitudinal_result.jpg")

print("TEST COMPLETED")
