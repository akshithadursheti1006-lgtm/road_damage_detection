
import cv2
from ultralytics import YOLO

# Load trained road damage model
model = YOLO("models/best.pt")

# Open laptop webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Camera not opening!")
    exit()

print("Live Road Damage Detection Started!")
print("Press Q to stop detection.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Unable to read camera frame.")
        break

    # Detect road damage
    results = model.predict(
        source=frame,
        conf=0.10,
        verbose=False
    )

    # Draw detection boxes
    annotated_frame = results[0].plot()

    # Display live detection
    cv2.imshow("AI Road Damage - Live Camera", annotated_frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Live Camera Detection Stopped!")
