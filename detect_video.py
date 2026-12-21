

import cv2
import os
from ultralytics import YOLO

# Load trained model
model = YOLO("models/best.pt")

# Input video
video_path = "videos/road_video.mp4"

# Output folder
output_folder = "outputs/video_detection"
os.makedirs(output_folder, exist_ok=True)

output_path = os.path.join(
    output_folder, "road_video_detected.mp4"
)

# Open video
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Cannot open video!")
    exit()

# Video properties
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 25

# Save detected video
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(
    output_path, fourcc, fps, (width, height)
)

frame_count = 0
total_detections = 0

print("Video detection started...")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Detect road damage
    results = model.predict(
        source=frame,
        conf=0.10,
        verbose=False
    )

    # Draw bounding boxes
    annotated_frame = results[0].plot()

    total_detections += len(results[0].boxes)
    frame_count += 1

    writer.write(annotated_frame)

    # Display video
    cv2.imshow("AI Road Damage Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
writer.release()
cv2.destroyAllWindows()

print("\nVideo Detection Completed!")
print("Total frames processed:", frame_count)
print("Total detections across frames:", total_detections)
print("Output saved at:", output_path)
