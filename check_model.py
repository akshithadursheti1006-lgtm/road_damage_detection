
from ultralytics import YOLO

model = YOLO("models/best.pt")

ckpt = model.ckpt

print("Model:", model.names)
print("Completed epoch index:", ckpt.get("epoch"))

print("\nTraining Metrics:")

metrics = ckpt.get("train_metrics")

if metrics:
    for name, value in metrics.items():
        print(name, ":", value)
else:
    print("Training metrics not available in checkpoint.")
