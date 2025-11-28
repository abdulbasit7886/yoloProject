import cv2
from ultralytics import YOLO

# --------- CONFIGURATION ---------
image_path = 'image.jpg'           # 👈 Replace with your image file
model_path = 'yolov8n.pt'               # 'yolov8n.pt', 'yolov8s.pt', etc.
confidence_threshold = 0.3              # Minimum confidence to display box
# ---------------------------------

# Load YOLOv8 model
model = YOLO(model_path)

# Load image
image = cv2.imread(image_path)
if image is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

# Run prediction
results = model(image)[0]

# Draw results
for box in results.boxes:
    conf = float(box.conf[0])
    if conf < confidence_threshold:
        continue

    x1, y1, x2, y2 = map(int, box.xyxy[0])
    cls = int(box.cls[0])
    label = f"{model.names[cls]} {conf:.2f}"

    # Draw box and label
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2)

# Show result
cv2.imshow("YOLOv8 Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
