import torch
import cv2
import pyttsx3
import time

# Load the pre-trained YOLOv5 model
model = torch.hub.load('ultralytics/yolov5', 'custom', path='yolov5s.pt')  # Replace with your model path
model.conf = 0.5  # Set confidence threshold

# Initialize text-to-speech engine
engine = pyttsx3.init()
engine.setProperty('rate', 150)

# Initialize webcam
cap = cv2.VideoCapture(0)

# Dictionary to track last spoken time for each label
last_spoken = {}

print("🔁 Starting Smart Eye for Visually Impaired...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Perform inference
    results = model(frame)
    df = results.pandas().xyxy[0]

    for i, row in df.iterrows():
        label = row['name']
        conf = row['confidence']
        x1, y1, x2, y2 = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])

        # Draw bounding box and label
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # Speak detected object if confidence is above threshold and not spoken recently
        if conf > 0.5:
            current_time = time.time()
            if label not in last_spoken or current_time - last_spoken[label] > 5:
                engine.say(f"I see a {label}")
                engine.runAndWait()
                last_spoken[label] = current_time

    # Display the frame
    cv2.imshow('Smart Eye', frame)

    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
