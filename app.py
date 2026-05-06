import os
import cv2
import numpy as np
import face_recognition
import pandas as pd
import dlib
from datetime import datetime
from scipy.spatial import distance
from collections import deque

from Smart_eye import speak

# Ensure known_faces folder exists
if not os.path.exists("known_faces"):
    os.makedirs("known_faces")

# EAR calculation for blink detection
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# Attendance logging
def mark_attendance(name):
    now = datetime.now()
    date = now.strftime('%Y-%m-%d')
    time = now.strftime('%H:%M:%S')

    if os.path.exists('attendance.csv'):
        df = pd.read_csv('attendance.csv')
    else:
        df = pd.DataFrame(columns=['Name', 'Date', 'Time'])

    if not ((df['Name'] == name) & (df['Date'] == date)).any():
        df.loc[len(df)] = [name, date, time]
        df.to_csv('attendance.csv', index=False)
        print(f"[✓] Attendance marked for {name}")
        speak(f"Attendance marked for {name}")
    else:
        print(f"[•] {name} already marked today.")
        speak(f"{name} already marked today.")

# Load known faces
def load_known_faces():
    known_encodings = []
    known_names = []

    for person_name in os.listdir("known_faces"):
        person_dir = os.path.join("known_faces", person_name)
        if os.path.isdir(person_dir):
            for file in os.listdir(person_dir):
                if file.lower().endswith((".jpg", ".jpeg", ".png")):
                    image_path = os.path.join(person_dir, file)
                    img = face_recognition.load_image_file(image_path)
                    enc = face_recognition.face_encodings(img)
                    if enc:
                        known_encodings.append(enc[0])
                        known_names.append(person_name)
    return known_encodings, known_names

# Crop single face
def crop_face(image):
    face_locations = face_recognition.face_locations(image)
    if face_locations:
        top, right, bottom, left = face_locations[0]
        return image[top:bottom, left:right]
    return None

# Add new person
def add_new_face():
    name = input("Enter person's name: ").strip().lower().replace(" ", "_")
    if not name:
        print("❌ Name cannot be empty.")
        return

    person_dir = os.path.join("known_faces", name)
    os.makedirs(person_dir, exist_ok=True)

    cap = cv2.VideoCapture(0)
    count = 0
    max_samples = 5

    print(f"📸 Capturing up to {max_samples} samples. Press 'c' to capture, 'q' to quit.")

    while count < max_samples:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read from webcam.")
            break

        display = frame.copy()
        cv2.putText(display, f"Sample {count + 1}/{max_samples}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.imshow("Capture Face", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            cropped = crop_face(rgb)
            if cropped is not None:
                file_path = os.path.join(person_dir, f"img{count + 1}.jpg")
                cv2.imwrite(file_path, cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR))
                print(f"[✓] Saved: {file_path}")
                count += 1
            else:
                print("[!] No face detected. Try again.")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# Start attendance with liveness (blink + head movement)
def start_attendance():
    known_encodings, known_names = load_known_faces()
    if not known_encodings:
        print("❌ No faces registered. Please add people first.")
        return

    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

    blink_counter = {}
    blink_confirmed = {}
    nose_positions = {}
    head_movement_confirmed = {}

    cap = cv2.VideoCapture(0)
    marked_today = set()

    EAR_THRESHOLD = 0.26
    CONSEC_FRAMES = 2
    NOSE_MOVE_THRESHOLD = 3  # pixels
    HISTORY_LENGTH = 10

    print("Starting attendance with liveness detection... Press 'q' to stop.")
    speak("Starting attendance with liveness detection... Press 'q' to stop.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)

        face_locations = face_recognition.face_locations(rgb_small)
        face_encodings = face_recognition.face_encodings(rgb_small, face_locations)
        dlib_faces = detector(gray)

        for (face_encoding, (top, right, bottom, left)), dlib_face in zip(zip(face_encodings, face_locations), dlib_faces):
            shape = predictor(gray, dlib_face)
            shape = [(shape.part(i).x, shape.part(i).y) for i in range(68)]

            leftEye = shape[42:48]
            rightEye = shape[36:42]
            leftEAR = eye_aspect_ratio(leftEye)
            rightEAR = eye_aspect_ratio(rightEye)
            ear = (leftEAR + rightEAR) / 2.0

            nose_tip = shape[30]

            distances = face_recognition.face_distance(known_encodings, face_encoding)
            min_distance = min(distances) if len(distances) > 0 else 1.0

            display_name = "Unknown"

            if min_distance < 0.45:
                index = np.argmin(distances)
                name = known_names[index]

                # Initialize tracking structures
                if name not in blink_counter:
                    blink_counter[name] = 0
                    blink_confirmed[name] = False
                    nose_positions[name] = deque(maxlen=HISTORY_LENGTH)
                    head_movement_confirmed[name] = False

                # Blink detection
                if ear < EAR_THRESHOLD:
                    blink_counter[name] += 1
                else:
                    if blink_counter[name] >= CONSEC_FRAMES:
                        blink_confirmed[name] = True
                    blink_counter[name] = 0

                # Head movement detection
                nose_positions[name].append(nose_tip)
                if len(nose_positions[name]) >= 5:
                    dx = max(p[0] for p in nose_positions[name]) - min(p[0] for p in nose_positions[name])
                    dy = max(p[1] for p in nose_positions[name]) - min(p[1] for p in nose_positions[name])
                    if dx > NOSE_MOVE_THRESHOLD or dy > NOSE_MOVE_THRESHOLD:
                        head_movement_confirmed[name] = True

                # Confirm both liveness checks
                if blink_confirmed[name] and head_movement_confirmed[name]:
                    display_name = name
                    if name not in marked_today:
                        mark_attendance(name)
                        marked_today.add(name)
                else:
                    display_name = "FAKE"
            else:
                display_name = "Unknown"

            # Draw results
            top, right, bottom, left = [v * 4 for v in (top, right, bottom, left)]
            color = (0, 255, 0) if display_name not in ["Unknown", "FAKE"] else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, display_name, (left, top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Face Attendance (Liveness)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("👋 Attendance session ended.")
    speak("Attendance session ended.")

# Menu
def menu():
    while True:
        print("\n📋 MENU")
        print("1. Add New Face")
        print("2. Start Attendance")
        print("3. Exit")
        choice = input("Choose (1/2/3): ").strip()

        if choice == '1':
            add_new_face()
        elif choice == '2':
            start_attendance()
        elif choice == '3':
            print("Goodbye! 👋")
            break
        else:
            print("Invalid choice. Try again.")

if __name__ == "__main__":
    menu()
