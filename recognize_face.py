import cv2
import os
import csv
from datetime import datetime
import numpy as np

# ---------- Dataset & Recognizer ----------
dataset_path = "dataset"
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []
label_map = {}
label_id = 0
IMAGE_SIZE = (200, 200)

# Load all faces from dataset
for person_name in os.listdir(dataset_path):
    person_folder = os.path.join(dataset_path, person_name)
    if not os.path.isdir(person_folder):
        continue
    label_map[label_id] = person_name
    for img_name in os.listdir(person_folder):
        img_path = os.path.join(person_folder, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, IMAGE_SIZE)
        faces.append(img)
        labels.append(label_id)
    label_id += 1

recognizer.train(faces, np.array(labels))
print("Training completed successfully")

# ---------- Daily Attendance CSV ----------
today = datetime.now().strftime("%Y-%m-%d")
attendance_file = f"attendance_{today}.csv"

# Create CSV if not exists
if not os.path.exists(attendance_file):
    with open(attendance_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Date", "Time"])

# Track names already marked today
marked_names = set()
with open(attendance_file, "r") as f:
    reader = csv.reader(f)
    next(reader, None)  # skip header
    for row in reader:
        if len(row) > 0:
            marked_names.add(row[0])

# ---------- Start Webcam ----------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detected_faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    names_in_frame = []

    for (x, y, w, h) in detected_faces:
        face_img = gray[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, IMAGE_SIZE)

        try:
            label, confidence = recognizer.predict(face_img)
            name = label_map[label]
        except:
            name = "Unknown"

        # Draw rectangle with color: green if recognized, red if unknown
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # Display name above rectangle
        cv2.putText(frame, name, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        # Mark attendance if recognized and not already marked
        if name != "Unknown" and name not in marked_names:
            now = datetime.now()
            date_str = now.strftime("%Y-%m-%d")
            time_str = now.strftime("%H:%M:%S")
            with open(attendance_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([name, date_str, time_str])
            marked_names.add(name)
            print(f"Attendance marked for {name}")

        if name != "Unknown":
            names_in_frame.append(name)

    # ---------- TOP BANNER & TOTAL PRESENT ----------
    cv2.rectangle(frame, (0,0), (frame.shape[1], 60), (50,50,50), -1)  # gray banner
    cv2.putText(frame, f"Face Recognition Attendance", (10,40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    cv2.putText(frame, f"Total Present: {len(marked_names)}", 
                (frame.shape[1]-250,40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Face Recognition + Daily Attendance", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
