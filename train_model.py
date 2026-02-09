import cv2
import os
import numpy as np
from PIL import Image

print("Starting training...")

# Paths
dataset_path = "dataset"
trainer_path = "trainer"
trainer_file = os.path.join(trainer_path, "trainer.yml")
cascade_file = "haarcascade_frontalface_default.xml"

# Create trainer folder if it doesn't exist
if not os.path.exists(trainer_path):
    os.makedirs(trainer_path)

# Load Haar cascade
face_cascade = cv2.CascadeClassifier(cascade_file)
if face_cascade.empty():
    print("ERROR: Haar cascade file not found")
    exit()

# Function to get images and labels
def get_images_and_labels(path):
    image_paths = [os.path.join(path, f) for f in os.listdir(path)]
    face_samples = []
    ids = []

    for image_path in image_paths:
        # Open image and convert to grayscale
        pil_img = Image.open(image_path).convert("L")
        img_numpy = np.array(pil_img, 'uint8')

        # Extract ID from filename
        filename = os.path.split(image_path)[-1]
        id = int(filename.split(".")[1])

        # Detect faces in the image
        faces = face_cascade.detectMultiScale(img_numpy)

        for (x, y, w, h) in faces:
            face_samples.append(img_numpy[y:y+h, x:x+w])
            ids.append(id)

            # Optional: Draw rectangle (for debug)
            # cv2.rectangle(img_numpy, (x, y), (x + w, y + h), (0, 255, 0), 2)

    return face_samples, ids

print("Reading images...")
faces, ids = get_images_and_labels(dataset_path)

print(f"Found {len(faces)} face samples")

# Train recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(ids))

# Save model
recognizer.write(trainer_file)

print(f"Model trained successfully! Saved at {trainer_file}")
