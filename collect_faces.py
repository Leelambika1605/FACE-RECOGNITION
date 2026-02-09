import cv2
import os

name = input("Enter your name: ").strip()

dataset_dir = "dataset"
person_dir = os.path.join(dataset_dir, name)
os.makedirs(person_dir, exist_ok=True)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

img_count = len(os.listdir(person_dir))

print("Press 's' to save | 'd' to keep only 1 image | 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("Collect Faces", frame)
    key = cv2.waitKey(1) & 0xFF

    # Save image
    if key == ord('s') and len(faces) > 0:
        (x, y, w, h) = faces[0]
        face_img = gray[y:y+h, x:x+w]
        img_count += 1
        path = os.path.join(person_dir, f"{img_count}.jpg")
        cv2.imwrite(path, face_img)
        print(f"Saved {path}")

    # Delete extra images, keep only one
    if key == ord('d'):
        images = sorted(os.listdir(person_dir))
        for img in images[1:]:
            os.remove(os.path.join(person_dir, img))
        print("Kept only 1 image")

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
