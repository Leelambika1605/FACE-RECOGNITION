import cv2
from pyzbar.pyzbar import decode

cap = cv2.VideoCapture(0)

student_data = None

while True:
    ret, frame = cap.read()
    for qr in decode(frame):
        student_data = qr.data.decode('utf-8')
        print("QR Scanned:", student_data)
        cap.release()
        cv2.destroyAllWindows()
        break

    cv2.imshow("Scan QR Code", frame)
    if cv2.waitKey(1) == 27:
        break

print("Proceeding to Face Verification...")
