import qrcode

student_id = "21CS001"
name = "Rahul"

data = f"{student_id},{name}"

qr = qrcode.make(data)
qr.save(f"qr_codes/{student_id}.png")

print("QR Code Generated Successfully")
