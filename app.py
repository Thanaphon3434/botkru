# app.py
from flask import Flask, Response, render_template
import cv2
from ultralytics import YOLO

app = Flask(__name__)

# ====== โหลดโมเดล YOLO ======
model = YOLO("yolov8n.pt")

# ====== กล้อง: แก้ตรงนี้ ======
# เลือก "index" ของกล้อง:
#   - Windows: กล้องในเครื่องมักเป็น 0, กล้อง USB ภายนอกมักเป็น 1 (หรือ 2 ถ้ามีหลายตัว)
#   - Linux/Raspberry Pi: /dev/video0 -> index 0, /dev/video1 -> index 1
CAM_INDEX = 1  # <-- ถ้ากล้องโน้ตบุ๊กคือ 0, USB เป็น 1 ให้ตั้งเป็น 1

# สำหรับ Windows แนะนำให้ใส่ CAP_DSHOW หรือ CAP_MSMF เพื่อลดปัญหาเปิดกล้องช้า/ไม่ติด
# cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)   # ทางเลือกที่ 1 (ดีมากบน Win)
# cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_MSMF)    # ทางเลือกที่ 2 (Win 10+)
# ถ้าเป็น Linux ให้ใช้แบบปกติ:
# cap = cv2.VideoCapture(CAM_INDEX)
# --- เลือกอย่างใดอย่างหนึ่งตามแพลตฟอร์มคุณ ---

# ตัวอย่าง: ถ้าคุณใช้ Windows:
cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)

# (ออปชัน) ตั้งความละเอียด/เฟรมเรต
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS,          30)


def generate_frames():
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # รัน YOLO แล้ววาดกรอบ
        results = model(frame)
        annotated = results[0].plot()

        # เข้ารหัสเป็น JPEG
        ret, buffer = cv2.imencode('.jpg', annotated)
        if not ret:
            continue
        jpg = buffer.tobytes()

        # สตรีมแบบ MJPEG
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpg + b'\r\n')


@app.route('/')
def index():
    # ต้องมี templates/index.html ที่มี <img src="{{ url_for('video') }}">
    return render_template('index.html')


@app.route('/video')
def video():
    # ชื่อ route = 'video' ต้องตรงกับ url_for('video') ใน HTML
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, threaded=True)
