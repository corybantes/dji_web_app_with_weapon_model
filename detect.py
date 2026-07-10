from ultralytics import YOLO
import cv2
import time

# Load model from local file
model = YOLO("best.pt")

# Open webcam
cap = cv2.VideoCapture("rtmp://10.184.158.84:1935/livestream")
if not cap.isOpened():
    print("Camera not detected")
    exit()

# Desired frame rates
DISPLAY_FPS = 60
ML_FPS = 2

display_interval = 1.0 / DISPLAY_FPS  # Interval between frames to show
ml_interval = 1.0 / ML_FPS           # Interval between ML inferences

last_display_time = 0.0
last_ml_time = 0.0
annotated_frame = None

while True:
    now = time.time()
    ret, frame = cap.read()
    if not ret:
        break

    # Run ML model only at ML_FPS
    if now - last_ml_time >= ml_interval:
        results = model(frame)
        annotated_frame = results[0].plot()
        last_ml_time = now

    # Display frame at DISPLAY_FPS
    if now - last_display_time >= display_interval:
        display_frame = annotated_frame if annotated_frame is not None else frame
        cv2.imshow("YOLO26 Offline Webcam", display_frame)
        last_display_time = now

    # Check for quit key
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()