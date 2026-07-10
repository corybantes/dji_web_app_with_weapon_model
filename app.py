import threading
import time
import cv2
import os
import sqlite3
from collections import deque
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# ---> NEW IMPORTS FOR DETR <---
from transformers import AutoImageProcessor, AutoModelForObjectDetection

# =========================
# CONFIG
# =========================
# Point this to the FOLDER containing your 3 downloaded files
MODEL_PATH = "detr_weapon_model" 
STREAM_URL = "rtmp://10.184.158.84:1935/livestream"
CONFIDENCE = 0.35  
JPEG_QUALITY = 80

DISPLAY_FPS = 30
ML_FPS = 15

display_interval = 1.0 / DISPLAY_FPS
ml_interval = 1.0 / ML_FPS

# --- ALERT SYSTEM CONFIG ---
# Updated to match the id2label in your DETR config.json
TARGET_CLASSES = ["pistol", "knife", "attacker"] 
SNAPSHOT_COOLDOWN = 5.0          
SNAPSHOT_CONFIDENCE_THRESHOLD = 0.70  

# =========================
# APP SETUP, GPU & DATABASE
# =========================
templates = Jinja2Templates(directory="templates")

print("[INFO] Loading DETR model from Hugging Face...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"[INFO] Using device: {device.upper()}")

# ---> NEW DETR LOADING LOGIC <---
processor = AutoImageProcessor.from_pretrained(MODEL_PATH)
model = AutoModelForObjectDetection.from_pretrained(MODEL_PATH).to(device)
print("[INFO] DETR model loaded.")

# Set up SQLite Database
os.makedirs("snapshots", exist_ok=True)
db_lock = threading.Lock()
conn = sqlite3.connect("detections.db", check_same_thread=False)
cursor = conn.cursor()
cursor.execute('''
    CREATE TABLE IF NOT EXISTS events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        filename TEXT,
        class_name TEXT,
        confidence REAL
    )
''')
conn.commit()

# =========================
# SHARED STATE
# =========================
state_lock = threading.Lock()
stop_event = threading.Event()

latest_raw_frame = None
latest_detections = []

latest_status = {
    "connected": False,
    "reading": False,
    "inferencing": False,
    "fps": 0.0,
    "last_frame_time": None,
    "stream_url": STREAM_URL,
    "mode": "starting",
    "error": None,
}

# =========================
# HELPERS
# =========================
def now_str():
    return time.strftime("%Y-%m-%d %H:%M:%S")

def draw_overlay(frame, detections, draw_boxes=True):
    output = frame.copy()
    
    if draw_boxes:
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label = f"{det['class_name']} {det['confidence']*100:.0f}%"
            is_target = det["class_name"].lower() in TARGET_CLASSES
            is_confident = det["confidence"] >= SNAPSHOT_CONFIDENCE_THRESHOLD
            
            color = (0, 0, 255) if (is_target and is_confident) else (0, 255, 255)
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            cv2.putText(output, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S")
    cctv_text = f"CAM_01 | {timestamp_str}"
    
    (text_w, text_h), _ = cv2.getTextSize(cctv_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(output, (10, 10), (20 + text_w, 20 + text_h + 10), (0, 0, 0), -1)
    cv2.putText(output, cctv_text, (15, 30 + text_h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return output

def save_snapshot_to_db(frame, detection):
    filename = f"alert_{int(time.time())}.jpg"
    filepath = os.path.join("snapshots", filename)
    cv2.imwrite(filepath, frame) 
    
    with db_lock:
        cursor.execute("INSERT INTO events (timestamp, filename, class_name, confidence) VALUES (?, ?, ?, ?)",
                  (now_str(), filename, detection["class_name"], detection["confidence"]))
        conn.commit()
    print(f"[ALERT] Saved snapshot: {filename} (Conf: {detection['confidence']:.2f})")

# =========================
# THREAD 1: STREAM READER
# =========================
def stream_reader():
    global latest_raw_frame
    while not stop_event.is_set():
        cap = cv2.VideoCapture(STREAM_URL)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            with state_lock:
                latest_status.update(connected=False, mode="reconnecting", error="Link Down")
            time.sleep(2)
            continue

        with state_lock:
            latest_status.update(connected=True, reading=True, mode="streaming", error=None)

        while not stop_event.is_set():
            ret = cap.grab()
            if not ret: break
            ret, frame = cap.retrieve()
            if not ret: break
            with state_lock:
                latest_raw_frame = frame
                latest_status["last_frame_time"] = now_str()
        cap.release()
        time.sleep(1)

# =========================
# THREAD 2: DETR INFERENCE
# =========================
def inference_worker():
    global latest_detections
    last_ml_time = 0.0
    last_snapshot_time = 0.0

    while not stop_event.is_set():
        frame = None
        with state_lock:
            if latest_raw_frame is not None:
                frame = latest_raw_frame.copy()

        if frame is None or (time.time() - last_ml_time) < ml_interval:
            time.sleep(0.01)
            continue

        try:
            start_time = time.time()
            
            # ---> NEW DETR PREPROCESSING <---
            # DETR expects RGB format, but OpenCV captures in BGR
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Prepare image for the transformer
            inputs = processor(images=rgb_frame, return_tensors="pt").to(device)
            
            # Run inference
            with torch.no_grad():
                outputs = model(**inputs)
            
            # Post-process bounding boxes to match original image size
            target_sizes = torch.tensor([frame.shape[:2]]).to(device)
            results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=CONFIDENCE)[0]
            
            # Format detections for our web app
            detections = []
            for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
                conf = score.item()
                class_id = label.item()
                # Safely get the class name from DETR's config
                cls_name = model.config.id2label.get(class_id, str(class_id)) 
                
                x1, y1, x2, y2 = [int(i) for i in box.tolist()]
                detections.append({
                    "class_id": class_id,
                    "class_name": cls_name,
                    "confidence": round(conf, 4),
                    "bbox": [x1, y1, x2, y2]
                })

            last_ml_time = time.time()
            fps = 1.0 / max((time.time() - start_time), 0.001)

            # --- SNAPSHOT LOGIC ---
            targets_found = [
                d for d in detections 
                if d["class_name"].lower() in TARGET_CLASSES 
                and d["confidence"] >= SNAPSHOT_CONFIDENCE_THRESHOLD
            ]
            
            if targets_found and (time.time() - last_snapshot_time) > SNAPSHOT_COOLDOWN:
                best_target = max(targets_found, key=lambda x: x["confidence"])
                annotated_frame = draw_overlay(frame.copy(), detections, draw_boxes=True)
                save_snapshot_to_db(annotated_frame, best_target)
                last_snapshot_time = time.time()

            with state_lock:
                latest_detections = detections
                latest_status.update(fps=round(fps, 2), inferencing=True)

        except Exception as e:
            with state_lock:
                latest_status["error"] = str(e)
            time.sleep(0.1)

# =========================
# MJPEG GENERATOR
# =========================
def mjpeg_generator():
    last_display_time = 0.0
    while True:
        now = time.time()
        if now - last_display_time < display_interval:
            time.sleep(0.005)
            continue

        with state_lock:
            frame_to_draw = latest_raw_frame.copy() if latest_raw_frame is not None else None
            current_dets = list(latest_detections)

        if frame_to_draw is not None:
            final_frame = draw_overlay(frame_to_draw, current_dets, draw_boxes=True)
            ret, encoded = cv2.imencode(".jpg", final_frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ret:
                last_display_time = now
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + encoded.tobytes() + b'\r\n')
        else:
            time.sleep(0.1)

# =========================
# FASTAPI ROUTES
# =========================
@asynccontextmanager
async def lifespan(app: FastAPI):
    t1 = threading.Thread(target=stream_reader, daemon=True)
    t2 = threading.Thread(target=inference_worker, daemon=True)
    t1.start()
    t2.start()
    yield
    stop_event.set()

app = FastAPI(lifespan=lifespan)

app.mount("/snapshots", StaticFiles(directory="snapshots"), name="snapshots")

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(mjpeg_generator(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/detections")
async def get_detections():
    with state_lock:
        return JSONResponse({"status": latest_status, "detections": latest_detections})

@app.get("/api/events")
async def get_events():
    with db_lock:
        cursor.execute("SELECT id, timestamp, filename, class_name, confidence FROM events ORDER BY id DESC LIMIT 20")
        rows = cursor.fetchall()
    
    events = []
    for row in rows:
        events.append({
            "id": row[0],
            "timestamp": row[1],
            "filename": row[2],
            "class_name": row[3],
            "confidence": row[4]
        })
    return JSONResponse(events)

@app.get("/health")
async def health():
    return {"ok": True}