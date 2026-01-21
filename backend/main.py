import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from numba import jit, prange
import math
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- GLOBAL STATE ---
current_clip_limit = 2.0
mode = "webcam"
uploaded_image = None

# FEATURE STATES
yolo_mode = 0       # 0 = Off, 1 = On (Smart Labeling)
zoom_mode = 0       # 0 = Off, 1 = On (Reading Loupe)
edge_mode = 0       # 0 = Off, 1 = On (Safety Edges)
colormap_mode = 0   # 0 = Off, 1 = On (Heatmap)

camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# --- LOAD YOLO MODEL (ONCE AT STARTUP) ---
# Ensure yolov3-tiny.weights, yolov3-tiny.cfg, and coco.names are in the same folder
try:
    net = cv2.dnn.readNet("yolov3-tiny.weights", "yolov3-tiny.cfg")
    # Use GPU if available (optional, defaults to CPU which is fine for Tiny)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    
    with open("coco.names", "r") as f:
        classes = [line.strip() for line in f.readlines()]
    
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    print("YOLO Loaded Successfully!")
except Exception as e:
    print(f"WARNING: YOLO files not found. Object detection will crash if enabled. Error: {e}")
    net = None

# --- NUMBA KERNELS ---
@jit(nopython=True, parallel=True)
def parallel_tiled_clahe(image, clip_limit, grid_rows=8, grid_cols=8):
    height, width = image.shape
    tile_h = height // grid_rows
    tile_w = width // grid_cols
    tile_cdfs = np.zeros((grid_rows, grid_cols, 256), dtype=np.float32)
    
    for r in prange(grid_rows):
        for c in range(grid_cols):
            y_start, y_end = r * tile_h, (r + 1) * tile_h
            x_start, x_end = c * tile_w, (c + 1) * tile_w
            hist = np.zeros(256, dtype=np.int32)
            for y in range(y_start, y_end):
                for x in range(x_start, x_end):
                    val = image[y, x]
                    hist[val] += 1
            tile_pixels = (y_end - y_start) * (x_end - x_start)
            clip_val = int(clip_limit * (tile_pixels / 256.0))
            if clip_val < 1: clip_val = 1
            excess = 0
            for i in range(256):
                if hist[i] > clip_val:
                    excess += hist[i] - clip_val
                    hist[i] = clip_val
            increment = excess // 256
            for i in range(256):
                hist[i] += increment
            cdf = np.zeros(256, dtype=np.float32)
            acc = 0
            for i in range(256):
                acc += hist[i]
                cdf[i] = (acc / tile_pixels) * 255.0
            tile_cdfs[r, c, :] = cdf

    output = np.zeros_like(image)
    for y in prange(height):
        for x in range(width):
            gy = (y / tile_h) - 0.5
            gx = (x / tile_w) - 0.5
            r1 = int(math.floor(gy)); c1 = int(math.floor(gx))
            r2 = r1 + 1; c2 = c1 + 1
            if r1 < 0: r1 = 0
            if r2 >= grid_rows: r2 = grid_rows - 1
            if c1 < 0: c1 = 0
            if c2 >= grid_cols: c2 = grid_cols - 1
            wy2 = gy - r1; wy1 = 1.0 - wy2
            wx2 = gx - c1; wx1 = 1.0 - wx2
            val = image[y, x]
            val11 = tile_cdfs[r1, c1, val]; val12 = tile_cdfs[r1, c2, val]
            val21 = tile_cdfs[r2, c1, val]; val22 = tile_cdfs[r2, c2, val]
            res_top = val11 * wx1 + val12 * wx2
            res_bot = val21 * wx1 + val22 * wx2
            res = res_top * wy1 + res_bot * wy2
            output[y, x] = int(res)
    return output

@jit(nopython=True, parallel=True)
def parallel_sobel_edges(image):
    rows, cols = image.shape
    output = np.zeros((rows, cols), dtype=np.uint8)
    gx_kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    gy_kernel = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    for i in prange(1, rows-1):
        for j in range(1, cols-1):
            region = image[i-1:i+2, j-1:j+2]
            gx = np.sum(region * gx_kernel)
            gy = np.sum(region * gy_kernel)
            mag = math.sqrt(gx**2 + gy**2)
            if mag > 255: mag = 255
            output[i, j] = int(mag)
    return output

# --- NEW HELPER FUNCTIONS ---

def apply_zoom(image, zoom_factor=2.0):
    """Crops the center of the image and resizes it back up."""
    h, w, _ = image.shape
    center_x, center_y = w // 2, h // 2
    radius_x, radius_y = int(w / (2 * zoom_factor)), int(h / (2 * zoom_factor))
    
    # Crop center
    min_x, max_x = center_x - radius_x, center_x + radius_x
    min_y, max_y = center_y - radius_y, center_y + radius_y
    cropped = image[min_y:max_y, min_x:max_x]
    
    # Resize back to original
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

def detect_objects(image):
    """Runs YOLOv3-Tiny to detect objects."""
    if net is None: return image
    
    height, width, _ = image.shape
    # Prepare input blob
    blob = cv2.dnn.blobFromImage(image, 0.00392, (320, 320), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)
    
    # Information to display
    class_ids = []
    confidences = []
    boxes = []
    
    # Parse outputs
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5: # Threshold
                # Object detected
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)
                
    # Non-max suppression to remove duplicate boxes
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
    
    for i in range(len(boxes)):
        if i in indexes:
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            color = (0, 255, 255) # Yellow box
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
            cv2.putText(image, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
    return image

def generate_frames():
    global mode, uploaded_image, colormap_mode, edge_mode, yolo_mode, zoom_mode
    
    while True:
        frame = None
        if mode == "webcam":
            success, cam_frame = camera.read()
            if success: frame = cam_frame
        elif mode == "image" and uploaded_image is not None:
            frame = uploaded_image.copy()
            
        if frame is None:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "No Source", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        frame = cv2.resize(frame, (640, 480))

        # --- PROCESSING PIPELINE ---
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # 1. ENHANCE (CLAHE)
        l_enhanced = parallel_tiled_clahe(l, float(current_clip_limit), 8, 8)
        
        # 2. MERGE
        lab_enhanced = cv2.merge((l_enhanced, a, b))
        final_frame = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

        # 3. APPLY ZOOM (Reading Loupe)
        if zoom_mode == 1:
            final_frame = apply_zoom(final_frame, zoom_factor=2.0)

        # 4. APPLY EDGES (Safety)
        if edge_mode == 1:
            edges = parallel_sobel_edges(l)
            mask = edges > 50
            final_frame[mask] = [0, 255, 0] # Green

        # 5. APPLY HEATMAP
        if colormap_mode == 1:
            final_frame = cv2.applyColorMap(final_frame, cv2.COLORMAP_JET)

        # 6. APPLY YOLO (Smart Labeling) - Applied last so text is readable
        if yolo_mode == 1:
            final_frame = detect_objects(final_frame)

        # --- SPLIT SCREEN ---
        combined = np.hstack((frame, final_frame))
        
        # Labels
        cv2.rectangle(combined, (10, 10), (130, 40), (0,0,0), -1)
        cv2.putText(combined, "Original", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        
        cv2.rectangle(combined, (650, 10), (830, 40), (0,0,0), -1)
        
        # Dynamic Label
        status_text = "Enhanced"
        if yolo_mode: status_text = "AI Labels"
        elif zoom_mode: status_text = "Zoom 2x"
        
        cv2.putText(combined, status_text, (660, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        
        ret, buffer = cv2.imencode('.jpg', combined)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.get("/video_feed")
def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.post("/update_settings/{clip_val}")
def update_settings(clip_val: float):
    global current_clip_limit
    current_clip_limit = clip_val
    return {"status": "updated"}

@app.post("/set_mode/{new_mode}")
def set_mode(new_mode: str):
    global mode
    if new_mode in ["webcam", "image"]: mode = new_mode
    return {"status": "mode_changed"}

@app.post("/upload_image")
async def upload_image(file: UploadFile = File(...)):
    global uploaded_image, mode
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    uploaded_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    mode = "image"
    return {"status": "image_uploaded"}

# --- TOGGLE ENDPOINTS ---
@app.post("/toggle_heatmap/{val}")
def toggle_heatmap(val: int):
    global colormap_mode
    colormap_mode = val
    return {"status": "updated", "val": colormap_mode}

@app.post("/toggle_edges/{val}")
def toggle_edges(val: int):
    global edge_mode
    edge_mode = val
    return {"status": "updated", "val": edge_mode}

@app.post("/toggle_yolo/{val}")
def toggle_yolo(val: int):
    global yolo_mode
    yolo_mode = val
    return {"status": "updated", "val": yolo_mode}

@app.post("/toggle_zoom/{val}")
def toggle_zoom(val: int):
    global zoom_mode
    zoom_mode = val
    return {"status": "updated", "val": zoom_mode}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)