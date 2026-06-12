import os
import time
import base64
import shutil
from io import BytesIO
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2

from model import StandardUNet

app = FastAPI(title="CARLA Semantic Segmentation Inference API")

# Allow CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
checkpoint_path = r"D:\CARLA_0.9.16\carla_unet_checkpoint.pth"
temp_dir = "./temp_media"
os.makedirs(temp_dir, exist_ok=True)

# In-memory dictionary to track async video processing task states
video_tasks = {}

# Colors matching your trained dataset palette
TARGET_COLORS = [
    [157, 234, 50],   # Class 1: Lane markings (Yellow)
    [107, 142, 35],   # Class 2: Trees/Vegetation (Green)
    [0, 0, 142],      # Class 3: Vehicles (Blue)
    [244, 35, 232]    # Class 4: Sidewalks/Footpath (Light Pink)
]

CLASS_NAMES = {
    0: "Background/Road",
    1: "Lane Markings",
    2: "Vegetation",
    3: "Vehicles",
    4: "Sidewalks"
}

# Load Model
device = torch.device('cpu')
model = StandardUNet(num_classes=5)
if os.path.exists(checkpoint_path):
    print(f"Loading weights from {checkpoint_path} to CPU...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state'])
else:
    print(f"WARNING: Checkpoint not found at {checkpoint_path}! Running with uninitialized weights.")
model.to(device)
model.eval()

# Transforms
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def create_color_mask(class_map):
    # Generates RGB mask from class index map
    mask_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    for class_idx, color in enumerate(TARGET_COLORS, start=1):
        mask_rgb[class_map == class_idx] = color
    return mask_rgb

def run_inference(pil_img, car_threshold=0.25, sidewalk_threshold=0.35, lane_threshold=None, selected_classes=None):
    # Run model prediction
    img_tensor = transform(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.softmax(output, dim=1).squeeze(0).cpu().numpy()
        preds = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()
        
        # 1. Car class (Class 3) thresholding:
        # Revert car predictions if confidence is below 25%
        car_preds = (preds == 3)
        preds[car_preds & (probs[3] < car_threshold)] = 0
        # Force label as car if confidence meets or exceeds 25%
        preds[probs[3] >= car_threshold] = 3
        
        # 2. Sidewalk class (Class 4) thresholding:
        # Revert sidewalk predictions if confidence is below 35%
        sidewalk_preds = (preds == 4)
        preds[sidewalk_preds & (probs[4] < sidewalk_threshold)] = 0
        
        # 3. Lane class (Class 1) thresholding (conditional):
        if lane_threshold is not None:
            # Force label as lane if confidence meets or exceeds lane_threshold
            preds[probs[1] >= lane_threshold] = 1
            
        # Filter predictions to keep only selected classes
        if selected_classes is not None:
            mask = np.isin(preds, list(selected_classes))
            preds[~mask] = 0
            
    return preds

def draw_car_boxes(image_np, preds):
    # Find vehicle contours and draw boxes
    car_mask = (preds == 3).astype(np.uint8) * 255
    contours, _ = cv2.findContours(car_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h >= 6:  # filter out tiny noise patches
            # Draw red rectangle (image_np is RGB)
            cv2.rectangle(image_np, (x, y), (x + w, y + h), (255, 0, 0), 1)
            # Add text label
            cv2.putText(
                image_np, 
                "Car", 
                (x, max(y - 2, 8)), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.25, 
                (255, 0, 0), 
                1, 
                cv2.LINE_AA
            )
    return image_np

@app.post("/predict-image")
async def predict_image(file: UploadFile = File(...), classes: str = None, lane_threshold: float = None):
    try:
        contents = await file.read()
        pil_img = Image.open(BytesIO(contents)).convert("RGB")
        original_resized = pil_img.resize((256, 256))
        
        selected_set = None
        if classes:
            selected_set = {int(c) for c in classes.split(",")}
            
        start_time = time.time()
        preds = run_inference(pil_img, lane_threshold=lane_threshold, selected_classes=selected_set)
        inference_time_ms = int((time.time() - start_time) * 1000)
        
        # Create Color Mask and Overlay
        mask_rgb = create_color_mask(preds)
        original_np = np.array(original_resized)
        
        # Alpha blending: 60% original, 40% mask
        alpha = 0.4
        overlay_np = (original_np * (1 - alpha) + mask_rgb * alpha).astype(np.uint8)
        
        # Draw bounding boxes and text labels
        mask_rgb = draw_car_boxes(mask_rgb, preds)
        overlay_np = draw_car_boxes(overlay_np, preds)
        
        # Calculate percentages
        unique, counts = np.unique(preds, return_counts=True)
        counts_dict = dict(zip(unique, counts))
        total_pixels = 256 * 256
        stats = []
        for class_idx in range(5):
            pixel_count = int(counts_dict.get(class_idx, 0))
            percentage = round((pixel_count / total_pixels) * 100, 2)
            stats.append({
                "class_id": class_idx,
                "name": CLASS_NAMES[class_idx],
                "percentage": percentage
            })
            
        # Encode images to base64
        buffered_orig = BytesIO()
        original_resized.save(buffered_orig, format="PNG")
        orig_b64 = base64.b64encode(buffered_orig.getvalue()).decode()
        
        buffered_mask = BytesIO()
        Image.fromarray(mask_rgb).save(buffered_mask, format="PNG")
        mask_b64 = base64.b64encode(buffered_mask.getvalue()).decode()
        
        buffered_overlay = BytesIO()
        Image.fromarray(overlay_np).save(buffered_overlay, format="PNG")
        overlay_b64 = base64.b64encode(buffered_overlay.getvalue()).decode()
        
        return {
            "original_image": f"data:image/png;base64,{orig_b64}",
            "mask_image": f"data:image/png;base64,{mask_b64}",
            "overlay_image": f"data:image/png;base64,{overlay_b64}",
            "inference_time_ms": inference_time_ms,
            "stats": stats
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict-video")
async def predict_video(file: UploadFile = File(...), task_id: str = None, classes: str = None, lane_threshold: float = None):
    # Save uploaded video to temp file
    input_path = os.path.join(temp_dir, f"input_{file.filename}")
    output_path = os.path.join(temp_dir, f"output_{file.filename}")
    
    if task_id:
        video_tasks[task_id] = {
            "status": "processing",
            "progress": 0,
            "processed_frames": 0,
            "total_frames": 0
        }
    
    selected_set = None
    if classes:
        selected_set = {int(c) for c in classes.split(",")}
        
    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        if task_id:
            video_tasks[task_id]["status"] = "failed"
        raise HTTPException(status_code=400, detail="Could not open video file.")
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or np.isnan(fps):
        fps = 20.0
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if task_id:
        video_tasks[task_id]["total_frames"] = total_frames
        
    # Set up video writer at 256x256 for fast CPU processing
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_path, fourcc, fps, (256, 256))
    
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # OpenCV uses BGR, convert to RGB for PIL/Model
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            original_resized = pil_img.resize((256, 256))
            
            # Predict
            preds = run_inference(pil_img, lane_threshold=lane_threshold, selected_classes=selected_set)
            mask_rgb = create_color_mask(preds)
            
            # Blend
            original_np = np.array(original_resized)
            alpha = 0.4
            overlay_np = (original_np * (1 - alpha) + mask_rgb * alpha).astype(np.uint8)
            
            # Draw bounding boxes on video frames
            overlay_np = draw_car_boxes(overlay_np, preds)
            
            # Convert back to BGR for OpenCV VideoWriter
            overlay_bgr = cv2.cvtColor(overlay_np, cv2.COLOR_RGB2BGR)
            out.write(overlay_bgr)
            
            frame_idx += 1
            if task_id and total_frames > 0:
                progress = min(99, int((frame_idx / total_frames) * 100))
                video_tasks[task_id]["progress"] = progress
                video_tasks[task_id]["processed_frames"] = frame_idx
            
        cap.release()
        out.release()
        
        if task_id:
            video_tasks[task_id]["status"] = "completed"
            video_tasks[task_id]["progress"] = 100
            video_tasks[task_id]["processed_frames"] = frame_idx
            
        return FileResponse(output_path, media_type="video/mp4", filename=f"segmented_{file.filename}")
    except Exception as e:
        cap.release()
        out.release()
        if task_id:
            video_tasks[task_id]["status"] = "failed"
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/video-progress/{task_id}")
async def get_video_progress(task_id: str):
    if task_id in video_tasks:
        return video_tasks[task_id]
    return {"status": "not_found", "progress": 0}
