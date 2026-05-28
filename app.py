import base64
import io
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
from PIL import Image

app = Flask(__name__)

# Load Model (Downloads automatically on first run)
# ✅ THIS FIXES IT (YOLO-World supports set_classes)
model = YOLO("yolov8l-world.pt") # Standard model
# Remove model.set_classes(...) completely  # Using 's' (small) model for balance as per your UI default

def get_heatmap(image, detections):
    """Generates a density heatmap overlay."""
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    boxes = detections.boxes.xyxy.cpu().numpy()
    
    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
        radius = int(max((x2 - x1), (y2 - y1)) / 3)
        cv2.circle(mask, (center_x, center_y), radius, (1), -1)
    
    mask = cv2.GaussianBlur(mask, (99, 99), 0)
    if np.max(mask) > 0: mask = mask / np.max(mask) * 255
    heatmap = cv2.applyColorMap(np.uint8(mask), cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 0.6, heatmap, 0.4, 0)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    
    file = request.files['image']
    conf_threshold = float(request.form.get('conf_threshold', 0.25))
    enable_heatmap = request.form.get('enable_heatmap') == 'true'
    
    # Get custom classes from the UI
    custom_classes_txt = request.form.get('custom_classes', '').strip()
    
    # 🚀 DYNAMIC LOGIC
    if custom_classes_txt:
        # If user typed something, tell YOLO-World to look for ONLY that
        classes_list = [c.strip() for c in custom_classes_txt.split(',')]
        model.set_classes(classes_list)
    else:
        # If empty, look for EVERYTHING (standard COCO classes + common objects)
        # Note: YOLO-World behaves best when given classes, but this resets it

        model.set_classes([
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
            "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
            "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
            "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
            "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
            "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
            "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
            "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
            "hair drier", "toothbrush", "pen", "lamp", "fish", "sharpener", "highlighter", "tiger", "lion", "rhino",
            "hippopotamus", "wallet", "shoe", "watch", "screw", "glasses"
        ])
    # Convert file to Image
    img = Image.open(file.stream).convert("RGB")
    img_cv = np.array(img)
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR)
    
    # Run Inference
    results = model.predict(img_cv, conf=conf_threshold, iou=0.5)[0]
    
    # ... (The rest of the function remains exactly the same as before) ...
    # (Copy the counting logic, heatmap logic, and return jsonify from previous code)
    
    # [Rest of code omitted for brevity - keep your existing counting/drawing logic here]
    
    # --- Quick copy of the return block to ensure it works ---
    class_counts = {}
    total_objects = len(results.boxes)
    class_ids = results.boxes.cls.cpu().numpy()
    names = results.names
    
    for cls_id in class_ids:
        name = names[int(cls_id)]
        class_counts[name] = class_counts.get(name, 0) + 1
    
    top_class = max(class_counts, key=class_counts.get) if class_counts else "None"
    
    if enable_heatmap:
        final_img = get_heatmap(img_cv, results)
    else:
        final_img = results.plot()
        
    final_img = cv2.cvtColor(final_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(final_img)
    buff = io.BytesIO()
    pil_img.save(buff, format="JPEG")
    img_str = base64.b64encode(buff.getvalue()).decode("utf-8")
    
    return jsonify({
        'processed_image': img_str,
        'total_objects': total_objects,
        'top_class': top_class,
        'counts': class_counts,
        'success': True
    })
if __name__ == '__main__':
    app.run(debug=True, port=5000)