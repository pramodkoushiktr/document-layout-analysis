import cv2
import torch
from ultralytics import YOLO

from header_levels import assign_header_levels
from caption_linker import link_captions
from visualize import visualize_layout

IMAGE_PATH = "data/sample_page.jpg"
MODEL_PATH = "models/doclayout_yolov8.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# Load model
yolo = YOLO(MODEL_PATH)

# Load image
img = cv2.imread(IMAGE_PATH)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Detect layout
results = yolo(img_rgb, verbose=False)[0]

boxes = results.boxes.xyxy.cpu().numpy()
classes = results.boxes.cls.cpu().numpy()
class_names = results.names

print(f"Detected regions: {len(boxes)}")

# Header levels
header_levels = assign_header_levels(boxes, classes, class_names)

# Caption linking
caption_links = link_captions(boxes, classes, class_names)

print("\nFigure / Table → Caption Links:")
for src, tgt in caption_links:
    print(f"{class_names[int(classes[src])]} {src} → {class_names[int(classes[tgt])]} {tgt}")

# Visualize
visualize_layout(
    img_rgb,
    boxes,
    classes,
    class_names,
    header_levels,
    caption_links
)
