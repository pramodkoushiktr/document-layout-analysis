import cv2
import matplotlib.pyplot as plt

COLOR_MAP = {
    "Header-1": (0, 255, 0),
    "Header-2": (0, 200, 255),
    "Header-3": (255, 200, 0),
    "Text": (255, 0, 0),
    "Table": (255, 0, 255),
    "Picture": (0, 255, 255),
    "Caption": (180, 180, 180),
}

def box_center(box):
    x1, y1, x2, y2 = box
    return int((x1 + x2) / 2), int((y1 + y2) / 2)

def visualize_layout(image, boxes, classes, class_names, header_levels, caption_links):
    img = image.copy()

    # ---- Draw bounding boxes ----
    for i, (box, cls) in enumerate(zip(boxes, classes)):
        x1, y1, x2, y2 = map(int, box)

        label = class_names[int(cls)]
        if i in header_levels:
            label = header_levels[i]

        color = COLOR_MAP.get(label, (200, 200, 200))

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            img,
            label,
            (x1, max(y1 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    # ---- Draw caption links (CENTER → CENTER with arrow) ----
    for src, tgt in caption_links:
        src_center = box_center(boxes[src])
        tgt_center = box_center(boxes[tgt])

        cv2.arrowedLine(
            img,
            src_center,
            tgt_center,
            color=(0, 0, 0),
            thickness=2,
            tipLength=0.03
        )

    # ---- Show full page ----
    h, w, _ = img.shape
    plt.figure(figsize=(w / 80, h / 80))
    plt.imshow(img)
    plt.axis("off")
    plt.show()
