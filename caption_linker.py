import numpy as np

def link_captions(boxes, classes, class_names):
    """
    Link Table/Picture with nearest caption or nearest text below.
    """
    links = []

    for i, cls in enumerate(classes):
        label = class_names[int(cls)]
        if label not in ["Table", "Picture"]:
            continue

        x1, y1, x2, y2 = boxes[i]
        best_j = None
        best_dist = float("inf")

        for j, c2 in enumerate(classes):
            if i == j:
                continue

            candidate_label = class_names[int(c2)]
            if candidate_label not in ["Caption", "Text"]:
                continue

            cx1, cy1, cx2, cy2 = boxes[j]

            # must be BELOW
            if cy1 <= y2:
                continue

            vertical_dist = cy1 - y2
            horizontal_overlap = min(x2, cx2) - max(x1, cx1)

            if horizontal_overlap <= 0:
                continue

            if vertical_dist < best_dist:
                best_dist = vertical_dist
                best_j = j

        if best_j is not None:
            links.append((i, best_j))

    return links
