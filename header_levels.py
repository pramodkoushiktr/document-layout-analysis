import numpy as np
from sklearn.cluster import KMeans

def assign_header_levels(boxes, classes, class_names, max_levels=3):
    """
    Dynamically assign up to 3 header levels based on box area clustering.
    """

    header_indices = []
    areas = []

    for i, c in enumerate(classes):
        if class_names[int(c)] == "Section-header":
            x1, y1, x2, y2 = boxes[i]
            area = (x2 - x1) * (y2 - y1)
            header_indices.append(i)
            areas.append(area)

    if len(areas) == 0:
        return {}

    areas = np.array(areas).reshape(-1, 1)

    # Decide number of clusters
    k = min(max_levels, len(areas))

    if k == 1:
        return {header_indices[0]: "Header-1"}

    # KMeans clustering
    kmeans = KMeans(n_clusters=k, random_state=0, n_init=10)
    labels = kmeans.fit_predict(areas)

    # Sort clusters by mean area (descending)
    cluster_means = {}
    for cluster_id in range(k):
        cluster_means[cluster_id] = areas[labels == cluster_id].mean()

    sorted_clusters = sorted(
        cluster_means.items(), key=lambda x: x[1], reverse=True
    )

    cluster_to_level = {
        cluster_id: f"Header-{rank+1}"
        for rank, (cluster_id, _) in enumerate(sorted_clusters)
    }

    header_levels = {}
    for idx, cluster_id in zip(header_indices, labels):
        header_levels[idx] = cluster_to_level[cluster_id]

    return header_levels
