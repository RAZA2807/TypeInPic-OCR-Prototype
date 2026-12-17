import cv2
import numpy as np


def rectify_perspective(image, polygon_points):
    points = np.asarray(polygon_points, dtype=np.float32)
    if points.shape != (4, 2):
        raise ValueError("Exactly four (x, y) polygon points are required")

    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)
    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]

    top_width = np.linalg.norm(ordered[1] - ordered[0])
    bottom_width = np.linalg.norm(ordered[2] - ordered[3])
    left_height = np.linalg.norm(ordered[3] - ordered[0])
    right_height = np.linalg.norm(ordered[2] - ordered[1])
    output_width = max(int(round(max(top_width, bottom_width))), 1)
    output_height = max(int(round(max(left_height, right_height))), 1)

    destination_points = np.array([
        [0, 0],
        [output_width - 1, 0],
        [output_width - 1, output_height - 1],
        [0, output_height - 1]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(
        ordered,
        destination_points
    )
    return cv2.warpPerspective(
        image,
        matrix,
        (output_width, output_height)
    )