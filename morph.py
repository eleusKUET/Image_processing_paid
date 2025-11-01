import cv2

import numpy as np
from collections import deque

def find_circle_center(image):
    circles = cv2.HoughCircles(image, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
                               param1=50, param2=30, minRadius=100, maxRadius=300)
    if circles is not None:
        circles = np.uint16(np.around(circles))
        return (circles[0][0][0], circles[0][0][1]), circles[0][0][2]
    return None, None


def get_continuous_edges_opencv(image, min_area=300):
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(gray, (5, 5), sigmaX=1.0)

    # Compute Sobel gradients
    sobel_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = cv2.convertScaleAbs(np.hypot(sobel_x, sobel_y))

    # Threshold to create binary image
    _, binary = cv2.threshold(gradient_magnitude, 20, 255, cv2.THRESH_BINARY)

    # Apply morphological closing
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Remove small components
    # Find all connected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    # Create a mask to keep only large enough components
    mask = np.zeros_like(closed, dtype=np.uint8)

    # The first component is the background, so we start from 1
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            mask[labels == i] = 255

    return mask

def flood_fill_binary(image, filled_image, start_point, fill_value=0):
    image = image.copy()
    filled_image = filled_image.copy()

    height, width = filled_image.shape
    y, x = start_point
    x = int(x)
    y = int(y)

    if x < 0 or x >= width or y < 0 or y >= height:
        return filled_image

    if image[y, x] != 0:
        return filled_image

    queue = deque()
    queue.append((y, x))
    filled_image[y, x] = fill_value
    image[y, x] = 255

    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 4-connected

    while queue:
        current_y, current_x = queue.popleft()

        for dy, dx in neighbors:
            ny, nx = current_y + dy, current_x + dx
            if 0 <= ny < height and 0 <= nx < width and image[ny, nx] == 0:
                queue.append((ny, nx))
                filled_image[ny, nx] = fill_value  # Mark immediately to avoid revisits
                image[ny, nx] = 255

    return filled_image


# Example usage
image = cv2.imread(r"C:\Users\eleus\Downloads\image_0_degree_rotation (3).jpg")
smooth_edges = get_continuous_edges_opencv(image)

center, radius = find_circle_center(smooth_edges)
cv2.circle(image, center, radius, (0, 0, 255), 2)
cv2.circle(image, center, 6, (0, 0, 255), -1)
cv2.imshow("circled", image)


gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
result = flood_fill_binary(smooth_edges, gray_image, (center[1], center[0]), 60)
print(center)
cv2.imshow("result", result)

cv2.imshow("Continuous Edge Map", smooth_edges)
cv2.waitKey(0)
cv2.destroyAllWindows()
