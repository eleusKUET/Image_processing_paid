import cv2
import numpy as np

def detect_edges(image_path, low_threshold=50, high_threshold=150, display=False, save_path=None):
    """
    Detect edges in an image using Canny edge detection.

    Parameters:
    - image_path (str): Path to the input image.
    - low_threshold (int): Lower threshold for the hysteresis procedure in Canny.
    - high_threshold (int): Higher threshold for the hysteresis procedure in Canny.
    - display (bool): Whether to display the original and edge-detected images.
    - save_path (str): If provided, saves the edge-detected image to this path.

    Returns:
    - edges (numpy.ndarray): The edge-detected image.
    """
    # Read the image
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Image not found at path: {image_path}")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Apply GaussianBlur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)

    # Detect edges using Canny
    edges = cv2.Canny(blurred, low_threshold, high_threshold)

    if display:
        cv2.imshow('Original Image', img)
        cv2.imshow('Edge Detected Image', edges)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    if save_path:
        cv2.imwrite(save_path, edges)

    return edges

edges = detect_edges(r"C:\Users\eleus\Downloads\image_15_degree_rotation.jpg", 60, 150, display=True, save_path='edges.jpg')
