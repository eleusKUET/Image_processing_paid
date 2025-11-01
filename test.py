import cv2
import numpy as np

def binary_sobel_scharr_edges(
    bgr_image,
    sobel_ksize=3,
    sobel_thresh_x=100,
    sobel_thresh_y=100,
    sobel_thresh_xy=100,
    scharr_thresh_x=100,
    scharr_thresh_y=100,
    scharr_thresh_xy=100
):
    """
    Applies Sobel and Scharr filters (X, Y, XY) and returns binary thresholded outputs.
    Also computes gradient magnitude maps (X, Y, XY).
    """

    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

    # Sobel
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=sobel_ksize)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=sobel_ksize)
    sobel_x_abs = cv2.convertScaleAbs(sobel_x)
    sobel_y_abs = cv2.convertScaleAbs(sobel_y)
    sobel_xy = cv2.addWeighted(sobel_x_abs, 0.5, sobel_y_abs, 0.5, 20)

    # Scharr
    scharr_x = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
    scharr_y = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
    scharr_x_abs = cv2.convertScaleAbs(scharr_x)
    scharr_y_abs = cv2.convertScaleAbs(scharr_y)
    scharr_xy = cv2.addWeighted(scharr_x_abs, 0.5, scharr_y_abs, 0.5, 0)

    # Thresholding
    _, sobel_x_bin = cv2.threshold(sobel_x_abs, sobel_thresh_x, 255, cv2.THRESH_BINARY)
    _, sobel_y_bin = cv2.threshold(sobel_y_abs, sobel_thresh_y, 255, cv2.THRESH_BINARY)
    _, sobel_xy_bin = cv2.threshold(sobel_xy, sobel_thresh_xy, 255, cv2.THRESH_BINARY)

    _, scharr_x_bin = cv2.threshold(scharr_x_abs, scharr_thresh_x, 255, cv2.THRESH_BINARY)
    _, scharr_y_bin = cv2.threshold(scharr_y_abs, scharr_thresh_y, 255, cv2.THRESH_BINARY)
    _, scharr_xy_bin = cv2.threshold(scharr_xy, scharr_thresh_xy, 255, cv2.THRESH_BINARY)



    # Gradient magnitude (non-binarized)
    sobel_gradient_xy = cv2.convertScaleAbs(np.hypot(sobel_x, sobel_y))
    scharr_gradient_xy = cv2.convertScaleAbs(np.hypot(scharr_x, scharr_y))
    _, sobel_gradient_xy = cv2.threshold(sobel_gradient_xy, sobel_thresh_xy, 255, cv2.THRESH_BINARY)
    _, scharr_gradient_xy = cv2.threshold(scharr_gradient_xy, scharr_thresh_xy, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(sobel_xy_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    smoothed = np.zeros_like(sobel_xy)
    cv2.drawContours(smoothed, contours, -1, 255, thickness=1)
    cv2.imshow('smooth', smoothed)

    return {
        "sobel_x_bin": sobel_x_bin,
        "sobel_y_bin": sobel_y_bin,
        "sobel_xy_bin": sobel_xy_bin,
        "scharr_x_bin": scharr_x_bin,
        "scharr_y_bin": scharr_y_bin,
        "scharr_xy_bin": scharr_xy_bin,
        "sobel_gradient_xy": sobel_gradient_xy,
        "scharr_gradient_xy": scharr_gradient_xy
    }

# Load image
image = cv2.imread(r"C:\Users\eleus\Downloads\image_0_degree_rotation (3).jpg")

# Apply edge filters
results = binary_sobel_scharr_edges(
    image,
    sobel_ksize=3,
    sobel_thresh_x=50,
    sobel_thresh_y=50,
    sobel_thresh_xy=50,
    scharr_thresh_x=120,
    scharr_thresh_y=120,
    scharr_thresh_xy=120
)

# Display results
cv2.imshow("Sobel X", results["sobel_x_bin"])
cv2.imshow("Sobel Y", results["sobel_y_bin"])
cv2.imshow("Sobel Combined", results["sobel_xy_bin"])
cv2.imshow("Scharr X", results["scharr_x_bin"])
cv2.imshow("Scharr Y", results["scharr_y_bin"])
cv2.imshow("Scharr Combined", results["scharr_xy_bin"])
cv2.imshow("Sobel Gradient XY", results["sobel_gradient_xy"])
cv2.imshow("Scharr Gradient XY", results["scharr_gradient_xy"])

cv2.waitKey(0)
cv2.destroyAllWindows()
