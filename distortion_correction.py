import cv2
import numpy as np

# Load image
img = cv2.imread(r"C:\Users\eleus\Downloads\image_0_step_rotation (5).jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, 50, 150)

cv2.imshow("canny ", edges)
cv2.waitKey(0)

# Find contours
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
c = max(contours, key=cv2.contourArea)

# Fit ellipse
(x, y), (MA, ma), angle = cv2.fitEllipse(c)

# Ellipse extreme points (top, bottom, left, right)
ellipse_points = np.float32([
    [x, y - ma / 2],  # top
    [x, y + ma / 2],  # bottom
    [x - MA / 2, y],  # left
    [x + MA / 2, y]  # right
])

# Target circle (with average radius)
R = (MA + ma) / 4
circle_points = np.float32([
    [x, y - R],
    [x, y + R],
    [x - R, y],
    [x + R, y]
])

M = cv2.getPerspectiveTransform(ellipse_points, circle_points)
corrected = cv2.warpPerspective(img, M, (img.shape[1], img.shape[0]))

cv2.imshow("corrected image", corrected)
cv2.waitKey(0)


def distortion_correction(image, estimated_center, black_color_lt=[45, 45, 45]):
    # Convert to grayscale for boundary detection
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape
    cc, cr = estimated_center  # (x, y)

    # Threshold to detect "black"
    _, mask = cv2.threshold(gray, black_color_lt[0], 255, cv2.THRESH_BINARY)

    # Find extreme points
    top_point, bottom_point, left_point, right_point = None, None, None, None

    # Scan upward
    for r in range(cr, -1, -1):
        if mask[r, cc] == 0:
            top_point = (cc, r)
            break

    # Scan downward
    for r in range(cr, h):
        if mask[r, cc] == 0:
            bottom_point = (cc, r)
            break

    # Scan left
    for c in range(cc, -1, -1):
        if mask[cr, c] == 0:
            left_point = (c, cr)
            break

    # Scan right
    for c in range(cc, w):
        if mask[cr, c] == 0:
            right_point = (c, cr)
            break

    if None in [top_point, bottom_point, left_point, right_point]:
        raise ValueError("Could not detect all ellipse boundary points.")

    # Prepare source (ellipse extremes)
    src_pts = np.float32([
        top_point,
        bottom_point,
        left_point,
        right_point
    ])

    # Target circle (square bounding box around circle)
    R = int(max(
        np.linalg.norm(np.array(top_point) - np.array(bottom_point)),
        np.linalg.norm(np.array(left_point) - np.array(right_point))
    ) / 2)

    dst_pts = np.float32([
        (cc, cr - R),  # top
        (cc, cr + R),  # bottom
        (cc - R, cr),  # left
        (cc + R, cr)  # right
    ])

    # Compute perspective transform
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)

    # Warp the full image
    corrected = cv2.warpPerspective(image, M, (w, h))

    return corrected
