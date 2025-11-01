import os
import cv2
import numpy as np
import pandas as pd
import math

THRESHOLD_VALUE = 160



def get_jpg_files(folder_path):
    return [f for f in os.listdir(folder_path) if f.lower().endswith('.jpg')]

def store_values_in_excel(file_name, sheet_name, rows):
    df = pd.DataFrame(rows, columns=["File_name", "Energy", "Straightline_distance", "Normal_distance"])
    df.to_excel(file_name, sheet_name=sheet_name, index=False)

def find_circle_center(image):
    circles = cv2.HoughCircles(image, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
                               param1=50, param2=30, minRadius=100, maxRadius=300)
    if circles is not None:
        circles = np.uint16(np.around(circles))
        return (circles[0][0][0], circles[0][0][1]), circles[0][0][2]
    return None, None

def binary_converter(gray_image):
    median_filtered = cv2.medianBlur(gray_image, 15)
    gaussian_filtered = cv2.GaussianBlur(median_filtered, (5, 5), 0)
    _, binary_image = cv2.threshold(gaussian_filtered, THRESHOLD_VALUE, 255, cv2.THRESH_BINARY)
    return binary_image

def points_in_circle(center, radius):
    cx, cy = np.int64(center)
    r_squared = np.int64(radius) ** 2
    return [(x, y) for x in range(cx - radius, cx + radius + 1)
            for y in range(cy - radius, cy + radius + 1) if (x - cx) ** 2 + (y - cy) ** 2 <= r_squared]


def find_points_of_border(image, file_name):
    border_points = []
    for y in range(image.shape[1] - 68):
        found = False
        for x in range(image.shape[0]):
            if image[x, y] and not found:
                border_points.append((x, y))
                found = True
    new_border_points = border_points[::30]

    border_image = np.zeros((image.shape[0], image.shape[1], 3)).astype(np.uint8)
    for x in range(image.shape[0]):
        for y in range(image.shape[1]):
            if image[x, y]:
                border_image[x, y] = (255, 255, 255)
    cv2.imshow(file_name, border_image)
    cv2.waitKey(0)
    for x, y in new_border_points:
        cv2.putText(border_image, f"({x}, {y})", (y - 10, x - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)
        cv2.circle(border_image, (y, x), 4, (0, 0, 255), -1)
    cv2.imshow(file_name, border_image)
    cv2.waitKey(0)
    cv2.imwrite(f"output_{file_name}", border_image)
    return border_points


def fit_line_and_draw(points, image):
    shape = image.shape
    new_points = []
    for x, y in points:
        new_points.append((y, x))
    points = new_points
    # Convert points to numpy array
    points = np.array(points, dtype=np.float32)

    # Use least squares method to fit a line
    [vx, vy, x0, y0] = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01)

    # Compute slope (m) and intercept (c)
    m = vy / vx
    c = y0 - m * x0

    # Create a blank image
    img = np.zeros((shape[0], shape[1], 3), dtype=np.uint8)
    for x in range(image.shape[0]):
        for y in range(image.shape[1]):
            if image[x, y]:
                img[x, y] = (255, 255, 255)

    # # Draw the original points
    # for x, y in points:
    #     cv2.circle(img, (int(x), int(y)), 3, (0, 0, 255), -1)

    # Define two points to draw the fitted line
    x1, y1 = 0, int(c)  # Left edge of image
    x2, y2 = shape[1], int(m * shape[1] + c)  # Right edge of image

    # Draw the line
    cv2.line(img, (x1, y1), (x2, y2), (255, 0, 0), 2)

    # Show the image
    cv2.imshow('Fitted Line', img)
    cv2.waitKey(0)
    # cv2.destroyAllWindows()

    return float(m), float(c)

def calculate_volume(image):
    volume = 0
    toggle = False
    for y in range(0, image.shape[1], 5):
        white_pixel = np.sum(image[:, y:y + 5] > 0)
        x_avg = np.mean(np.where(image[:, y:y + 5] > 0)[0]) if white_pixel else 0
        volume += white_pixel * (image.shape[0] - x_avg)
        toggle = not toggle
    return volume


def detect_area(image, binary_image, file_name):
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("No contours found!")
        return 0, 0, 0

    max_contour = max(contours, key=cv2.contourArea)
    final_image = np.zeros_like(binary_image)
    cv2.drawContours(final_image, [max_contour], -1, 255, cv2.FILLED)

    border_points = find_points_of_border(final_image, file_name)
    volume = calculate_volume(final_image)
    straightline_distance = np.linalg.norm(np.array(border_points[0]) - np.array(border_points[-1]))
    normal_distance = sum(np.linalg.norm(np.array(border_points[i]) - np.array(border_points[i - 1]))
                          for i in range(1, len(border_points)))


    m, c = fit_line_and_draw(border_points, final_image)
    return volume, straightline_distance, normal_distance, m, c


def integer_points_in_segment(h, k, x1, y1, x2, y2):
    # Convert center and chord endpoints to float to avoid overflow
    h, k, x1, y1, x2, y2 = map(float, (h, k, x1, y1, x2, y2))

    # Compute radius safely
    r = math.sqrt((x1 - h) ** 2 + (y1 - k) ** 2)

    # Compute slope of the chord
    if x1 == x2:  # Vertical chord case
        m = None
    else:
        m = (y2 - y1) / (x2 - x1)

    # Find bounding box to limit search space
    min_x, max_x = int(math.floor(h - r)), int(math.ceil(h + r))
    min_y, max_y = int(math.floor(k - r)), int(math.ceil(k + r))

    integer_points = []

    # Iterate over integer points in the bounding box
    for x in range(min_x, max_x + 1):
        for y in range(min_y, max_y + 1):
            # Convert to float before squaring to prevent overflow
            dx, dy = float(x - h), float(y - k)

            # Check if inside the circle
            if dx * dx + dy * dy <= r * r:
                # Check if above the chord
                if m is None:
                    # Vertical chord: Choose the side opposite to the center
                    if x >= x1:
                        integer_points.append((x, y))
                else:
                    # General case: Check if y is above the chord
                    y_chord = m * (x - x1) + y1
                    if y > y_chord:  # Change from `<=` to `>` to select the outer segment
                        integer_points.append((x, y))

    return integer_points

line_points = []

def get_pixel_coordinates(event, x, y, flags, param):
    global line_points
    if event == cv2.EVENT_LBUTTONDOWN:  # Left mouse button click
        print(f"Clicked at: ({x}, {y})")
        line_points.append((x, y))


# def threshold_black_array(img_array, threshold):
#     if len(img_array.shape) != 2:
#         raise ValueError("Input must be a 2D grayscale image array.")
#     result = img_array.copy()
#     result[result > threshold] = 0
#     return result

def process(image_path):
    image = cv2.imread(image_path)

    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    center, radius = find_circle_center(gray_image)

    # cv2.imshow("gray_image", gray_image)
    # cv2.waitKey(0)
    # gray_image = threshold_black_array(gray_image, 150)
    # cv2.imshow("gray_image", gray_image)
    # cv2.waitKey(0)

    cv2.namedWindow("Image")
    cv2.setMouseCallback("Image", get_pixel_coordinates)
    cv2.imshow("Image", image)
    cv2.waitKey(0)

    cv2.putText(image, f"({center[0]}, {center[1]})", (center[0] - 20, center[1] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.circle(image, center, 5, (0, 0, 255), -1)
    cv2.circle(image, center, radius, (0, 0, 255), 2)
    cv2.circle(image, center, radius+30, (0, 255, 0), 2)
    cv2.imshow("powder image", image)
    cv2.waitKey(0)

    if center is None:
        print(f"No circle detected in {image_path}")
        return 0, 0, 0

    radius -= 0
    binary_image = np.zeros_like(gray_image)
    for x, y in integer_points_in_segment(center[0], center[1], line_points[0][0], line_points[0][1], line_points[1][0], line_points[1][1]):
        if 0 <= x < binary_image.shape[1] and 0 <= y < binary_image.shape[0]:
            binary_image[y, x] = gray_image[y, x]

    cv2.imshow("", binary_image)
    cv2.waitKey(0)
    binary_image = binary_converter(binary_image)
    cv2.imshow("", binary_image)
    cv2.waitKey(0)

    return binary_image, detect_area(image, binary_image, os.path.basename(image_path))


# Main Execution
if __name__ == "__main__":
    file_name = r"C:\Users\eleus\Downloads\image_20_degree_rotation(7).jpg"
    files = [file_name]
    print("Processing files:", files)
    deg = ""
    for ch in file_name:
        if ch in "0123456789":
            deg += ch
    deg = int(deg)
    print(deg)


    pixel = 90.0/345

    for file in files:
        (output_image, (volume, straightline_distance, normal_distance, m, c)) = process(file)
        m = math.atan(m)*180.0/math.pi
        output_text = f"degree: {deg}, Energy: {volume* pixel**3}, Straight-line Distance: {straightline_distance * pixel}, Normal Distance: {normal_distance * pixel} slope: {m}, and c: {c}"
        print(output_text)
        # myfile = open("powder.txt", "a")
        # myfile.write(output_text+"\n")
        # myfile.close()
        print("writing successful")
        # cv2.imwrite("sand\\"+str(deg) + ".jpg", output_image)

    cv2.destroyAllWindows()
