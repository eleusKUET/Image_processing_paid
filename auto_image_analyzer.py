import math
import os
import re
from collections import deque
from math import sqrt, asin

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

LOWER_THRESHOLD_VALUE = 90
UPPER_THRESHOLD_VALUE = 120

GRAD_THRESHOLD = 0
SHOW_IN_PIXEL = False

myconst = 0


def find_circle_center(image):
    circles = cv2.HoughCircles(image, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
                               param1=50, param2=30, minRadius=100, maxRadius=300)
    if circles is not None:
        circles = np.uint16(np.around(circles))
        return (circles[0][0][0], circles[0][0][1]), circles[0][0][2]
    return None, None


def binary_converter(gray_image):
    median_filtered = cv2.medianBlur(gray_image, 3)
    gaussian_filtered = cv2.GaussianBlur(median_filtered, (3, 3), 0)
    _, binary_image = cv2.threshold(gray_image, LOWER_THRESHOLD_VALUE, 255, cv2.THRESH_BINARY)
    return binary_image


def points_in_circle(center, radius):
    cx, cy = np.int64(center)
    r_squared = np.int64(radius) ** 2
    return [(x, y) for x in range(cx - radius, cx + radius + 1)
            for y in range(cy - radius, cy + radius + 1) if (x - cx) ** 2 + (y - cy) ** 2 <= r_squared]


def toggle_image_strips(img: np.ndarray, dx=5):
    result_img = np.zeros_like(img)
    toggle = False
    for y in range(0, img.shape[1], dx):
        actual_dx = min(dx, img.shape[1] - y)
        if actual_dx <= 0:
            continue

        strip = img[:, y:y + actual_dx]
        white_pixel = np.sum(strip > 0)

        if white_pixel and toggle:
            region = img[:, y:y + actual_dx]
            region[region != 0] = 127
            result_img[:, y:y + actual_dx] = region
        else:
            result_img[:, y:y + actual_dx] = strip

        toggle = not toggle

    return result_img


def find_points_of_border(image, colored_image):
    # #cv2.imshow("border points", colored_image)
    # #cv2.waitKey(0)
    # cv2.destroyAllWindows()

    height, width = image.shape
    border_points = []

    # Loop through columns (y) and then rows (x) to find topmost white pixels
    for y in range(width - 150):  # Optional: explain why 178 is used
        found = False
        for x in range(height):
            if image[x, y]:  # White in BGR
                border_points.append((x, y))
                break

    # Modify the list based on a condition (red break)
    no_of_points = len(border_points)
    modified_border_points = border_points[:no_of_points // 2]

    for (x, y) in border_points[no_of_points // 2:]:
        b, g, r = colored_image[x, y]
        if (b, g, r) == (0, 0, 255):  # Red in BGR
            break
        modified_border_points.append((x, y))

    return modified_border_points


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

    # Define two points to draw the fitted line
    x1, y1 = 0, int(c)  # Left edge of image
    x2, y2 = shape[1], int(m * shape[1] + c)  # Right edge of image

    # Draw the line
    # cv2.line(img, (x1, y1), (x2, y2), (255, 0, 0), 2)

    img = toggle_image_strips(img)
    cv2.line(img, (2, 2), (2, myconst), (0, 255, 0), 2)
    cv2.line(img, (2, myconst), (img.shape[1] - 2, myconst), (0, 0, 255), 2)

    return np.float64(m), np.float64(c), img


def drawHeight_from_datum_line(image, dx=5):
    strip_area_and_center = []
    for y in range(0, image.shape[1], dx):
        actual_dx = min(dx, image.shape[1] - y)
        if actual_dx <= 0:
            continue

        strip = image[:, y:y + actual_dx]
        white_pixel = np.sum(strip > 0)

        if white_pixel:
            coords = np.where(strip > 0)
            x_avg = np.mean(coords[0])
            y_avg = np.mean(coords[1]) + y
        else:
            x_avg, y_avg = 0, 0

        if white_pixel:
            strip_area_and_center.append((x_avg, y_avg))

    return strip_area_and_center


def fit_line_and_find_circle_intersections(data, center, radius):
    cx, cy = center

    # Fit a line: y = m*x + b
    x = data[:, 0]
    y = data[:, 1]
    m, b = np.polyfit(x, y, 1)

    # Substitute into circle equation: (x - cx)^2 + (y - cy)^2 = r^2
    # So: (x - cx)^2 + (m*x + b - cy)^2 = r^2
    A = 1 + m ** 2
    B = 2 * (m * (b - cy) - cx)
    C = cx ** 2 + (b - cy) ** 2 - radius ** 2

    discriminant = B ** 2 - 4 * A * C

    if discriminant < 0:
        return []  # No real intersection
    elif np.isclose(discriminant, 0):
        x_int = -B / (2 * A)
        y_int = m * x_int + b
        return [(x_int, y_int)]
    else:
        sqrt_disc = np.sqrt(discriminant)
        x1 = (-B + sqrt_disc) / (2 * A)
        x2 = (-B - sqrt_disc) / (2 * A)
        y1 = m * x1 + b
        y2 = m * x2 + b
        return [(x1, y1), (x2, y2)]


def calculate_energy_v2(image, pix2mm):
    # #cv2.imshow("eleus", image)
    # #cv2.waitKey(0)
    tangent = myconst * pix2mm
    energy = 0.0
    for i in range(image.shape[0]):
        no_of_pixels = 0
        sum_of_x = 0
        sum_of_y = 0
        for j in range(image.shape[1]):
            if image[i, j] > 0:
                no_of_pixels += 1
                sum_of_x += j
                sum_of_y += i
        if not no_of_pixels:
            continue
        avg_x = sum_of_x * pix2mm / no_of_pixels
        avg_y = sum_of_y * pix2mm / no_of_pixels
        temp_energy = no_of_pixels * pix2mm * pix2mm * abs(avg_y - tangent)
        energy += temp_energy

    # print(f"energy found:", energy)
    return energy


def calculate_potential_energy(filepath, pix2mm, center, rad=45, display=False):
    cx, cy = center[0] * pix2mm, center[1] * pix2mm
    # print(filepath)
    # Load data
    df = pd.read_csv(filepath, sep=",")
    data = df[['x', 'y']].astype(np.float64).values * pix2mm

    # Rotate 90 degrees clockwise and shift
    data = data[:, :] - np.array((cx, cy))

    if display:
        plt.figure()
        plt.plot(data[:, 0], data[:, 1], 'b.')
        plt.gca().set_aspect('equal', adjustable='box')
        plt.title("Original")
        plt.axis('off')

    # Plot red circle
    theta = np.linspace(0, 2 * np.pi, 100)
    if display:
        plt.plot(rad * np.cos(theta), rad * np.sin(theta), 'r.')

    # Filter data inside the circle
    dist0 = np.sqrt(data[:, 0] ** 2 + data[:, 1] ** 2)
    data = data[dist0 <= rad]

    points = fit_line_and_find_circle_intersections(data, (0.0, 0.0), rad)

    data = np.vstack((points[0], data))
    data = np.vstack((data, points[-1]))

    if display:
        # Plot filtered data
        plt.plot(data[:, 0], data[:, 1], 'g.')
        plt.plot([-rad, rad], [-rad, -rad], 'k-')

    # Use first and last points as A and B
    Ax, Ay = data[0]
    Bx, By = data[-1]

    if display:
        plt.plot(Ax, Ay, 'ko')
        plt.plot(Bx, By, 'ko')

    # Integration over profile
    N = len(data)
    if N < 2:
        raise ValueError("Insufficient points inside the circle for integration.")

    stepSize = (Bx - Ax) / N
    sumRslt = []

    f_interp = interp1d(data[:, 0], data[:, 1], kind='linear', fill_value="extrapolate")

    total_area = np.float64(0.0)

    for i in range(N):
        xlo = Ax + i * stepSize
        xup = xlo + stepSize

        # Safety check: avoid sqrt of negative
        try:
            ylo_c = -sqrt(max(0, rad ** 2 - xlo ** 2))
            yup_c = -sqrt(max(0, rad ** 2 - xup ** 2))
        except ValueError:
            continue  # skip invalid range

        ylo_l = float(f_interp(xlo))
        yup_l = float(f_interp(xup))

        area = ((ylo_l - ylo_c) + (yup_l - yup_c)) * stepSize / 2
        h = ((ylo_l + ylo_c) / 2 + (yup_l + yup_c) / 2) / 2 + rad
        energy = area * h

        # print("area:", area)
        # print("h:", h)
        # print("energy:", energy)
        # print("factor:", energy / area)

        if not any(map(np.isnan, [xlo, xup, ylo_l, yup_l, area, h, energy])):
            sumRslt.append([xlo, ylo_l, xup, yup_l, area, h, energy])

            if display:
                # Plotting lines
                plt.plot([xlo, xlo], [ylo_c, ylo_l], 'k-')
                plt.plot([xup, xup], [yup_c, yup_l], 'k-')

    sumRslt = np.array(sumRslt)
    total_energy = np.sum(sumRslt[:, -1]) if len(sumRslt) > 0 else 0.0

    # Add arc-chord segment energy between A and B
    chord_len = np.linalg.norm([Bx - Ax, By - Ay])
    angle = 2 * asin(chord_len / (2 * rad)) if chord_len < 2 * rad else np.pi
    area_arc = 0.5 * rad ** 2 * (angle - np.sin(angle))  # segment area
    h_arc = rad  # assume height at centroid of segment
    energy_arc = area_arc * h_arc

    if not np.isnan(energy_arc):
        total_energy += energy_arc
        total_area += area + area_arc

    if display:
        # #plt.show()
        pass
    return total_energy


def find_x_axis(image, center, radius):
    img = image.copy()
    cv2.circle(img, center, radius, (0, 0, 255), 2)

    ans_x = -1
    max_dist = -1

    # Create a mask of red pixels
    red_mask = np.all(img == [0, 0, 255], axis=2)

    for x in range(img.shape[1]):
        y_indices = np.where(red_mask[:, x])[0]
        if y_indices.size > 0:
            dist = y_indices[-1] - y_indices[0]
            if dist > max_dist:
                max_dist = dist
                ans_x = y_indices[-1]

    return ans_x


def draw_slice_from_chord_points(center, chord_points, total_energy, radius):
    cx, cy = center
    y_vals, x_vals = zip(*chord_points)
    y_vals = list(y_vals)
    x_vals = list(x_vals)

    for i in range(len(y_vals)):
        y_vals[i] = myconst - y_vals[i]
        x_vals[i] = np.int64(x_vals[i])

    # Calculate radius using first point
    x1, y1 = x_vals[-1], y_vals[-1]
    # radius = np.sqrt((x1 - cx) ** 2 + (y1 - cy) ** 2)

    # tmp_x = []
    # tmp_y = []
    # for i in range(len(x_vals)):
    #     x1, y1 = x_vals[i], y_vals[i]
    #     tmp_radius = np.sqrt((x1 - cx) ** 2 + (y1 - cy) ** 2)
    #     if tmp_radius <= radius:
    #         tmp_y.append(y1)
    #         tmp_x.append(x1)
    # x_vals = tmp_x
    # y_vals = tmp_y

    # Endpoints of chord
    start_point = (x_vals[0], y_vals[0])
    end_point = (x_vals[-1], y_vals[-1])

    # Compute angles from center to endpoints
    angle1 = np.arctan2(start_point[1] - cy, start_point[0] - cx)
    angle2 = np.arctan2(end_point[1] - cy, end_point[0] - cx)
    angles = np.unwrap([angle1, angle2])
    angle1, angle2 = angles

    # Normalize angles
    angle1, angle2 = np.unwrap([angle1, angle2])
    if angle2 < angle1:
        angle1, angle2 = angle2, angle1

    # Generate arc between angles
    theta = np.linspace(angle1, angle2, 100)

    arc_x = cx + radius * np.cos(theta)
    arc_y = cy + radius * np.sin(theta)

    # Construct segment polygon (chord + arc back to chord start)
    slice_x = x_vals + arc_x[::-1].tolist()
    slice_y = y_vals + arc_y[::-1].tolist()

    # Plotting
    plt.figure(figsize=(6, 6))
    # plt.plot(x_vals, y_vals, 'r.-', label='Chord (multi-point)')
    plt.fill(slice_x, slice_y, color='blue', alpha=0.5, label='Circular Slice')
    plt.plot(cx, cy, 'ko', label='Center')
    plt.axis('equal')
    plt.title(f'Circular Slice Defined by Chord\nEnergy {total_energy}\n')
    plt.legend()
    plt.grid(True)
    # plt.show()


def get_continuous_edges_opencv(image, min_area=300):
    global GRAD_THRESHOLD
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # #cv2.imshow('before applying gaussian blur', gray)
    # #cv2.waitKey(0)

    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(gray, (5, 5), sigmaX=1.0)

    # #cv2.imshow('after applying gaussian blur', blurred)
    # #cv2.waitKey(0)

    # Compute Sobel gradients
    sobel_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)

    # #cv2.imshow('after applying sobel x', sobel_x)
    # #cv2.waitKey(0)

    sobel_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)

    # #cv2.imshow('after applying sobel y', sobel_y)
    # #cv2.waitKey(0)

    gradient_magnitude = cv2.convertScaleAbs(np.hypot(sobel_x, sobel_y))

    # #cv2.imshow('combined gradient using sobel x and sobel y', gradient_magnitude)
    # #cv2.waitKey(0)

    # Threshold to create binary image
    _, binary = cv2.threshold(gradient_magnitude, GRAD_THRESHOLD, 255, cv2.THRESH_BINARY)

    # #cv2.imshow('after binary thresholding', binary)
    # #cv2.waitKey(0)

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

    # #cv2.imshow("mask", mask)
    # #cv2.waitKey(0)

    return mask


def flood_fill_binary(image, filled_image, start_point, fill_value=0):
    image = image.copy()
    filled_image = filled_image.copy()

    height, width = filled_image.shape
    x, y = start_point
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


def filter_gray_range(gray_img, lower=150, upper=190, display=False):
    if len(gray_img.shape) != 2:
        raise ValueError("Input must be a grayscale image (2D array).")

    # Create mask and filter
    mask = cv2.inRange(gray_img, lower, upper)
    filtered_img = cv2.bitwise_and(gray_img, gray_img, mask=mask)

    if display:
        # cv2.imshow(f"Filtered [{lower}-{upper}]", filtered_img)
        # cv2.waitKey(0)
        pass

    return filtered_img


def detect_area(image, final_image, file_name, center, radius):
    image_to_show = image.copy()
    pix2mili = 45 / radius

    border_final_image = cv2.cvtColor(final_image, cv2.COLOR_GRAY2BGR)
    cv2.circle(border_final_image, center, radius, (0, 0, 255), 2)

    border_points = find_points_of_border(final_image, border_final_image)

    energy_found = calculate_energy_v2(final_image, 45 / radius)

    strip_area_and_center = drawHeight_from_datum_line(final_image)
    straightline_distance = np.linalg.norm(np.array(border_points[0]) - np.array(border_points[-1]))
    original_distance = sum(np.linalg.norm(np.array(border_points[i]) - np.array(border_points[i - 1]))
                            for i in range(1, len(border_points)))

    m, c, img = fit_line_and_draw(border_points, final_image)

    # Get points
    points = (border_points[0], border_points[-1])

    for x_avg, y_avg in strip_area_and_center:
        cv2.line(img, (int(y_avg), int(x_avg)), (int(y_avg), myconst), (255, 0, 0), 2)

    if SHOW_IN_PIXEL:
        cv2.putText(img, f"({center[0]}, {myconst - center[1]})", (center[0] - 20, center[1] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    else:
        cv2.putText(img, f"({center[0] * pix2mili:.2f}, {(myconst - center[1]) * pix2mili:.2f})",
                    (center[0] - 20, center[1] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    cv2.circle(img, center, 5, (0, 0, 255), -1)

    cv2.putText(img, "X", (img.shape[1] - 20, myconst - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.putText(img, "y", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    mask = (img != [0, 0, 0]).any(axis=-1)
    image_to_show[mask] = img[mask]

    if points:
        (x1, y1), (x2, y2) = points

        x1, y1 = int(round(x1)), int(round(y1))
        x2, y2 = int(round(x2)), int(round(y2))

        # # # Remember OpenCV expects (x, y) = (col, row)
        # if SHOW_IN_PIXEL:
        #     cv2.putText(img, f"({y1}, {myconst - x1})", (y1 - 25, x1 - 25),
        #                 cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        # else:
        #     cv2.putText(img, f"({y1 * pix2mili:.2f}, {(myconst - x1) * pix2mili:.2f})", (y1 - 25, x1 - 25),
        #                 cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        #
        # cv2.circle(img, (y1, x1), 4, (0, 0, 255), -1)
        #
        # if SHOW_IN_PIXEL:
        #     cv2.putText(img, f"({y2}, {myconst - x2})", (y2 + 10, x2 - 10),
        #                 cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        # else:
        #     cv2.putText(img, f"({y2 * pix2mili:.2f}, {(myconst - x2) * pix2mili:.2f})", (y2 + 10, x2 - 10),
        #                 cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        #
        # cv2.circle(img, (y2, x2), 4, (0, 0, 255), -1)

    cv2.circle(img, center, radius, (0, 0, 255), 2)

    cv2.line(img, (center[0] - radius, center[1]), (center[0] + radius, center[1]), (0, 0, 255), 1)
    if SHOW_IN_PIXEL:
        cv2.putText(img, f"({center[0] - radius}, {myconst - center[1]})",
                    (center[0] - 10 - radius, center[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.putText(img, f"({center[0] + radius}, {myconst - center[1]})",
                    (center[0] - 10 + radius, center[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    else:
        cv2.putText(img, f"({(center[0] - radius) * pix2mili:.2f}, {(myconst - center[1]) * pix2mili:.2f})",
                    (center[0] - 10 - radius, center[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.putText(img, f"({(center[0] + radius) * pix2mili:.2f}, {(myconst - center[1]) * pix2mili:.2f})",
                    (center[0] - 10 + radius, center[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # cv2.imshow("Final Visualization", img)
    # cv2.waitKey(0)

    cv2.imwrite(f"output_{GRAD_THRESHOLD}/" + os.path.basename(file_name) + "_output.jpg", img)

    # cv2.imshow("Main image with strip visualization", image_to_show)
    # cv2.waitKey(0)

    # with open(os.path.basename(file_name) + "border_points.csv", "w") as output_file:
    #     output_string = "x,y\n"
    #     for x, y in border_points:
    #         output_string += f"{y},{myconst - x}\n"
    #     output_file.write(output_string)
    #     output_file.close()
    #     print("border_points.csv has been saved!")

    # total_energy = calculate_potential_energy(os.path.basename(file_name) + 'border_points.csv',
    #                                           45 / radius, (center[0], myconst - center[1]))
    total_energy = energy_found

    draw_slice_from_chord_points((center[0], myconst - center[1]), border_points, total_energy, radius)

    return total_energy, straightline_distance, original_distance, m, c


def guess_radius(image, center):
    total_radius = []
    for j in range(image.shape[1]):
        for i in range(image.shape[0]):
            if image[i, j] == 255:
                total_radius.append(np.linalg.norm(np.array(center) - np.array((i, j))))
    total_radius = sorted(total_radius, reverse=True)

    return np.sum(total_radius[:2000]) / 2000


def detect_drum_border(image, center):
    image = image.copy()
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cropped_image = np.zeros_like(gray_image)
    for x, y in points_in_circle(center, 210):
        if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
            cropped_image[y, x] = gray_image[y, x]

    gray_image = cropped_image

    gray_image = filter_gray_range(gray_image, 0, 50)
    _, gray_image = cv2.threshold(gray_image, 5, 255, cv2.THRESH_BINARY)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            if gray_image[i, j] == 255:
                image[i, j] = (0, 0, 255)
    return image


def distortion_correction(image, estimated_center, radius, black_color_lt=45):
    def transform_vector(dx, dy, scale=1.0, angle_deg=0.0):
        dx *= scale
        dy *= scale
        angle_rad = math.radians(angle_deg)
        new_dx = dx * math.cos(angle_rad) - dy * math.sin(angle_rad)
        new_dy = dx * math.sin(angle_rad) + dy * math.cos(angle_rad)
        return new_dx, new_dy

    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape
    cc, cr = estimated_center  # (x, y)

    gray_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.circle(gray_img, estimated_center, 5, 255, -1)
    # cv2.imshow("with estimated center", gray_img)
    # cv2.waitKey(0)

    # Threshold to detect "black"
    _, mask = cv2.threshold(gray, black_color_lt, 255, cv2.THRESH_BINARY)

    src_pts = []
    R = 0
    for ang in range(0, 360, 10):
        for d in range(1, max(h, w)):
            dx, dy = transform_vector(1, 0, d, ang)
            ptx, pty = int(cc + dx), int(cr + dy)

            # skip if out of bounds
            if ptx < 0 or ptx >= w or pty < 0 or pty >= h:
                break

            if mask[pty, ptx] == 0:
                src_pts.append([ptx, pty])
                R += d
                break

    if not src_pts:
        # raise ValueError("No boundary points found!")
        return image, radius, False
    src_pts = np.float32(src_pts)
    R //= len(src_pts)

    dst_pts = []
    for ang in range(0, 360, 10):
        dx, dy = transform_vector(1, 0, R, ang)
        ptx, pty = int(cc + dx), int(cr + dy)
        dst_pts.append([ptx, pty])

    dst_pts = np.float32(dst_pts)
    try:
        # Use homography (can take more than 4 points)
        M, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC)

        corrected = cv2.warpPerspective(image, M, (w, h))

        # Debug visualization
        debug_img = image.copy()
        for pt in src_pts:
            cv2.circle(debug_img, tuple(np.int32(pt)), 5, (0, 0, 255), -1)

        # cv2.imshow("Source points", debug_img)
        # cv2.waitKey(0)

        result = corrected.copy()
        for pt in dst_pts:
            cv2.circle(result, tuple(np.int32(pt)), 5, (0, 255, 0), -1)

        # cv2.imshow("Corrected with circular points", result)
        # cv2.waitKey(0)

        return corrected, int(R), True
    except:
        return image, radius, False


def filter_range(img, lower=np.array([30, 90, 150]), upper=np.array([130, 150, 220]), display=False):
    # Create mask and filter
    mask = cv2.inRange(img, lower, upper)
    filtered_img = cv2.bitwise_and(img, img, mask=mask)

    if display:
        # cv2.imshow(f"Filtered [{lower}-{upper}]", filtered_img)
        # cv2.waitKey(0)
        pass

    return filtered_img


def find_roi(image, center, radius):
    black_image = np.zeros_like(image)
    for x, y in points_in_circle(center, radius):
        if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
            black_image[y, x] = image[y, x]
    return black_image


def get_border_mark(image, center, radius):
    border = filter_range(find_roi(image, center, radius))
    border = cv2.cvtColor(border, cv2.COLOR_BGR2GRAY)

    contours, _ = cv2.findContours(border, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("No contours found!")
        return 0, 0, 0

    max_contour = max(contours, key=cv2.contourArea)
    final_image = np.zeros_like(border)
    cv2.drawContours(final_image, [max_contour], -1, 255, cv2.FILLED)

    sum_x = np.int64(0)
    sum_y = np.int64(0)
    point_count = 0

    for x in range(image.shape[1]):
        for y in range(image.shape[0]):
            if final_image[y, x] == 255:
                sum_x += x
                sum_y += y
                point_count += 1
    x, y = (np.int64(sum_x / point_count), np.int64(sum_y / point_count))

    cv2.circle(image, (x, y), 15, (0, 0, 255), -1)

    return (x, y), image


def fill_empty_region(image, roi):
    # #cv2.imshow('before', roi)
    for j in range(roi.shape[1]):
        found = False
        for i in range(roi.shape[0]):
            if not found and roi[i, j] == 255:
                found = True
            if found:
                roi[i, j] = 255
            if found and (image[i, j] == [0, 0, 255]).all():
                break

    # #cv2.imshow('after', roi)
    return roi


def process(image_path):
    image = cv2.imread(image_path)
    fresh_image = image.copy()
    original_image = image.copy()

    global myconst

    smooth_edges = get_continuous_edges_opencv(image)
    center, radius = find_circle_center(smooth_edges)
    center = (325, 215)

    distortion_corrected_image, _radius, is_corrected = distortion_correction(image, center, radius, black_color_lt=36)
    # distortion_corrected_image = image.copy()
    # #cv2.imshow("distortion corrected image: ", distortion_corrected_image)
    # #cv2.waitKey(0)

    gray_image = cv2.cvtColor(distortion_corrected_image, cv2.COLOR_BGR2GRAY)

    # #cv2.imshow('before applying flood fill', gray_image)
    # #cv2.waitKey(0)

    gray_image = flood_fill_binary(smooth_edges, gray_image, center, 0)

    # #cv2.imshow('after applying flood fill', gray_image)
    # #cv2.waitKey(0)

    if center is None:
        print(f"No circle detected in {image_path}")
        return 0, 0, 0

    binary_image = np.zeros_like(gray_image)
    for x, y in points_in_circle(center, 200):
        if 0 <= x < binary_image.shape[1] and 0 <= y < binary_image.shape[0]:
            binary_image[y, x] = gray_image[y, x]

    binary_image = filter_gray_range(binary_image, LOWER_THRESHOLD_VALUE, UPPER_THRESHOLD_VALUE)
    binary_image = binary_converter(binary_image)

    # #cv2.imshow("binary_image", binary_image)

    ret, thresh_img = cv2.threshold(binary_image, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    # #cv2.imshow('before morphological processing', cv2.threshold(thresh_img, 0, 255, cv2.THRESH_BINARY_INV)[1])
    # #cv2.waitKey(0)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (6, 4))
    morph_img = cv2.morphologyEx(thresh_img, cv2.MORPH_CLOSE, kernel)
    ret, morph_img = cv2.threshold(morph_img, 0, 255, cv2.THRESH_BINARY_INV)

    # #cv2.imshow('after morphological processing', morph_img)
    # #cv2.waitKey(0)

    contours, _ = cv2.findContours(morph_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("No contours found!")
        return 0, 0, 0

    max_contour = max(contours, key=cv2.contourArea)
    final_image = np.zeros_like(binary_image)
    cv2.drawContours(final_image, [max_contour], -1, 255, cv2.FILLED)

    # #cv2.imshow('before morphological processing 2', final_image)
    # #cv2.waitKey(0)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10))
    final_image = cv2.morphologyEx(final_image, cv2.MORPH_CLOSE, kernel)

    # #cv2.imshow('after morphological processing 2', final_image)
    # #cv2.waitKey(0)

    # #cv2.imshow("final_image", final_image)

    drum_image = detect_drum_border(image, center)
    # _, drum_image = get_border_mark(drum_image, center, 200)
    final_image = fill_empty_region(drum_image, final_image)

    if not is_corrected:
        radius = int(guess_radius(final_image, (center[1], center[0])))
    else:
        radius = _radius
    myconst = find_x_axis(fresh_image, center, radius)  # position of x-axis

    # cv2.putText(drum_image, f"({center[0]}, {myconst - center[1]})", (center[0] - 20, center[1] - 20),
    #             cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    # cv2.circle(drum_image, center, 5, (0, 0, 255), -1)

    cv2.circle(distortion_corrected_image, center, radius, (0, 0, 255), 2)
    cv2.circle(distortion_corrected_image, center, radius + 30, (0, 0, 255), 2)

    cv2.circle(original_image, center, radius + 5, (0, 0, 255), 2)
    cv2.circle(original_image, center, radius + 35, (0, 0, 255), 2)

    # cv2.imshow("distorted image:", original_image)
    # cv2.waitKey(0)

    # cv2.imshow("Detected_drum_border", distortion_corrected_image)
    # cv2.waitKey(0)
    drum_image = distortion_corrected_image.copy()

    for i in range(drum_image.shape[0]):
        for j in range(drum_image.shape[1]):
            if (drum_image[i, j] == [0, 0, 255]).all():
                final_image[i, j] = 0
    contours, _ = cv2.findContours(final_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("No contours found!")
        return 0, 0, 0

    max_contour = max(contours, key=cv2.contourArea)
    final_image = np.zeros_like(final_image)
    cv2.drawContours(final_image, [max_contour], -1, 255, cv2.FILLED)

    total_area = np.sum(final_image == 255)

    return detect_area(drum_image, final_image, image_path, center, radius), radius, total_area


def get_image_file_pairs(folder_path):
    pattern = re.compile(r"image_(\d+(?:\.\d+)?)s\.jpg$")
    file_pairs = []

    for file_name in os.listdir(folder_path):
        match = pattern.match(file_name)
        if match:
            decimal_value = float(match.group(1))
            abs_path = os.path.join(folder_path, file_name)
            file_pairs.append((decimal_value, abs_path))

    file_pairs.sort(key=lambda x: x[0])
    return file_pairs


# Main Execution
if __name__ == "__main__":
    GRAD_THRESHOLD = 40
    LOWER_THRESHOLD_VALUE = 100
    UPPER_THRESHOLD_VALUE = 200
    SHOW_IN_PIXEL = False

    folder_path = r"C:\Users\eleus\Downloads\Goldart-1-401(1)\Goldart-1-401"

    infos = "time(s),Area,A*h(mm^3),Straight-line distance(mm),original Distance(mm),angle of Repose\n"

    os.makedirs(f"output_{GRAD_THRESHOLD}", exist_ok=True)

    list_of_files = get_image_file_pairs(folder_path)

    for time_value, file_path in list_of_files:
        try:
            (total_energy, straightline_distance, original_distance, m, c), radius, total_area = process(file_path)
            m = abs(math.atan(m) * 180.0 / math.pi)

            pix2mili = 45 / radius
            total_area *= pix2mili * pix2mili
            straightline_distance *= pix2mili
            original_distance *= pix2mili

            print(f"file : {time_value}")

            output_text = f"""
                Area: {total_area}
                A*h(mm^3): {total_energy}, 
                Straight-line distance(mm): {straightline_distance}, 
                original Distance(mm): {original_distance},
                angle of Repose: {m}
            """
            print(output_text)
            infos += f"{time_value},{total_area},{total_energy},{straightline_distance},{original_distance},{m}\n"

        except Exception as e:
            print(e)
            print("Can not process", time_value, " image!")
            infos += " , , , , , \n"

    with open('tmp.csv', 'w') as file:
        file.write(infos)

    df = pd.read_csv("tmp.csv", sep=',')
    df.to_excel(f"processed_image_info_{GRAD_THRESHOLD}.xlsx")
    print(f"processed_image_info_{GRAD_THRESHOLD}.xlsx has been saved!")

    # cv2.destroyAllWindows()
