import os
import cv2
import numpy as np
import math
import pandas as pd
import matplotlib.pyplot as plt

LOWER_THRESHOLD_VALUE = 150
UPPER_THRESHOLD_VALUE = 190

myconst = 0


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
    _, binary_image = cv2.threshold(gaussian_filtered, LOWER_THRESHOLD_VALUE, UPPER_THRESHOLD_VALUE, cv2.THRESH_BINARY)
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
            result_img[:, y:y + actual_dx] = np.zeros_like(strip)
        else:
            result_img[:, y:y + actual_dx] = strip


        toggle = not toggle

    return result_img

def find_points_of_border(image):
    border_points = []
    for y in range(image.shape[1] - 210):
        found = False
        for x in range(image.shape[0]):
            if image[x, y] and not found:
                border_points.append((x, y))
                found = True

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
    # cv2.line(img, (x1, y1), (x2, y2), (255, 0, 0), 2)

    img = toggle_image_strips(img)
    cv2.line(img, (2, 2), (2,myconst), (0, 255, 0), 2)
    cv2.line(img, (2, myconst), (img.shape[1]-2, myconst), (0, 0, 255), 2)

    # Show the image
    # cv2.imshow('Fitted Line', img)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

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

def calculate_potential_energy(
    filepath,
    pix2mm,
    cx_pix,
    cy_pix,
    rad=45,
    show_plot=False
):
    # Load and scale data
    df = pd.read_csv(filepath, sep=",")
    data = df[['x', 'y']].values * pix2mm

    # Centering and rotating 90° clockwise
    cx = cx_pix * pix2mm
    cy = cy_pix * pix2mm
    data = np.column_stack((data[:,1] - cy, -(data[:,0] - cx)))

    # Crop outside circle
    dist0 = np.sqrt(data[:,0]**2 + data[:,1]**2)
    data = data[dist0 <= rad]

    def find_circle_intersection(p, rad):
        a = 1 + p[0]**2
        b = 2 * p[0] * p[1]
        c = p[1]**2 - rad**2
        D = b**2 - 4*a*c
        if D < 0:
            return None
        x1 = (-b - np.sqrt(D)) / (2*a)
        x2 = (-b + np.sqrt(D)) / (2*a)
        return x1, x2

    # Find end A
    pA = np.polyfit(data[0:2, 0], data[0:2, 1], 1)
    Ax1, Ax2 = find_circle_intersection(pA, rad)
    Ax = Ax1
    Ay = np.polyval(pA, Ax)

    # Find end B
    pB = np.polyfit(data[-2:, 0], data[-2:, 1], 1)
    Bx1, Bx2 = find_circle_intersection(pB, rad)
    Bx = Bx2
    By = np.polyval(pB, Bx)

    # Add ends
    data = np.vstack(([Ax, Ay], data, [Bx, By]))

    # Integration
    N = len(data)
    stepSize = (Bx - Ax) / N
    sumRslt = []

    for i in range(N):
        xlo = Ax + i * stepSize
        xup = xlo + stepSize
        try:
            ylo_l = np.interp(xlo, data[:,0], data[:,1])
            yup_l = np.interp(xup, data[:,0], data[:,1])
        except:
            continue
        ylo_c = -np.sqrt(max(0, rad**2 - xlo**2))
        yup_c = -np.sqrt(max(0, rad**2 - xup**2))
        area = ((ylo_l - ylo_c) + (yup_l - yup_c)) * stepSize / 2
        h = ((ylo_l + ylo_c)/2 + (yup_l + yup_c)/2)/2 + rad
        energy = area * h
        sumRslt.append([xlo, ylo_l, xup, yup_l, area, h, energy])

    sumRslt = np.array(sumRslt)
    total_energy = np.sum(sumRslt[:, -1])

    # Add arc energy
    if By > 0:
        theta = 2.0 * np.arcsin(By / rad)
        area_arc = rad**2 / 2 * (theta - np.sin(theta))
        h_arc = rad
        energy_arc = area_arc * h_arc
        total_energy += energy_arc

    if show_plot:
        pass
    return total_energy, sumRslt.shape[0]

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


def draw_slice_from_chord_points(center, chord_points, total_energy):
    chord_points = chord_points[10:]
    cx, cy = center
    y_vals, x_vals = zip(*chord_points)
    y_vals = list(y_vals)
    x_vals = list(x_vals)

    for i in range(len(y_vals)):
        y_vals[i] = myconst - y_vals[i]
        x_vals[i] = np.int64(x_vals[i])

    # Calculate radius using first point
    x1, y1 = x_vals[-1], y_vals[-1]
    radius = np.sqrt((x1 - cx)**2 + (y1 - cy)**2)
    # print(f"Radius: {radius:.2f}")

    # Endpoints of chord
    start_point = (x_vals[0], y_vals[0])
    end_point = (x_vals[-1], y_vals[-1])
    # print('start:', start_point)
    # print('end:', end_point)

    # Compute angles from center to endpoints
    angle1 = np.arctan2(start_point[1] - cy, start_point[0] - cx)
    angle2 = np.arctan2(end_point[1] - cy, end_point[0] - cx)
    angles = np.unwrap([angle1, angle2])
    angle1, angle2 = angles

    # print("angle: ", np.rad2deg(angle1), np.rad2deg(angle2))
    # Normalize angles
    angle1, angle2 = np.unwrap([angle1, angle2])
    if angle2 < angle1:
        angle1, angle2 = angle2, angle1

    # if angle2 < angle1:
    #     angle2 += 2 * np.pi

    # Generate arc between angles
    theta = np.linspace(angle1, angle2, 1000)

    # print("angle: ", np.rad2deg(angle1), np.rad2deg(angle2))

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
    plt.title(f'Circular Slice Defined by Chord\nEstimated Energy {total_energy}')
    plt.legend()
    plt.grid(True)
    plt.show()


def detect_area(image, binary_image, file_name, center, radius):
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("No contours found!")
        return 0, 0, 0

    image_to_show = image.copy()
    final_image = np.zeros_like(binary_image)
    cv2.drawContours(final_image, [contours[0]], -1, 255, cv2.FILLED)

    border_points = find_points_of_border(final_image)
    strip_area_and_center = drawHeight_from_datum_line(final_image)
    straightline_distance = np.linalg.norm(np.array(border_points[0]) - np.array(border_points[-1]))
    original_distance = sum(np.linalg.norm(np.array(border_points[i]) - np.array(border_points[i - 1]))
                          for i in range(1, len(border_points)))

    m, c, img = fit_line_and_draw(border_points, final_image)

    # cv2.imshow("strip image..", img)
    # cv2.waitKey(0)

    # Get points
    points = (border_points[0], border_points[-1])

    for x_avg, y_avg in strip_area_and_center:
        cv2.line(img, (int(y_avg), int(x_avg)), (int(y_avg), myconst), (255, 0, 0), 2)

    cv2.putText(img, f"({center[0]}, {myconst - center[1]})", (center[0] - 20, center[1] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.circle(img, center, 5, (0, 0, 255), -1)

    cv2.putText(img, "X", (img.shape[1] - 20, myconst - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.putText(img, "y", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    mask = (img != [0, 0, 0]).any(axis=-1)
    image_to_show[mask] = img[mask]

    if points:
        (x1, y1), (x2, y2) = points

        x1, y1 = int(round(x1)), int(round(y1))
        x2, y2 = int(round(x2)), int(round(y2))

        # Remember OpenCV expects (x, y) = (col, row)
        cv2.putText(img, f"({y1}, {myconst - x1})", (y1 - 25, x1 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        cv2.circle(img, (y1, x1), 4, (0, 0, 255), -1)

        cv2.putText(img, f"({y2}, {myconst - x2})", (y2 + 10, x2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        cv2.circle(img, (y2, x2), 4, (0, 0, 255), -1)

    cv2.circle(img, center, radius, (0, 0, 255), 2)

    cv2.line(img, (center[0]-radius, center[1]), (center[0]+radius, center[1]), (0, 0, 255), 1)
    cv2.putText(img, f"({center[0]-radius}, {myconst - center[1]})", (center[0] - 20 - radius, center[1] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    cv2.putText(img, f"({center[0]+radius}, {myconst - center[1]})", (center[0] - 20 + radius, center[1] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


    cv2.imshow("final image", img)
    cv2.waitKey(0)

    cv2.imshow("blended image", image_to_show)
    cv2.waitKey(0)

    with open(os.path.basename(file_name)+"border_points.csv", "w") as output_file:
        output_string = "x,y\n"
        for x, y in border_points:
            output_string += f"{y},{myconst-x}\n"
        output_file.write(output_string)
        output_file.close()
        print("border_points.csv has been saved!")

    total_energy, no_of_strips = calculate_potential_energy(os.path.basename(file_name)+'border_points.csv', 0.261, center[1], myconst-center[0])

    draw_slice_from_chord_points((center[0], myconst-center[1]), border_points, total_energy)

    return total_energy, straightline_distance, original_distance, m, c


def filter_gray_range(gray_img, lower=150, upper=190, display=False):
    if len(gray_img.shape) != 2:
        raise ValueError("Input must be a grayscale image (2D array).")

    # Create mask and filter
    mask = cv2.inRange(gray_img, lower, upper)
    filtered_img = cv2.bitwise_and(gray_img, gray_img, mask=mask)

    if display:
        cv2.imshow(f"Filtered [{lower}-{upper}]", filtered_img)
        cv2.waitKey(0)

    return filtered_img

def segment_and_block_average(
    image: np.ndarray,
    sp: int = 10,
    sr: int = 20,
    block_size: int = 2
) -> np.ndarray:
    # Validate inputs
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("Input must be an HxWx3 or HxWx4 image array.")

    # Mean-shift segmentation (smoothing+segmentation)
    segmented = cv2.pyrMeanShiftFiltering(image, sp, sr)

    # Prepare output array
    h, w, c = segmented.shape
    out = segmented.copy()

    # Block-wise averaging: replace each block_size x block_size region with its mean color
    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            block = segmented[y: y + block_size, x: x + block_size]
            # Compute mean over all channels
            mean_color = block.reshape(-1, c).mean(axis=0).astype(np.uint8)
            out[y: y + block_size, x: x + block_size] = mean_color

    return out


def process(image_path):
    image = cv2.imread(image_path)
    # cv2.imshow('main image', image)
    # cv2.waitKey(0)
    sharp_image = image.copy()
    # cv2.imshow('sharp image', sharp_image)
    # cv2.waitKey(0)
    segmented_image = segment_and_block_average(image)
    # cv2.imshow('segmented image', segmented_image)
    # cv2.waitKey(0)
    # image = image[:, 10:].copy()
    global myconst

    gray_image = cv2.cvtColor(sharp_image, cv2.COLOR_BGR2GRAY)
    center, radius = find_circle_center(gray_image)

    # radius tweak starts

    radius -= 0# tweak radius here

    cv2.putText(sharp_image, f"({center[0]}, {myconst - center[1]})", (center[0] - 20, center[1] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.circle(sharp_image, center, 5, (0, 0, 255), -1)
    cv2.circle(sharp_image, center, radius, (0, 0, 255), 2)

    cv2.imshow("radius tweak", sharp_image)
    cv2.waitKey(0)

    #radius tweak ends

    myconst = find_x_axis(image, center, radius-5) #position of x axis

    cv2.putText(image, f"({center[0]}, {myconst-center[1]})", (center[0] - 20, center[1] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.circle(image, center, 5, (0, 0, 255), -1)
    # cv2.circle(image, center, radius, (0, 0, 255), 2)
    # cv2.circle(image, center, radius+30, (0, 255, 0), 2)

    main_gray_image = cv2.cvtColor(segmented_image, cv2.COLOR_BGR2GRAY)
    main_gray_image = filter_gray_range(main_gray_image, 20, 70)
    # cv2.imshow("", main_gray_image)
    # cv2.waitKey(0)

    main_image = np.zeros_like(main_gray_image)
    for x, y in points_in_circle(center, radius+30):
        if 0 <= x < main_image.shape[1] and 0 <= y < main_image.shape[0]:
            main_image[y, x] = main_gray_image[y, x]

    main_gray_image = main_image.copy()

    _, main_gray_image = cv2.threshold(main_gray_image, 25, 255, cv2.THRESH_BINARY)
    # cv2.imshow("main_gray_image", main_gray_image)
    # cv2.waitKey(0)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            if main_gray_image[i, j] == 255:
                image[i, j] = (0, 0, 255)

    cv2.imshow("image", image)
    cv2.waitKey(0)

    if center is None:
        print(f"No circle detected in {image_path}")
        return 0, 0, 0

    radius -= 5
    binary_image = np.zeros_like(gray_image)
    for x, y in points_in_circle(center, radius):
        if 0 <= x < binary_image.shape[1] and 0 <= y < binary_image.shape[0]:
            binary_image[y, x] = gray_image[y, x]

    # cv2.imshow("Gray Region of interest", binary_image)
    # cv2.waitKey(0)

    binary_image = filter_gray_range(binary_image, LOWER_THRESHOLD_VALUE, UPPER_THRESHOLD_VALUE)
    binary_image = binary_converter(binary_image)
    # cv2.imshow("Binary Region of interest", binary_image)
    # cv2.waitKey(0)

    return detect_area(image, binary_image, image_path, center, radius)


# Main Execution
if __name__ == "__main__":
    file_name = r"C:\Users\eleus\Downloads\reprogramformotorrotation (7)\image_10_degree_rotation.jpg"

    pix2mili = 90.0/345

    total_energy, straightline_distance, original_distance, m, c = process(file_name)
    m = abs(math.atan(m) * 180.0 / math.pi)

    output_text = f"""
        A*h(mm^3): {total_energy}, 
        Straight-line distance(mm): {straightline_distance * pix2mili}, 
        original Distance(mm): {original_distance * pix2mili},
        angle of Repose: {m}
    """
    print(output_text)


    cv2.destroyAllWindows()
