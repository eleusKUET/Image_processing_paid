import math
import os

import cv2
import numpy as np
import pandas as pd


def find_circle_center(image):
    circles = cv2.HoughCircles(image, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
                               param1=50, param2=30, minRadius=100, maxRadius=300)
    if circles is not None:
        circles = np.uint16(np.around(circles))
        return (circles[0][0][0], circles[0][0][1]), circles[0][0][2]
    return None, None


def points_in_circle(center, radius):
    cx, cy = np.int64(center)
    r_squared = np.int64(radius) ** 2
    return [(x, y) for x in range(cx - radius, cx + radius + 1)
            for y in range(cy - radius, cy + radius + 1) if (x - cx) ** 2 + (y - cy) ** 2 <= r_squared]


def filter_range(img, lower=np.array([30, 35, 95]), upper=np.array([60, 65, 150]), display=False):
    # Create mask and filter
    mask = cv2.inRange(img, lower, upper)
    filtered_img = cv2.bitwise_and(img, img, mask=mask)

    if display:
        cv2.imshow(f"Filtered [{lower}-{upper}]", filtered_img)
        cv2.waitKey(0)

    return filtered_img


def find_roi(image, center, radius):
    black_image = np.zeros_like(image)
    for x, y in points_in_circle(center, radius):
        if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
            black_image[y, x] = image[y, x]
    return black_image


def get_border_mark(image, center, radius, display=True):
    border = filter_range(find_roi(image, center, radius))
    border = cv2.cvtColor(border, cv2.COLOR_BGR2GRAY)

    contours, _ = cv2.findContours(border, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("No contours found!")
        return 0, 0, 0

    max_contour = max(contours, key=cv2.contourArea)
    final_image = np.zeros_like(border)
    cv2.drawContours(final_image, [max_contour], -1, 255, cv2.BORDER_DEFAULT)

    cnt = max(contours, key=cv2.contourArea)

    # Compute the minimum enclosing circle
    (x, y), radius = cv2.minEnclosingCircle(cnt)

    if display:
        output_image = image.copy()
        cv2.circle(output_image, (int(x), int(y)), int(radius), (0, 255, 0), 2)
        cv2.circle(output_image, (int(x), int(y)), 3, (0, 0, 255), -1)
        cv2.circle(output_image, center, 5, (0, 0, 255), -1)
        #cv2.imshow("Minimum Enclosing Circle", output_image)
        cv2.waitKey(0)

    return (x, y)


def angle_between_vectors(point1, point2, center):
    v1 = np.array(point1) - np.array(center)
    v2 = np.array(point2) - np.array(center)

    # Calculate the angle between v1 and v2
    angle_rad = math.atan2(
        np.linalg.norm(np.cross(v1, v2)),
        np.dot(v1, v2)
    )
    angle_deg = np.degrees(angle_rad)
    return angle_deg


def get_name(step_no, path):
    name = f"image_{step_no}_step_rotation.jpg"
    return os.path.join(path, name)


if __name__ == "__main__":

    step_limit = 20020
    step_interval = 35

    infos = "step_no,angle\n"
    step_no = 0

    while step_no <= step_limit:
        try:
            file_path = r"C:\Users\eleus\Downloads\watersand"
            image1 = cv2.imread(get_name(0, file_path))
            image2 = cv2.imread(get_name(step_no, file_path))

            gray_image1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
            gray_image2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

            center1, radius1 = find_circle_center(gray_image1)
            center2, radius2 = find_circle_center(gray_image2)

            center = (np.array(center1) + np.array(center2)) / 2.0

            point1 = get_border_mark(image1, center1, 200)
            point2 = get_border_mark(image2, center1, 200)

            angle = round(angle_between_vectors(point1, point2, center),2)

            data = f"{step_no},{angle}\n"
            infos += data
            print(data)

        except Exception as e:
            print(e)
            print("Can not process", step_no, "step image!")
            infos += " , \n"

        step_no += step_interval

    with open('tmp.csv', 'w') as file:
        file.write(infos)

    df = pd.read_csv("tmp.csv", sep=',')
    df.to_excel("processed_angle_info.xlsx")
    print("processed_angle_info.xlsx has been saved!")
