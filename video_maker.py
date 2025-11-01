import os
import re
from pathlib import Path

import cv2


def get_image_file_pairs(folder_path):
    pattern = re.compile(r"image_(\d+(?:\.\d+)?)_step_rotation\.jpg$")
    file_pairs = []

    for file_name in os.listdir(folder_path):
        match = pattern.match(file_name)
        if match:
            decimal_value = float(match.group(1))
            abs_path = os.path.join(folder_path, file_name)
            file_pairs.append((decimal_value, abs_path))

    file_pairs.sort(key=lambda x: x[0])
    return file_pairs


def create_animation_from_images(folder_path, output_path="output_video.mp4", fps=15):

    images = [v for k, v in get_image_file_pairs(folder_path)]
    if not images:
        raise ValueError("No image files found in the folder.")

    # Read first image to get frame size
    first_frame = cv2.imread(str(images[0]))
    height, width, channels = first_frame.shape

    # Define video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec for MP4
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Write frames
    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"Warning: Unable to read {img_path}, skipping.")
            continue
        resized_frame = cv2.resize(frame, (width, height))
        out.write(resized_frame)

    out.release()
    print(f"✅ Video saved: {output_path}")


# Example usage
if __name__ == "__main__":
    folder = r"C:\Users\eleus\PycharmProjects\PythonProject\output"
    create_animation_from_images(folder, "animation_18_images.mp4", fps=3)
