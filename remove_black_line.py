import cv2
import numpy as np
import os

def remove_black_lines(image_path, output_path=None, threshold=20, replacement_color=(255, 255, 255)):
    """
    Removes black/dark lines from an image by replacing them with a specified color.

    Args:
        image_path (str): Path to the input image.
        output_path (str): Path to save the processed image. If None, will save as 'cleaned_<originalname>.png'.
        threshold (int): Pixel intensity threshold to consider as 'black'.
        replacement_color (tuple): BGR color to replace black lines with.

    Returns:
        cleaned_image (np.ndarray): Processed image with black lines removed.
    """
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Mask for dark pixels
    mask = cv2.inRange(gray, 0, threshold)

    # Replace black/dark pixels with replacement color
    img[mask > 0] = (68,87,68)

    # Save result
    if output_path is None:
        base = os.path.basename(image_path)
        name, ext = os.path.splitext(base)
        output_path = f"cleaned_{name}.png"

    cv2.imwrite(output_path, img)
    print(f"Saved cleaned image to: {output_path}")
    return img

# Example usage
if __name__ == "__main__":
    input_image = r"C:\Users\eleus\OneDrive\Pictures\Screenshots 1\Screenshot 2025-08-07 161905.png"  # Change this to your image path
    remove_black_lines(input_image)
