import cv2
import numpy as np

image = cv2.imread(r"C:\Users\eleus\Downloads\reprogramformotorrotation\image_305_degree_rotation.jpg")
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
cv2.imshow("hsv", hsv)

cv2.waitKey(0)
cv2.destroyAllWindows()