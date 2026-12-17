import cv2
import numpy as np
import json

image = cv2.imread("dataset/test_04.png")
if image is None:
    raise FileNotFoundError("Image not found")
height, width = image.shape[:2]
print("Image dimensions:", width, height)

# Create an empty grayscale mask
mask = np.zeros((height, width), dtype=np.uint8)
print("Mask created:", mask.shape)

with open("outputs/test_04_res.json", "r") as f:
    data = json.load(f)
index = data["rec_texts"].index("SALE")
points = np.array(data["rec_polys"][index], dtype=np.int32)
print("Selected text:", data["rec_texts"][index])
print("Polygon coordinates:", points)

# Fill a polygon
cv2.fillPoly(mask, [points], 255)

# Count nonzero pixels
area = cv2.countNonZero(mask)

# Save a mask
cv2.imwrite("outputs/test_04_polygon_mask.png", mask)
print("Masked pixels:", area)
print("Polygon mask saved successfully")

rectangle_mask = np.zeros((height, width), dtype=np.uint8)
x, y, w, h = cv2.boundingRect(points)
cv2.rectangle(
    rectangle_mask,
    (x, y),
    (x + w - 1, y + h - 1),
    255,
    -1)
cv2.imwrite(
    "outputs/test_04_rectangle_mask.png",
    rectangle_mask)

rectangle_area = cv2.countNonZero(rectangle_mask)
polygon_area = cv2.countNonZero(mask)
reduction = (
    (rectangle_area - polygon_area)
    / rectangle_area) * 100
print("Rectangle area:", rectangle_area)
print("Polygon area:", polygon_area)
print(f"Area reduction: {reduction:.2f}%")

rectangle_overlay = image.copy()
polygon_overlay = image.copy()
rectangle_overlay[rectangle_mask > 0] = (0, 0, 255)
polygon_overlay[mask > 0] = (0, 255, 0)
rectangle_result = cv2.addWeighted(
    image, 0.65, rectangle_overlay, 0.35, 0)
polygon_result = cv2.addWeighted(
    image, 0.65, polygon_overlay, 0.35, 0)
cv2.imwrite(
    "outputs/test_04_rectangle_overlay.png",
    rectangle_result)
cv2.imwrite(
    "outputs/test_04_polygon_overlay.png",
    polygon_result)
print("Both overlays saved successfully")

rectangle_inpaint = cv2.inpaint(
    image,
    rectangle_mask,
    3,
    cv2.INPAINT_TELEA)
polygon_inpaint = cv2.inpaint(
    image,
    mask,
    3,
    cv2.INPAINT_TELEA)
cv2.imwrite(
    "outputs/test_04_rectangle_inpaint.png",
    rectangle_inpaint)
cv2.imwrite(
    "outputs/test_04_polygon_inpaint.png",
    polygon_inpaint)
print("Background reconstruction completed")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
_, dark_pixels = cv2.threshold(
    gray, 80, 255, cv2.THRESH_BINARY_INV)
refined_mask = cv2.bitwise_and(dark_pixels, mask)
cv2.imwrite(
    "outputs/test_04_refined_mask.png",
    refined_mask)
print("Refined mask area:",
      cv2.countNonZero(refined_mask))

banner_index = data["rec_texts"].index("UP TO 70% OFF")
banner_points = np.array(
    data["rec_polys"][banner_index],
    dtype=np.int32)
banner_mask = np.zeros((height, width), dtype=np.uint8)
cv2.fillPoly(banner_mask, [banner_points], 255)
protected_mask = cv2.bitwise_and(
    refined_mask,
    cv2.bitwise_not(banner_mask))
cv2.imwrite(
    "outputs/test_04_protected_mask.png",
    protected_mask)
print("Protected mask area:",
      cv2.countNonZero(protected_mask))

kernel = np.ones((15, 15), dtype=np.uint8)
expanded_banner = cv2.dilate(
    banner_mask,
    kernel,
    iterations=1)
final_mask = cv2.bitwise_and(
    refined_mask,
    cv2.bitwise_not(expanded_banner))
cv2.imwrite(
    "outputs/test_04_final_mask.png",
    final_mask)
print("Final mask area:", cv2.countNonZero(final_mask))

final_inpaint = cv2.inpaint(
    image,
    final_mask,
    3,
    cv2.INPAINT_TELEA)
cv2.imwrite(
    "outputs/test_04_final_inpaint.png",
    final_inpaint)
print("Final reconstruction completed")
final_area = cv2.countNonZero(final_mask)
final_reduction = (
    (rectangle_area - final_area)
    / rectangle_area) * 100
print(f"Final area reduction: {final_reduction:.2f}%")

edge_kernel = np.ones((5, 5), dtype=np.uint8)
expanded_mask = cv2.dilate(
    final_mask,
    edge_kernel,
    iterations=1)
expanded_mask = cv2.bitwise_and(
    expanded_mask,
    cv2.bitwise_not(expanded_banner))

hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
yellow_pixels = cv2.inRange(
    hsv,
    np.array([20, 100, 150]),
    np.array([40, 255, 255]))
valid_pixels = (yellow_pixels > 0) & (mask == 0)
background_color = np.median(
    image[valid_pixels], axis=0).astype(np.uint8)
print("Estimated background color:", background_color)

color_result = image.copy()
color_result[expanded_mask > 0] = background_color
cv2.imwrite(
    "outputs/test_04_color_reconstruction.png",
    color_result)
print("Color reconstruction completed")