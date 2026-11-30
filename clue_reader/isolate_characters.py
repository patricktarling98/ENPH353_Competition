import cv2 as cv
import numpy as np


# Isolate the paper from the surrounding blue frame
def find_paper_bounds(aligned_image):
    hsv = cv.cvtColor(aligned_image, cv.COLOR_BGR2HSV)
    paper_mask = cv.inRange(hsv, (0, 0, 55), (179, 45, 255))
    contours, _ = cv.findContours(paper_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # Assume the largest low-saturation region is the paper
    paper = max(contours, key=cv.contourArea)
    return cv.boundingRect(paper)


# Isolate individual characters within a row of text
def isolate_row(row, preview_row):
    if row.size == 0:
        return []

    # Threshold relative to the brightness of the paper to isolate dark letters
    gray = cv.cvtColor(row, cv.COLOR_BGR2GRAY)
    cutoff = 2 * np.median(gray) / 3
    _, ink_mask = cv.threshold(gray, cutoff, 255, cv.THRESH_BINARY_INV)
    contours, _ = cv.findContours(ink_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    row_height, row_width = gray.shape
    boxes = []

    # Reject small contours and contours touching the edges of the row
    for contour in contours:
        x, y, w, h = cv.boundingRect(contour)
        touches_edge = x == 0 or y == 0 or x + w == row_width or y + h == row_height
        if h >= row_height / 6 and not touches_edge:
            boxes.append((x, y, w, h))

    # Crop characters from left to right and draw their bounding boxes
    characters = []
    for x, y, w, h in sorted(boxes):
        characters.append(row[y:y + h, x:x + w].copy())
        cv.rectangle(preview_row, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 1)

    return characters


# Extract category and clue characters from the aligned board
def isolate_characters(aligned_image):
    preview = aligned_image.copy()
    bounds = find_paper_bounds(aligned_image)
    if bounds is None:
        return [], [], preview

    x, y, w, h = bounds
    paper = aligned_image[y:y + h, x:x + w]
    marked = preview[y:y + h, x:x + w]

    # Split the paper into two rows, excluding the logo from the top row
    middle = h // 2
    after_logo = 2 * w // 5
    category_chars = isolate_row(paper[:middle, after_logo:], marked[:middle, after_logo:])
    clue_chars = isolate_row(paper[middle:], marked[middle:])

    return category_chars, clue_chars, preview