import cv2 as cv
import numpy as np


## retrieve a list of cropped character images from a raw clueboard image
def isolate_characters(aligned_image):

    PAPER_HSV_LOWER_BOUND = (0, 0, 55) # definition of the "paper" colour
    PAPER_HSV_UPPER_BOUND = (179, 45, 255)

    # isolate the paper region in the clueboard image
    hsv = cv.cvtColor(aligned_image, cv.COLOR_BGR2HSV)
    paper_mask = cv.inRange(hsv, PAPER_HSV_LOWER_BOUND, PAPER_HSV_UPPER_BOUND)
    contours, _ = cv.findContours(paper_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [], [], aligned_image.copy()
    paper = max(contours, key=cv.contourArea)
    preview = aligned_image.copy() # FOR VISUAL TESTING
    paper_bounds = cv.boundingRect(paper)
    x, y, w, h = paper_bounds
    paper_img = aligned_image[y:y + h, x:x + w]
    marked = preview[y:y + h, x:x + w] # FOR VISUAL TESTING

    # identify the possible "character-containing" regions
    vertical_centre = h // 2 # vertical center of the image, as a percentage of height
    after_logo = 2 * w // 5

    # locate the characters in these regions
    category_chars = isolate_characters_in_snippet(
        paper_img[:vertical_centre, after_logo:], marked[:vertical_centre, after_logo:]
    )
    clue_chars = isolate_characters_in_snippet(
        paper_img[vertical_centre:], marked[vertical_centre:]
    )
    return category_chars, clue_chars, preview

## retrieve a list of cropped character images from a SNIPPET of a clueboard, containing only characters on a white background
def isolate_characters_in_snippet(snippet, preview_row):

    MINIMUM_CHARACTER_HEIGHT = 1/6 # as a percentage of snippet height

    if snippet.size == 0:
        return []

    # find the contours of all the characters in a given row (find threshold in grayscale -> binary -> contour)
    grayscale_row = cv.cvtColor(snippet, cv.COLOR_BGR2GRAY)
    cutoff = 2 * np.median(grayscale_row) / 3 # character darkness depends on overall lighting conditions
    _, binary_row = cv.threshold(grayscale_row, cutoff, 255, cv.THRESH_BINARY_INV)
    contours, _ = cv.findContours(binary_row, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)


    # put a bounding rectangle around each character contour, and reject the "noise"
    snippet_height, snippet_width = grayscale_row.shape
    boxes = []
    for contour in contours:
        x, y, w, h = cv.boundingRect(contour)
        touches_edge = x == 0 or y == 0 or x + w == snippet_width or y + h == snippet_height
        if h >= snippet_height * MINIMUM_CHARACTER_HEIGHT and not touches_edge:
            boxes.append((x, y, w, h))

    # save each boxed character as a new image into a list; return this list
    characters = []
    for x, y, w, h in sorted(boxes):
        characters.append(snippet[y:y + h, x:x + w].copy())
        cv.rectangle(preview_row, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 1) # FOR VISUAL TESTING
    return characters

FINAL_IMAGE_SIZE = 32
SHRUNK_CHARACTER_SIZE = 28
CONTRAST_PERCENTILES = (5, 95)

# Adjust the contrast and center one raw RGB image crop on a white square for the CNN
def prepare_character(rgb_img):
    gray = cv.cvtColor(rgb_img, cv.COLOR_BGR2GRAY)
    ink, paper = np.percentile(gray, CONTRAST_PERCENTILES)
    darkness = (float(paper) - gray.astype(np.float32)) / max(float(paper - ink), 1.0)
    gray = 1.0 - np.clip(darkness, 0, 1)

    height, width = gray.shape
    scale = SHRUNK_CHARACTER_SIZE / max(height, width)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    method = cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR
    shrunk_character_image = cv.resize(gray, (w, h), interpolation=method)

    canvas = np.ones((FINAL_IMAGE_SIZE, FINAL_IMAGE_SIZE, 1), dtype=np.float32)
    x, y = (FINAL_IMAGE_SIZE - w) // 2, (FINAL_IMAGE_SIZE - h) // 2
    canvas[y:y + h, x:x + w, 0] = shrunk_character_image
    return canvas


CLASSES = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

# Prepare one crop and return the most likely character and its score
def predict_character(model, bgr):
    image = prepare_character(bgr)
    scores = model(image[None, ...], training=False).numpy()[0]
    index = int(np.argmax(scores))
    return CLASSES[index], float(scores[index])


