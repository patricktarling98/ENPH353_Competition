import cv2 as cv
import numpy as np

## Detect the closest clueboard (above a minimum size), and return the coordinates of its corners.
def detect_clueboard(image):

    CLUEBOARD_HSV_LOWER_BOUND = (100, 100, 40)
    CLUEBOARD_HSV_UPPER_BOUND = (140, 255, 255)
    MIN_CLUEBOARD_AREA = 5000 # clueboard must be sufficiently "large" on screen before we detect it, or else the characters are not legible

    POLYGON_APPROXIMATION_TOLERANCE = 0.02 # when clueboard contour is converted to a polygon,
                                        # the new perimeter must stay below THIS percentage of the original perimeter

    # 1. blue image regions become white, otherwise black (white regions are now potential clueboards)
    # 2. find the contours of the potential clueboards (blue regions)
    # 3. sort these contours by area, since we care about the clueboard IMMEDIATELY IN FRONT of us.
    hsv_image = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    binary_image = cv.inRange(hsv_image, CLUEBOARD_HSV_LOWER_BOUND, CLUEBOARD_HSV_UPPER_BOUND)
    contours, _ = cv.findContours(
        binary_image, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE 
    )
    contours = sorted(contours, key=cv.contourArea, reverse=True)

    # return the corner locations of the LARGEST 4-sided polygon (best clueboard candidate)
    for contour in contours:
        polygon = cv.approxPolyDP(contour, POLYGON_APPROXIMATION_TOLERANCE * cv.arcLength(contour, True), True)
        if len(polygon) == 4 and cv.contourArea(contour) > MIN_CLUEBOARD_AREA:
            return polygon.reshape(4, 2)
    return None

## Align raw clueboard images into a rectangle using openCV.warpPerspective
def align_clueboard(image, corners):

    # dimensions of the output image
    OUTPUT_WIDTH = 400
    OUTPUT_HEIGHT = 200

    # Order the corners: top-left, top-right, bottom-right, bottom-left (1)
    corners = np.array(corners, dtype=np.float32) # convert corner coord pairs to floats (4x2 array)
    center = corners.mean(axis=0)
    angles = np.arctan2(corners[:, 1] - center[1], corners[:, 0] - center[0])
    corners = corners[np.argsort(angles)]
    corners = np.roll(corners, -np.argmin(corners.sum(axis=1)), axis=0)

    # Define corresponding corners of the desired rectangular image (2)
    destination = np.float32([
        [0, 0],
        [OUTPUT_WIDTH - 1, 0],
        [OUTPUT_WIDTH - 1, OUTPUT_HEIGHT - 1],
        [0, OUTPUT_HEIGHT - 1]
    ])

    # Calculate perspective transformation that moves coordinates from (1) to (2); do the transformation to the original image 
    transform = cv.getPerspectiveTransform(corners, destination)
    return cv.warpPerspective(image, transform, (OUTPUT_WIDTH, OUTPUT_HEIGHT))
