import cv2 as cv
import numpy as np

## Detect the closest clueboard (above a minimum size), and return the coordinates of its corners.

def detect_clueboard(image):

    CLUEBOARD_HSV_LOWER_BOUND = (100, 100, 40)
    CLUEBOARD_HSV_UPPER_BOUND = (140, 255, 255)
    MIN_CLUEBOARD_AREA = 5000 # clueboard must be sufficiently "large" on screen before we detect it, or else the characters are not legible

    POLYGON_APPROXIMATION_TOLERANCE = 0.02 # when clueboard contour is converted to a polygon,
                                        # the new perimeter must stay below THIS percentage of the original perimeter

    # RGB to HSV, then make all pixels within the bounds WHITE
    hsv_image = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    binary_image = cv.inRange(hsv_image, CLUEBOARD_HSV_LOWER_BOUND, CLUEBOARD_HSV_UPPER_BOUND)

    # Find all outlines of white regoins; "compress" long straight sections by only storing their endpoints
    contours, _ = cv.findContours(
        binary_image, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE 
    )

    # sort contours by area (largest first). We care about the clueboard IMMEDIATELY IN FRONT of us.
    contours = sorted(contours, key=cv.contourArea, reverse=True)

    for contour in contours:

        # Approximate outline as a polygon
        polygon = cv.approxPolyDP(contour, POLYGON_APPROXIMATION_TOLERANCE * cv.arcLength(contour, True), True)

        # Return corners only if polygon is sufficiently large, and 4-sided (not necessarily rectangular)
        if len(polygon) == 4 and cv.contourArea(contour) > MIN_CLUEBOARD_AREA:
            return polygon.reshape(4, 2)

    return None

## Align raw clueboard images into a rectangle using openCV.warpPerspective

def align_clueboard(image, corners):

    # dimensions of the output image
    BOARD_WIDTH = 400
    BOARD_HEIGHT = 200

    # Order the corners: top-left, top-right, bottom-right, bottom-left (1)
    corners = np.array(corners, dtype=np.float32) # convert corner coord pairs to floats (4x2 array)
    center = corners.mean(axis=0)
    angles = np.arctan2(corners[:, 1] - center[1], corners[:, 0] - center[0])
    corners = corners[np.argsort(angles)]
    corners = np.roll(corners, -np.argmin(corners.sum(axis=1)), axis=0)

    # Define corresponding corners of the desired rectangular image (2)
    destination = np.float32([
        [0, 0],
        [BOARD_WIDTH - 1, 0],
        [BOARD_WIDTH - 1, BOARD_HEIGHT - 1],
        [0, BOARD_HEIGHT - 1]
    ])

    # Calculate perspective transformation: move coordinates from (1) to (2); do the transformation to the original imag 
    transform = cv.getPerspectiveTransform(corners, destination)
    return cv.warpPerspective(image, transform, (BOARD_WIDTH, BOARD_HEIGHT))


