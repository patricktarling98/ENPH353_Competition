from pathlib import Path
import cv2 as cv
import numpy as np
from clueboard_detector import detect_clueboard, align_clueboard
from isolate_characters import isolate_characters

paths = sorted(Path(__file__).parent.rglob("*.jpg"))
index = 0

while index < len(paths):
    image = cv.imread(str(paths[index]))
    if image is None:
        paths.pop(index)
        continue

    coords = detect_clueboard(image)

    if coords is not None:
        aligned_image = align_clueboard(image, coords)
        category_chars, clue_chars, aligned_image = isolate_characters(aligned_image)

        for x, y in coords:
            cv.circle(image, (x, y), 5, (0, 0, 255), -1)
    else:
        aligned_image = np.zeros((200, 400, 3), dtype=np.uint8)

    cv.imshow("Clueboard Detection", image)
    cv.imshow("Aligned Clueboard", aligned_image)

    key = -1
    while key == -1:
        key = cv.waitKey(50)

    if key == ord("q"):
        break
    elif key == ord("b"):
        index = max(0, index - 1)
    else:
        index += 1

cv.destroyAllWindows()