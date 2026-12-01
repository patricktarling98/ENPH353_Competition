#!/usr/bin/env python3
"""

ENPH353_PRACTICE_CHARS=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ros2 launch my_robot_bringup my_robot.launch.py

cd ~/2026_competition_ws/src/ENPH353_Competition/clue_reader/clue_reader_module
~/.venvs/clue-reader/bin/python test.py

drive
"""

from pathlib import Path
from time import monotonic

import cv2 as cv
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from tensorflow import keras

from detect_clueboards import align_clueboard, detect_clueboard
from isolate_characters import CLASSES, isolate_characters, prepare_character


# Settings for the live test
CAMERA_TOPIC = "/camera/image_raw"
MODEL_PATH = Path(__file__).resolve().parent / "identify_characters_(cnn).keras"
MAX_FPS = 10
CAMERA_TIMEOUT = 2.0  # Seconds without a new image before clearing the display
WINDOW = "Live clue reader"


def predict_rows(model, category_crops, clue_crops):
    """Read all the crops with one CNN call, then split them back into the two rows."""
    crops = category_crops + clue_crops
    if not crops:
        return "", ""

    images = np.stack([prepare_character(crop) for crop in crops])
    scores = model(images, training=False).numpy()
    text = "".join(CLASSES[index] for index in scores.argmax(axis=1))
    split = len(category_crops)
    return text[:split], text[split:]


def write_text(image, text, position):
    """Draw a white label on the preview."""
    cv.putText(image, text, position, cv.FONT_HERSHEY_SIMPLEX, 0.8,
               (245, 245, 245), 2, cv.LINE_AA)


def window_visibility():
    """Ask OpenCV whether the viewer is open. Some display backends cannot report this."""
    try:
        return cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE)
    except cv.error:
        return -1


def make_preview(frame, model):
    """Show the current camera frame with the boxed board and its two predicted strings."""
    width = 800
    footer = np.full((110, width, 3), 28, dtype=np.uint8)
    corners = detect_clueboard(frame)

    if corners is None:
        write_text(footer, "Looking for a clueboard", (16, 65))
    else:
        board = align_clueboard(frame, corners)
        category_crops, clue_crops, boxed_board = isolate_characters(board)
        category, clue = predict_rows(model, category_crops, clue_crops)

        footer[5:105, 5:205] = cv.resize(boxed_board, (200, 100), interpolation=cv.INTER_AREA)
        write_text(footer, "Category: " + (category or "--"), (220, 43))
        write_text(footer, "Clue: " + (clue or "--"), (220, 86))
        frame = frame.copy()
        cv.polylines(frame, [corners], True, (0, 220, 0), 2)

    height = max(1, round(frame.shape[0] * width / frame.shape[1]))
    camera = cv.resize(frame, (width, height), interpolation=cv.INTER_AREA)
    return np.vstack((camera, footer))


class LiveReader(Node):
    """Listen to the camera. Keep only the newest frame when inference takes time."""

    def __init__(self, model):
        super().__init__("live_clue_reader_test")
        self.model = model
        self.bridge = CvBridge()
        self.last_frame = None
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, CAMERA_TOPIC, self.show_frame, qos)

    def show_frame(self, message):
        """Convert a ROS image to OpenCV BGR and refresh the live view."""
        if self.last_frame is not None and monotonic() - self.last_frame < 1 / MAX_FPS:
            return
        try:
            frame = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        except CvBridgeError as error:
            self.get_logger().warning(f"Camera conversion failed: {error}", throttle_duration_sec=2.0)
            return
        cv.imshow(WINDOW, make_preview(frame, self.model))
        self.last_frame = monotonic()


def main():
    """Load the CNN once and keep the window responsive, even while the camera is paused."""
    if not MODEL_PATH.is_file():
        raise SystemExit(f"Missing trained model: {MODEL_PATH}")
    print(f"Loading {MODEL_PATH.name} ...", flush=True)
    model = keras.models.load_model(MODEL_PATH, compile=False)

    rclpy.init()
    node = LiveReader(model)
    try:
        waiting = np.full((250, 800, 3), 28, dtype=np.uint8)
        write_text(waiting, f"Waiting for {CAMERA_TOPIC}", (20, 135))
        cv.imshow(WINDOW, waiting)
        cv.waitKey(1)
        can_track_window = window_visibility() > 0
        node.get_logger().info(f"Listening on {CAMERA_TOPIC}. Keep keyboard focus in the drive terminal.")

        while rclpy.ok():
            key = cv.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or (can_track_window and window_visibility() < 1):
                break
            rclpy.spin_once(node, timeout_sec=0.03)
            if node.last_frame is not None and monotonic() - node.last_frame > CAMERA_TIMEOUT:
                cv.imshow(WINDOW, waiting)
                node.last_frame = None
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()