#!/usr/bin/env python3
"""
Show the front driving camera and read boards from the two side cameras.
The viewer starts its own bridge for the left and right feeds.

ros2 launch my_robot_bringup my_robot.launch.py

cd ~/2026_competition_ws/src/ENPH353_Competition/clue_reader/clue_reader_module
~/.venvs/clue-reader/bin/python test.py

drive
"""

from functools import partial
from pathlib import Path
from subprocess import Popen, TimeoutExpired
from time import monotonic

import cv2 as cv
import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix
from cv_bridge import CvBridge, CvBridgeError
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from tensorflow import keras

from detect_clueboards import align_clueboard, detect_clueboard
from isolate_characters import CLASSES, isolate_characters, prepare_character


# Settings for the live test
CAMERA_TOPICS = {
    "Left": "/camera/left/image_raw",
    "Front": "/camera/image_raw",
    "Right": "/camera/right/image_raw",
}
MODEL_PATH = Path(__file__).resolve().parent / "identify_characters_(cnn).keras"
MAX_FPS = 10
CAMERA_TIMEOUT = 2.0  # Seconds without a new image before clearing the display
WINDOW = "Live clue reader"


def start_side_camera_bridge():
    """Connect the two Gazebo side cameras to ROS for this test."""
    package = "ros_gz_bridge"
    executable = Path(get_package_prefix(package)) / "lib" / package / "parameter_bridge"
    image_types = "@sensor_msgs/msg/Image[gz.msgs.Image"  # Gazebo to ROS
    return Popen([
        executable, CAMERA_TOPICS["Left"] + image_types, CAMERA_TOPICS["Right"] + image_types,
        "--ros-args", "-r", "__node:=clue_reader_side_camera_bridge",
    ])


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
    cv.putText(image, text, position, cv.FONT_HERSHEY_SIMPLEX, 0.55,
               (245, 245, 245), 1, cv.LINE_AA)


def window_visibility():
    """Ask OpenCV whether the viewer is open. Some display backends cannot report this."""
    try:
        return cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE)
    except cv.error:
        return -1


def make_preview(name, frame=None, model=None):
    """Show one feed, with a board and its text below each side view."""
    width, height = 390, 260
    panel = np.full((32 + height + 104, width, 3), 28, dtype=np.uint8)
    write_text(panel, f"{name} camera", (10, 22))
    if frame is None:
        write_text(panel, f"Waiting for {CAMERA_TOPICS[name]}", (10, 155))
        return panel

    if name != "Front":
        footer = panel[32 + height:]
        corners = detect_clueboard(frame)
        if corners is None:
            write_text(footer, "Looking for a clueboard", (10, 55))
        else:
            board = align_clueboard(frame, corners)
            category_crops, clue_crops, boxed_board = isolate_characters(board)
            category, clue = predict_rows(model, category_crops, clue_crops)
            footer[4:100, 4:196] = cv.resize(boxed_board, (192, 96), interpolation=cv.INTER_AREA)
            write_text(footer, "Category: " + (category or "--"), (203, 37))
            write_text(footer, "Clue: " + (clue or "--"), (203, 77))
            frame = frame.copy()
            cv.polylines(frame, [corners], True, (0, 220, 0), 3)

    panel[32:32 + height] = cv.resize(frame, (width, height), interpolation=cv.INTER_AREA)
    return panel


class LiveReader(Node):
    """Keep the newest frame from each camera. The three feeds can arrive separately."""

    def __init__(self, model):
        super().__init__("live_clue_reader_test")
        self.model = model
        self.bridge = CvBridge()
        self.pending = {}
        self.last_seen = {}
        self.panels = {name: make_preview(name) for name in CAMERA_TOPICS}
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        for name, topic in CAMERA_TOPICS.items():
            self.create_subscription(Image, topic, partial(self.receive, name), qos)

    def receive(self, name, message):
        self.pending[name] = message
        self.last_seen[name] = monotonic()

    def refresh(self):
        now = monotonic()
        for name in CAMERA_TOPICS:
            message = self.pending.pop(name, None)
            if name in self.last_seen and now - self.last_seen[name] > CAMERA_TIMEOUT:
                self.panels[name] = make_preview(name)
                del self.last_seen[name]
            elif message is not None:
                try:
                    frame = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
                except CvBridgeError as error:
                    self.get_logger().warning(f"{name} camera: {error}", throttle_duration_sec=2.0)
                    self.panels[name] = make_preview(name)
                    continue
                self.panels[name] = make_preview(name, frame, self.model)
        cv.imshow(WINDOW, np.hstack(list(self.panels.values())))


def main():
    """Load the CNN once and keep the window responsive, even while the camera is paused."""
    if not MODEL_PATH.is_file():
        raise SystemExit(f"Missing trained model: {MODEL_PATH}")
    print(f"Loading {MODEL_PATH.name} ...", flush=True)
    model = keras.models.load_model(MODEL_PATH, compile=False)

    rclpy.init()
    node = LiveReader(model)
    side_bridge = None
    try:
        side_bridge = start_side_camera_bridge()
        cv.namedWindow(WINDOW, cv.WINDOW_NORMAL)
        cv.resizeWindow(WINDOW, 1170, 396)
        node.refresh()
        cv.waitKey(1)
        can_track_window = window_visibility() > 0
        node.get_logger().info("Watching left, front and right cameras. Keep keyboard focus in the drive terminal.")

        next_refresh = monotonic()
        while rclpy.ok():
            if side_bridge.poll() is not None:
                raise SystemExit(f"Side-camera bridge exited (code {side_bridge.returncode}).")
            key = cv.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or (can_track_window and window_visibility() < 1):
                break
            rclpy.spin_once(node, timeout_sec=0.03)
            if monotonic() >= next_refresh:
                next_refresh = monotonic() + 1 / MAX_FPS
                node.refresh()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if side_bridge is not None and side_bridge.poll() is None:
            side_bridge.terminate()
            try:
                side_bridge.wait(timeout=3)
            except TimeoutExpired:
                side_bridge.kill()
                side_bridge.wait()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()