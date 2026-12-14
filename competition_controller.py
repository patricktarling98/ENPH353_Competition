#!/usr/bin/env python3

# source /opt/ros/jazzy/setup.bash
# From the repository root in each terminal, after sourcing ROS Jazzy
# source 2026_competition_ws/install/setup.bash

# Terminal 1: start sim
# ros2 launch my_robot_bringup my_robot.launch.py

# Terminal 2: start comp
# ~/.venvs/clue-reader/bin/python competition_controller.py

# Terminal 3 — watch front camera
# ros2 run rqt_image_view rqt_image_view
# Select /camera/image_raw from the dropdown

import os
import re
import signal
import subprocess
import sys
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from functools import partial
from pathlib import Path
from time import monotonic, sleep

import cv2 as cv
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Twist
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image
from std_msgs.msg import String, Int32
from tensorflow import keras

sys.dont_write_bytecode = True  # The repository tracks the reader's bytecode files.
from clue_reader.clue_reader_module.detect_clueboards import align_clueboard, detect_clueboard
from clue_reader.clue_reader_module.isolate_characters import CLASSES, isolate_characters, prepare_character

TEAM = "TeamSeven"
PASSWORD = "abc123"

ROOT = Path(__file__).resolve().parent
CNN_MODEL_PATH = ROOT / "clue_reader/clue_reader_module/identify_characters_(cnn).keras"
DRIVER = ROOT / "2026_competition_ws/driving/driving_node.py"
DRIVE_TOPIC = "/competition/drive_prediction"
SIDES = {
    "left": "/camera/left/image_raw",
    "right": "/camera/right/image_raw"
}
LATEST = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT) # keep the latest images in the queue; discard old ones
CATEGORIES = "SIZE VICTIM CRIME TIME PLACE MOTIVE WEAPON BANDIT".split()
READS_TO_CONFIRM = 3
RESPAWN_PAUSE = 1.0  # Seconds to stop after respawning
END_AT = 239.0    # Simulation seconds. The official limit is 240.
SCORE_GAP = 0.2   # Leave time for the tracker's one-message queue.
STALE_AFTER = 1.0 # information is outdated after this amount of time


# load the cnn, initialize ROS, call run_round()
def main(practice=None):
    cnn = keras.models.load_model(CNN_MODEL_PATH, compile=False)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    with ExitStack() as cleanup, suppress(KeyboardInterrupt):
        cleanup.callback(rclpy.try_shutdown)
        while rclpy.ok():
            if run_round(cnn, practice) != "restart":
                break

# Run Patrick's driver in its own Python environment and the side CNN on one worker.
def run_round(cnn, practice):
    with ExitStack() as world, ExitStack() as run:
        python = os.getenv("DAGGER_PYTHON", str(Path.home() / ".venvs/dagger/bin/python"))

        # launch patrick's driver
        driver = launch(run, [python, str(DRIVER), "--ros-args", "-r",
                              f"/cmd_vel:={DRIVE_TOPIC}", "--log-level", "warn"])

        # connect side cameras to ROS
        camera_bridge_args = [topic + "@sensor_msgs/msg/Image[gz.msgs.Image" for topic in SIDES.values()]
        camera_bridge_args.append(
            "/keyboard/keypress@std_msgs/msg/Int32[gz.msgs.Int32"
        )
        bridge = launch(run, ["ros2", "run", "ros_gz_bridge", "parameter_bridge", *camera_bridge_args,
                              "--ros-args", "-r", "__node:=competition_side_cameras"])

        # initialize controller (below) and the single cnn worker thread
        node = Controller(cnn, run.enter_context(ThreadPoolExecutor(1)))
        run.callback(node.destroy_node)
        run.callback(node.finish)
        if practice:
            practice(world, node)

        # repeatedly call:
        # spin_once(): handle the ROS callbacks drive(), receive() and clock_update() (see below)
        # tick(): handle cnn background process, competition start+stop control
        while rclpy.ok() and node.action is None:
            if driver.poll() is not None or bridge.poll() is not None:
                raise RuntimeError("Driving node or side-camera bridge exited. See the terminal output.")
            rclpy.spin_once(node, timeout_sec=0.03)
            node.tick()
            if node.finished and not practice:
                break
        return node.action

# Find one board, straighten it, and read both rows with one call to the character CNN.
def read_board(cnn, frame):
    corners = detect_clueboard(frame)
    if corners is None:
        return None, "", ""
    top, bottom, _ = isolate_characters(align_clueboard(frame, corners))
    if not (top or bottom):
        return corners, "", ""
    batch = np.stack([prepare_character(crop) for crop in top + bottom])
    classes = cnn(batch, training=False).numpy().argmax(axis=1)
    text = "".join(CLASSES[index] for index in classes)
    return corners, text[:len(top)], text[len(top):]

class Controller(Node):
    # connect the driver, clock, cameras, and official score tracker. (initialize)
    def __init__(self, cnn, worker):
        super().__init__("competition_controller")
        self.cnn, self.worker, self.bridge = cnn, worker, CvBridge()
        self.clock_s = self.start_s = self.last_drive = None
        self.ready_after, self.last_score = monotonic() + 1, 0.0
        self.finished = False
        self.job = self.on_read = self.action = None
        self.frames = OrderedDict()
        self.stamps, self.votes, self.sent = {}, {}, {}

        self.velocity = self.create_publisher(Twist, "/cmd_vel", 10)
        self.scores = self.create_publisher(String, "/score_tracker", 10)
        self.create_subscription(Clock, "/clock", self.clock_update, LATEST)
        self.create_subscription(Twist, DRIVE_TOPIC, self.drive, 1)
        self.create_subscription(
                Int32, "/keyboard/keypress", self.keypress, 10
            )
        for side, topic in SIDES.items():
            self.create_subscription(Image, topic, partial(self.receive, side), LATEST)

    # ROS callback: forward the twist commands from the driving model to /cmd_vel, only if:
    # 1. The competition has started
    # 2. The robot hasn't JUST RECENTLY respawned (RESPAWN_PAUSE cooldown has not elapsed)
    def drive(self, cmd):
        self.last_drive = monotonic()
        if self.start_s is not None and not self.finished:
            if self.last_drive >= self.ready_after:
                self.velocity.publish(cmd)
            else:
                self.velocity.publish(Twist())

    # ROS callback: store the newest received image from the given side; store one image at a time per side (msg contains the timestamp)
    def receive(self, side, msg):
        timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
        if timestamp > self.stamps.get(side, -1):
            self.stamps[side], self.frames[side] = timestamp, msg

    # ROS callback: store the latest Gazebo simulation time
    def clock_update(self, msg):
        if not self.finished:
            self.clock_s = msg.clock.sec + msg.clock.nanosec / 1e9

    # ROS callback: pause driving for "RESPAWN_PAUSE" when we press "r" in the sim
    def keypress(self, msg):
        if msg.data in (82, 114):
            self.ready_after = max(
                self.ready_after, monotonic() + RESPAWN_PAUSE
            )
            self.velocity.publish(Twist())
            self.get_logger().info("Respawn detected. Pausing driving.")

    # This function is called REPEATEDLY during the run. It:
    # 1. REPEATEDLY calls read_next() so that images are processed by the cnn IN THE BACKGROUND
    # 2. starts the competition when everything is ready
    # 3. ends the competition if we found all the clues or 240s has elapsed (END_AT)
    # 4. e-stops the robot if we stop receiving driving commands
    def tick(self):
        now = monotonic()
        if self.finished:
            return
        # make sure everything is ready before starting the competition
        if self.start_s is None:
            fresh = (self.clock_s is not None and len(self.stamps) == len(SIDES)
                     and self.clock_s - min(self.stamps.values()) <= STALE_AFTER
                     and self.last_drive is not None and now - self.last_drive <= STALE_AFTER)
            if not fresh or not any(sub.node_name == "ROS_score_tracker_node"
                                    for sub in self.get_subscriptions_info_by_topic("/score_tracker")):
                self.ready_after = now + 1
            elif now >= self.ready_after:
                self.start_s = self.clock_s # record competition start time
                self.frames.clear()
                self.report(0, "NA")
                self.ready_after = self.last_score + SCORE_GAP
                self.get_logger().info("Round started.")
            return
        # total time (240s) has elapsed
        if not 0 <= self.clock_s - self.start_s < END_AT:
            self.finish()
            return
        # stop the driving if driving model stops sending commands
        if self.last_drive is not None and now - self.last_drive > STALE_AFTER:
            self.velocity.publish(Twist())
            self.last_drive = None
        # Start a camera read right away. Collect its result when the tracker is ready.
        if self.job is None or now >= self.last_score + SCORE_GAP:
            self.read_next()
        # end the competition after 8 clues
        if len(self.sent) == len(CATEGORIES):
            self.finish()

    # if background worker thread is done processing image, record results and give him a new image.
    def read_next(self):
        if self.job:
            if not self.job.done():
                return
            job, self.job = self.job, None
            self.record(*job.result())
        if self.frames and not self.finished:
            self.job = self.worker.submit(self.scan, *self.frames.popitem(last=False))

    # call report() if we:
    # 1. see a NEW (unreported) clue message
    # 2. the SAME clueboard message is predicted repeatedly. (tune READS_TO_CONFIRM if needed)
    # 3. the category is one of the eight possibilities in CATEGORIES
    def record(self, side, frame, corners, category, value):
        pair, count = self.votes.get(side, (None, 0))
        count = min(count + 1, READS_TO_CONFIRM) if pair == (category, value) else 1
        if category not in CATEGORIES or not re.fullmatch(r"[A-Z0-9]{1,11}", value):
            count = 0
        self.votes[side] = (category, value), count
        if count == READS_TO_CONFIRM:
            clue_id = CATEGORIES.index(category) + 1
            if clue_id not in self.sent:
                self.report(clue_id, value)
        if self.on_read:
            self.on_read(side, frame, corners, category, value, count)

    # report a found clue to /score_tracker, remember which clues have ALREADY been reported
    def report(self, clue_id, value):
        delay = self.last_score + SCORE_GAP - monotonic()
        if delay > 0:
            sleep(delay)
        self.scores.publish(String(data=f"{TEAM},{PASSWORD},{clue_id},{value}"))
        self.last_score = monotonic()
        if clue_id > 0:
            self.sent[clue_id] = f"{CATEGORIES[clue_id - 1]} = {value}"
            self.get_logger().info(f"Submitted clue {clue_id}: {self.sent[clue_id]}")

    # extract and return the characters on the image collected by the robot (uses read_board(), msg contains the raw image on the given side)
    def scan(self, side, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            return side, frame, *read_board(self.cnn, frame)
        except (CvBridgeError, cv.error) as error:
            self.get_logger().warning(f"{side} image: {error}", throttle_duration_sec=2.0)
            return side, None, None, "", ""

    # Stop the robot, check the last completed camera read, then close the official timer.
    def finish(self):
        if self.finished or self.start_s is None or not rclpy.ok():
            return
        self.finished = True
        self.velocity.publish(Twist())
        try:
            self.read_next()
        finally:
            self.report(-1, "NA")
            self.scores.wait_for_all_acked(Duration(seconds=0.5))
            self.get_logger().info("Round finished.")
    
# manage starting+stopping external processes, like patrick's driving node
def launch(resources, command, **options):
    child = subprocess.Popen(command, start_new_session=True, **options)
    resources.callback(stop_session, child)
    return child


# safely kill external programs
def stop_session(child):
    session = str(child.pid)
    for sig, grace in (("INT", 8), ("TERM", 2), ("KILL", 2)):
        subprocess.run(["pkill", "--signal", sig, "--session", session])
        deadline = monotonic() + grace
        while True:
            states = subprocess.run(["ps", "--sid", session, "-o", "state="], capture_output=True, text=True)
            if all(state in ("Z", "X") for state in states.stdout.split()):  # Already exited.
                child.wait()
                return
            if monotonic() >= deadline or (sig == "INT" and child.poll() is not None):
                break
            sleep(0.1)
    raise RuntimeError(f"Previous launch is still stopping (session {session}).")


# ----- removable: practice display, keyboard controls and simulation restarts -----

# Start a fresh world and show its three cameras, predictions and timer.
# def practice_view(world, node):
#     logs = Path(os.getenv("ROS_HOME", Path.home() / ".ros")) / "log/enph353-practice"
#     logs.mkdir(parents=True, exist_ok=True)
#     simulator = launch(world, ["ros2", "launch", "my_robot_bringup", "my_robot.launch.py"], cwd=logs)
#     window = "Competition practice"
#     camera = {side: np.zeros((200, 300, 3), np.uint8) for side in ("left", "front", "right")}
#     labels = dict.fromkeys(camera, "waiting")
#     front = deque(maxlen=1)
#     node.create_subscription(Image, "/camera/image_raw", lambda msg: front.append(msg), LATEST)
#     cv.namedWindow(window, cv.WINDOW_NORMAL | cv.WINDOW_GUI_NORMAL)
#     cv.resizeWindow(window, 900, 288)

#     def show_read(side, frame, corners, category, value, count):
#         if frame is not None:
#             if corners is not None:
#                 frame = cv.polylines(frame.copy(), [corners], True, (0, 230, 0), 3)
#             camera[side] = cv.resize(frame, (300, 200))
#         labels[side] = f"{category} / {value} [{count}/{READS_TO_CONFIRM}]" if corners is not None else "looking"

#     def refresh():
#         if simulator.poll() is not None:
#             raise RuntimeError("The practice simulator exited.")
#         if front:
#             camera["front"] = cv.resize(node.bridge.imgmsg_to_cv2(front.pop(), "bgr8"), (300, 200))
#             labels["front"] = "driving view"
#         screen = np.zeros((288, 900, 3), np.uint8)
#         screen[:200] = np.hstack(list(camera.values()))
#         for i, side in enumerate(camera):
#             cv.putText(screen, f"{side}: {labels[side]}", (300 * i + 5, 220), 0, 0.46, (255, 255, 255), 1)
#         elapsed = 0 if node.start_s is None else max(0, node.clock_s - node.start_s)
#         state = "finished" if node.finished else ("waiting" if node.start_s is None else "running")
#         status = f"{state}   {elapsed:.1f} s   |   {len(node.sent)}/8 sent   |   R: fresh run   Q: quit"
#         last = next(reversed(node.sent.values()), "--")
#         cv.putText(screen, status, (5, 249), 0, 0.60, (0, 230, 255), 1)
#         cv.putText(screen, f"Last sent: {last}    |    Points in FIZZ SCORE TRACKER",
#                    (5, 277), 0, 0.60, (255, 255, 255), 1, cv.LINE_AA)
#         cv.imshow(window, screen)
#         key = chr(cv.waitKey(1) & 255).lower()
#         node.action = {"r": "restart", "q": "quit", "\x1b": "quit"}.get(key)

#     node.on_read = show_read
#     node.create_timer(0.1, refresh)


# if __name__ == "__main__" and "--test" in sys.argv[1:]:
#     sys.argv.remove("--test")
#     os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
#     os.environ["ROS_DOMAIN_ID"] = os.getenv("ENPH353_TEST_DOMAIN", str(1 + os.getpid() % 100))
#     os.environ["GZ_PARTITION"] = f"enph353-practice-{os.uname().nodename}-{os.getpid()}"
#     try:
#         main(practice_view)
#     finally:
#         cv.destroyAllWindows()
#     sys.exit(0)
# ----- end removable section -----

if __name__ == "__main__":
    main()

