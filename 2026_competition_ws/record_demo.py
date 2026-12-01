import csv
import time
import queue
import threading
from pathlib import Path

import cv2
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge

from rclpy.duration import Duration
from rclpy.signals import SignalHandlerOptions



class DataRecorder(Node):

    def __init__(self):
        super().__init__("data_recorder")

        # Create a unique directory for this recording
        episode = time.strftime("episode_%Y%m%d_%H%M%S")

        self.directory = (
            Path.home() / "DaggerNew" / "validation" / episode
        )

        self.image_directory = self.directory / "images"
        self.image_directory.mkdir(parents=True)

        self.bridge = CvBridge()

        # Latest recorded driving command
        self.linear = 0.0
        self.angular = 0.0
        self.last_cmd_time = None

        self.frame_count = 0
        self.saved_count = 0
        self.dropped_count = 0

        # Keep image processing out of the ROS callback
        self.image_queue = queue.Queue(maxsize=200)

        # CSV files
        self.image_file = open(
            self.directory / "images.csv", "w", newline=""
        )

        self.command_file = open(
            self.directory / "commands.csv", "w", newline=""
        )

        self.image_writer = csv.writer(self.image_file)
        self.command_writer = csv.writer(self.command_file)

        self.image_writer.writerow([
            "filename",
            "image_stamp_ns",
            "receive_time_ns",
            "linear",
            "angular",
            "last_command_time_ns"
        ])

        self.command_writer.writerow([
            "receive_time_ns",
            "linear",
            "angular"
        ])

        # ROS subscriptions
        self.create_subscription(
            Image,
            "/camera/image_raw",
            self.image_callback,
            qos_profile_sensor_data
        )

        self.create_subscription(
            Twist,
            "/cmd_vel",
            self.command_callback,
            10
        )

        # Background image writer
        self.worker = threading.Thread(
            target=self.save_images
        )
        self.worker.start()

        self.get_logger().info(
            f"Recording to {self.directory}"
        )

    def command_callback(self, msg):

        t = time.monotonic_ns()

        self.linear = msg.linear.x
        self.angular = msg.angular.z
        self.last_cmd_time = t

        # Preserve every received command
        self.command_writer.writerow([
            t,
            self.linear,
            self.angular
        ])

    def image_callback(self, msg):

        # Don't record until teleop has sent a command
        if self.last_cmd_time is None:
            return

        receive_time = time.monotonic_ns()

        # Timestamp supplied by the camera
        image_stamp = (
            msg.header.stamp.sec * 1_000_000_000
            + msg.header.stamp.nanosec
        )

        filename = f"{self.frame_count:06d}.jpg"
        self.frame_count += 1

        data = (
            msg,
            filename,
            image_stamp,
            receive_time,
            self.linear,
            self.angular,
            self.last_cmd_time
        )

        try:
            self.image_queue.put_nowait(data)
        except queue.Full:
            self.dropped_count += 1

    def save_images(self):

        while True:

            data = self.image_queue.get()

            if data is None:
                self.image_queue.task_done()
                break

            (
                msg,
                filename,
                image_stamp,
                receive_time,
                linear,
                angular,
                command_time
            ) = data

            try:
                # Convert ROS image to OpenCV
                image = self.bridge.imgmsg_to_cv2(
                    msg,
                    desired_encoding="bgr8"
                )

                # Save compressed JPEG
                success = cv2.imwrite(
                    str(self.image_directory / filename),
                    image,
                    [cv2.IMWRITE_JPEG_QUALITY, 80]
                )

                if not success:
                    raise RuntimeError("JPEG write failed")

                # Save corresponding metadata
                self.image_writer.writerow([
                    filename,
                    image_stamp,
                    receive_time,
                    linear,
                    angular,
                    command_time
                ])

                self.saved_count += 1

                if self.saved_count % 100 == 0:
                    print(
                        f"Saved: {self.saved_count}, "
                        f"Dropped: {self.dropped_count}"
                    )

            except Exception as e:
                self.get_logger().error(
                    f"Failed to save {filename}: {e}"
                )

            finally:
                self.image_queue.task_done()

    def stop(self):

        # Finish saving queued images
        self.image_queue.put(None)
        self.worker.join()

        self.image_file.close()
        self.command_file.close()

        print(f"\nImages saved: {self.saved_count}")
        print(f"Frames dropped by recorder: {self.dropped_count}")
        print(f"Dataset: {self.directory}")


def main():

    rclpy.init()

    node = DataRecorder()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if rclpy.ok():
                node.publisher.publish(Twist())
                node.publisher.wait_for_all_acked(Duration(seconds=0.5))
        finally:
            node.stop()
            node.destroy_node()



if __name__ == "__main__":
    main()
