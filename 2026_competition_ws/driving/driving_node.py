import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import torch
import torch.nn as nn
import numpy as np
from PIL import Image as PILImage
from pathlib import Path
from geometry_msgs.msg import Twist

class DrivingModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 6)),
            nn.Flatten(),
            nn.Linear(64 * 4 * 6, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, X):
        return self.network(X)


class DrivingNode(Node):

    def __init__(self):
        super().__init__("driving_node")
        self.publisher = self.create_publisher(Twist, "/cmd_vel", 10)


        self.bridge = CvBridge()

        # Load trained weights
        self.model = DrivingModel()

        model_path = Path(__file__).parent / "driving_model.pth"

        self.model.load_state_dict(
            torch.load(model_path, map_location="cpu", weights_only=True)
        )

        self.model.eval()

        # Subscribe to camera
        self.create_subscription(
            Image,
            "/camera/image_raw",
            self.image_callback,
            qos_profile_sensor_data
        )

    def image_callback(self, msg):

        # Match training preprocessing
        image = self.bridge.imgmsg_to_cv2(
            msg, desired_encoding="rgb8"
        )

        image = PILImage.fromarray(image).resize((180, 120))

        X = torch.from_numpy(np.array(image)).float() / 255.0
        X = X.permute(2, 0, 1).unsqueeze(0)

        # Run inference
        with torch.no_grad():
            prediction = self.model(X)

        linear, angular = prediction[0].tolist()

        self.get_logger().info(
            f"Linear: {linear:.3f}, Angular: {angular:.3f}"
        )

        cmd = Twist()

        cmd.linear.x = float(np.clip(linear, 0.0, 0.5))
        cmd.angular.z = float(np.clip(angular, -1.0, 1.0))

        self.publisher.publish(cmd)


def main():
    rclpy.init()
    node = DrivingNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()