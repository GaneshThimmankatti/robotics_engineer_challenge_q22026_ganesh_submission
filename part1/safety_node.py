import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Float32
from sensor_msgs.msg import Image
import numpy as np
import cv2

from safety_core import SafetyCore


class SafetyNode(Node):
    def __init__(self):
        super().__init__('safety_backend')

        self.pub_state = self.create_publisher(String, '/safety/state', 10)
        self.pub_vf = self.create_publisher(Float32, '/safety/velocity_factor', 10)
        self.pub_image = self.create_publisher(Image, '/safety/head_color', 10)

        self.core = SafetyCore()
        self.get_logger().info('SafetyCore ready — starting 30 Hz loop')

        self.create_timer(1 / 30, self.tick)

    def tick(self):
        d = self.core.compute_safety()

        self.pub_state.publish(String(data=d['state']))
        self.pub_vf.publish(Float32(data=float(d['velocity_factor'])))

        if d['frame'] is not None:
            self.pub_image.publish(self._to_image_msg(d['frame']))

        dist_str = f"{d['dist']:.2f} m" if d['dist'] is not None else 'no human'
        reason = f"  ({d['reason']})" if 'reason' in d else ''
        self.get_logger().info(
            f"[{d['state']:8s}]  vf={d['velocity_factor']:.2f}  dist={dist_str}{reason}"
        )

    def _to_image_msg(self, frame: np.ndarray) -> Image:
        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'head_link3'
        msg.height, msg.width = frame.shape[:2]
        msg.encoding = 'bgr8'
        msg.step = msg.width * 3
        msg.data = frame.tobytes()
        return msg

    def destroy_node(self):
        self.core.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = SafetyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
