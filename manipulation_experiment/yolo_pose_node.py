import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2

# Import the estimator class from the utils module
from yolo_detector.utils.yolo_pose import YoloPoseEstimator

from geometry_msgs.msg import Pose
from scipy.spatial.transform import Rotation

class YoloPoseNode(Node):
    def __init__(self):
        super().__init__('yolo_pose_node')
        
        # Initialize CvBridge and YOLO Estimator
        self.bridge = CvBridge()
        model_path = '/home/ubuntu/ros2_ws/src/yolo_detector/checkpoints/best.pt'
        calib_file_path = '/home/ubuntu/ros2_ws/src/manipulation_experiment/resources/camera_calibration.npz'
        self.estimator = YoloPoseEstimator(model_path=model_path, calib_file_path=calib_file_path)
        
        # Subscriber for the RealSense camera image topic
        self.subscription = self.create_subscription(
            Image,
            '/depth_cam/rgb/image_raw',
            self.image_callback,
            10)
            
        # Publisher for the processed image (optional, for visualization in RViz)
        self.publisher = self.create_publisher(Image, '/yolo_detector/pose_image', 10)
        self.pose_publisher = self.create_publisher(Pose, '/yolo_detector/cube_pose', 10)
        self.get_logger().info("YOLO Pose Estimation Node has been started.")

    def image_callback(self, msg):
        try:
            # Convert ROS Image message to OpenCV format
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            
            # Process the frame using the existing method
            drawn_image, detected_objects = self.estimator.process_and_draw_cube_3d(cv_image)
            
            # Publish the result for monitoring
            result_msg = self.bridge.cv2_to_imgmsg(drawn_image, "bgr8")
            self.publisher.publish(result_msg)
            
            # TODO: Publish the 3D coordinates (rvec, tvec) to a custom topic or service
            if detected_objects:
                # Fetch the first detected object from the dictionary's values
                target = list(detected_objects.values())[0]
                
                # Access attributes using dot notation, not dictionary keys
                tvec = target.tvec.flatten()
                rvec = target.rvec.flatten()

                pose_msg = Pose()
                
                # XYZ setting (Translation)
                pose_msg.position.x = float(tvec[0])
                pose_msg.position.y = float(tvec[1])
                pose_msg.position.z = float(tvec[2])
                
                # rvec to Quaternion
                quat = Rotation.from_rotvec(rvec).as_quat() # [x, y, z, w]
                pose_msg.orientation.x = float(quat[0])
                pose_msg.orientation.y = float(quat[1])
                pose_msg.orientation.z = float(quat[2])
                pose_msg.orientation.w = float(quat[3])

                self.pose_publisher.publish(pose_msg)
            
        except Exception as e:
            self.get_logger().error(f"Failed to process image: {e}")

def main(args=None):
    rclpy.init(args=args)
    node = YoloPoseNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
