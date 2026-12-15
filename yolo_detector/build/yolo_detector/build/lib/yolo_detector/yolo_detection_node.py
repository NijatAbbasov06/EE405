import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
from ultralytics import YOLO

class YoloDetectionNode(Node):
    def __init__(self):
        super().__init__('yolo_detection_node')
        
        # Initialize CvBridge for converting ROS images to OpenCV format
        self.bridge = CvBridge()
        
        # Load the custom trained YOLO model for RGB cubes
        # Make sure 'best.pt' is in the workspace or provide the absolute path
        model_path = '/home/ubuntu/ros2_ws/src/yolo_detector/checkpoints/yolov8s.pt'
        self.model = YOLO(model_path) 
        
        # Subscriber for the RealSense camera image topic
        self.subscription = self.create_subscription(
            Image,
            '/depth_cam/rgb/image_raw',
            self.image_callback,
            10)
            
        # Publisher for the annotated image to visualize in RViz
        self.publisher = self.create_publisher(Image, '/yolo_detector/detection_image', 10)
        self.get_logger().info("YOLO Detection Node has been started.")

    def image_callback(self, msg):
        try:
            # Convert ROS Image message to OpenCV format (BGR8)
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            
            # Run YOLOv8 object detection inference without verbose logging
            results = self.model(cv_image, verbose=False)
            
            # Draw bounding boxes, confidence scores, and class labels on the image
            if len(results) > 0:
                drawn_image = results[0].plot()
            else:
                drawn_image = cv_image.copy()
                
            # Convert the annotated OpenCV image back to a ROS Image message
            result_msg = self.bridge.cv2_to_imgmsg(drawn_image, "bgr8")
            
            # Publish the result
            self.publisher.publish(result_msg)
            
            # Extract bounding box coordinates (xyxy) and class IDs,
            # then publish them via a custom ROS message or Service for the LLM Planner
            
        except Exception as e:
            self.get_logger().error(f"Failed to process image: {e}")

def main(args=None):
    rclpy.init(args=args)
    node = YoloDetectionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
