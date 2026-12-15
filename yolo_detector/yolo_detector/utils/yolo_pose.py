import cv2
import numpy as np
from ultralytics import YOLO
# Import the existing object to ensure compatibility with GraspingNode
from .marker_detector import MarkerDetectionResult

class YoloPoseEstimator:
    def __init__(self, model_path='yolov8s-pose.pt', calib_file_path='camera_calibration.npz'):
        # Load the YOLOv8 pose estimation model
        self.model = YOLO(model_path)
        
        # Define the 3D coordinates of the target object (3cm x 3cm block)
        # 3cm = 0.03m. Half of 3cm is 0.015m.
        self.object_3d_points = np.array([
            [-0.015,  0.015, 0.0], # Top-Left (Pt1)
            [ 0.015,  0.015, 0.0], # Top-Right (Pt2)
            [ 0.015, -0.015, 0.0], # Bottom-Right (Pt3)
            [-0.015, -0.015, 0.0]  # Bottom-Left (Pt4)
        ], dtype=np.float32)

        try:
            calib_data = np.load(calib_file_path)
            
            # Using standard OpenCV calibration keys ('mtx', 'dist')
            # Modify these keys if your calibration script used different ones
            self.camera_matrix = calib_data['mtx']
            self.dist_coeffs = calib_data['dist']
            print(f"[INFO] Successfully loaded calibration data from: {calib_file_path}")
            
        except FileNotFoundError:
            print(f"[ERROR] Calibration file not found: {calib_file_path}. Please check the path!")
            
            # Fallback to default/dummy intrinsic parameters if the file is missing
            self.camera_matrix = np.array([
                [600.0, 0.0, 320.0], 
                [0.0, 600.0, 240.0], 
                [0.0, 0.0, 1.0]
            ], dtype=np.float32)
            self.dist_coeffs = np.zeros((4, 1))

    def process_and_draw_cube_3d(self, frame):
        """
        Run pose estimation, solve PnP, draw 3D axes, and return compatible dict.
        """
        results = self.model(frame, verbose=False)
        detected_objects = {}
        target_id = 1 # Assuming a single target object for now
        drawn_image = frame.copy()
        
        if len(results) > 0 and results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
            # Extract 2D keypoints
            keypoints_2d = results[0].keypoints.xy[0].cpu().numpy()
            
            # Ensure at least 4 keypoints are available for PnP
            if len(keypoints_2d) >= 4:
                image_points = np.array(keypoints_2d[:4], dtype=np.float32)
                
                # Calculate SE(3) using OpenCV solvePnP
                success, rvec, tvec = cv2.solvePnP(self.object_3d_points, image_points, self.camera_matrix, self.dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                
                if success:
                    # Draw 3D coordinate axes (length: 5cm)
                    cv2.drawFrameAxes(drawn_image, self.camera_matrix, self.dist_coeffs, rvec, tvec, 0.05, 3)
                    
                    # Wrap the result into the compatibility object
                    detected_objects[target_id] = MarkerDetectionResult(corners=image_points, rvec=rvec, tvec=tvec)
                    
        return drawn_image, detected_objects
        
    def process_and_draw_cube_2d(self, frame):
        """
        Detects custom cube keypoints (4 points) and draws them explicitly for verification.
        Maintains return type compatibility with the existing ROS 2 node structure.
        """
        # Run YOLO inference without verbose logging
        results = self.model(frame, verbose=False)
        
        # Empty dictionary to maintain compatibility with the original unpacking logic
        detected_objects = {}
        drawn_image = frame.copy()
        
        # Check if any object is detected in the frame
        if len(results) > 0 and results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
            # Draw bounding boxes and hide default YOLO keypoints and lines
            drawn_image = results[0].plot(boxes=True, kpt_radius=0, kpt_line=False)
            
            # Extract the raw 2D coordinates of the keypoints
            keypoints_2d = results[0].keypoints.xy[0].cpu().numpy()
            
            # Colors for 4 keypoints (BGR format: Red, Green, Blue, Yellow)
            # Differentiating colors helps verify the correct order of point detection
            colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]
            
            # Ensure at least 4 keypoints are available
            if len(keypoints_2d) >= 4:
                for i in range(4):
                    x, y = int(keypoints_2d[i][0]), int(keypoints_2d[i][1])
                    
                    # Ensure the point is actually detected (not 0,0)
                    if x > 0 and y > 0:
                        # Draw a solid circle at the keypoint
                        cv2.circle(drawn_image, (x, y), 5, colors[i], -1)
                        
                        # Add text label (Pt1, Pt2, Pt3, Pt4) to verify ordering
                        cv2.putText(drawn_image, f"Pt{i+1}", (x + 10, y - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[i], 2)
            
            # Display a custom text indicating cube tracker is active
            cv2.putText(drawn_image, "Cube 2D Tracker Active", (20, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                        
        return drawn_image, detected_objects
