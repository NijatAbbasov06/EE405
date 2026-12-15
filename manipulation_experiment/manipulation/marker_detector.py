import os
import cv2
import numpy as np

########################################################################################
## MEASURE IN LAB: edge length of the BLACK ArUco square on the block, in METERS.
## (outer edge of the black border, not the whole block face). 2 cm -> 0.02
## Every distance (incl. height of the block) scales with this number!
MARKER_SIZE_M = 0.02
## ArUco dictionary used for the blocks (red=1, blue=6, green=7 are all in 4x4_50)
ARUCO_DICT = cv2.aruco.DICT_4X4_50
########################################################################################

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class MarkerDetectionResult:
    """
    dataclass for holding the detection result of a single ArUco marker.

    Attributes:
        corners (np.ndarray): The 4 corner coordinates of the marker (array of shape (4, 2)).
        rvec (np.ndarray): The rotation vector of the marker (array of size 3).
        tvec (np.ndarray): The translation vector of the marker (array of size 3).
    """
    corners: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray

    def __init__(self, rvec, tvec, corners=None):
        self.corners = corners
        self.rvec = rvec
        self.tvec = tvec

    def check_validity(self):
        if self.corners.shape != (4, 2):
            raise ValueError(f"Invalid corners shape: {self.corners.shape}, expected (4, 2)")
        if self.rvec.shape != (3,):
            raise ValueError(f"Invalid rvec shape: {self.rvec.shape}, expected (3,)")
        if self.tvec.shape != (3,):
            raise ValueError(f"Invalid tvec shape: {self.tvec.shape}, expected (3,)")

    def T_cam_marker(self):
        """4x4 pose of the marker frame in the camera (optical) frame."""
        T = np.eye(4)
        T[:3, :3], _ = cv2.Rodrigues(self.rvec.reshape(3, 1))
        T[:3, 3] = self.tvec
        return T

# aruco
class MarkerDetector():
    def __init__(self, calib_file_path='resources/camera_calibration.npz'):
        self.marker_size = MARKER_SIZE_M

        ## Load camera calibration parameters
        ## (also works when the script is not started from the project root)
        if not os.path.exists(calib_file_path):
            alt = os.path.join(_PROJECT_ROOT, calib_file_path)
            if os.path.exists(alt):
                calib_file_path = alt
        if not os.path.exists(calib_file_path):
            raise FileNotFoundError(f"Calibration file {calib_file_path} not found. Please run camera calibration first.")
            exit(-1)
        else:
            with np.load(calib_file_path) as X:
                self.camera_intrinsic, self.dist_coeffs = [X[i] for i in ('mtx','dist')]

        print("Camera intrinsic:\n", self.camera_intrinsic)
        print("Distortion coeffs: \n", self.dist_coeffs.ravel())
        print(f"Marker size: {self.marker_size} m")

        self._detector = None   # created lazily (works with OpenCV < 4.7 and >= 4.7)

    def draw_marker(self, image, result: MarkerDetectionResult):
        '''
        Draw the detected marker and its pose axes on the image.
        Args:
            image: cv2 image.
            result: MarkerDetectionResult object containing corners, rvec, tvec.
        Returns:
            image with drawn marker and axes.
        '''
        result.check_validity()
        rvec, tvec, corner = result.rvec, result.tvec, result.corners

        # Draw the marker's bounding box
        (topLeft, topRight, bottomRight, bottomLeft) = corner
        topRightPoint = (int(topRight[0]), int(topRight[1]))
        topLeftPoint = (int(topLeft[0]), int(topLeft[1]))
        bottomRightPoint = (int(bottomRight[0]), int(bottomRight[1]))
        bottomLeftPoint = (int(bottomLeft[0]), int(bottomLeft[1]))

        cv2.circle(image, topLeftPoint, 4, (255,0,0), -1)
        cv2.circle(image, topRightPoint, 4, (255,0,0), -1)
        cv2.circle(image, bottomRightPoint, 4, (255,0,0), -1)
        cv2.circle(image, bottomLeftPoint, 4, (255,0,0), -1)

        cv2.drawFrameAxes(
            image, self.camera_intrinsic, self.dist_coeffs,
            rvec, tvec, self.marker_size/2)
        return image

    # ------------------------------------------------------------------ helpers
    def _detect_corners(self, gray):
        """Returns (corners_list, ids) for both new (>=4.7) and old OpenCV aruco API."""
        aruco = cv2.aruco
        if self._detector is None:
            aruco_dict = aruco.getPredefinedDictionary(ARUCO_DICT)
            if hasattr(aruco, "ArucoDetector"):                      # OpenCV >= 4.7
                params = aruco.DetectorParameters()
                params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
                det = aruco.ArucoDetector(aruco_dict, params)
                self._detector = lambda img: det.detectMarkers(img)[:2]
            else:                                                     # OpenCV < 4.7
                params = aruco.DetectorParameters_create()
                params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
                self._detector = lambda img: aruco.detectMarkers(img, aruco_dict, parameters=params)[:2]
        return self._detector(gray)

    def _solve_pose(self, img_pts):
        """PnP for one square marker. img_pts: (4,2) in ArUco order TL, TR, BR, BL."""
        s = self.marker_size / 2.0
        # marker frame: origin at center, x right, y up, z out of the marker (same as OpenCV)
        obj_pts = np.array([[-s,  s, 0], [ s,  s, 0], [ s, -s, 0], [-s, -s, 0]], dtype=np.float64)
        img_pts = img_pts.reshape(4, 1, 2).astype(np.float64)
        flag = getattr(cv2, "SOLVEPNP_IPPE_SQUARE", cv2.SOLVEPNP_ITERATIVE)
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, self.camera_intrinsic, self.dist_coeffs, flags=flag)
        if not ok:
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, self.camera_intrinsic, self.dist_coeffs,
                                          flags=cv2.SOLVEPNP_ITERATIVE)
        return ok, rvec, tvec

    def detect_markers_with_pose(self, rgb_image) -> dict[int, MarkerDetectionResult]:
        """
        Detect ArUco markers in the given RGB image and estimate their poses.
        Args:
            rgb_image: cv2 image.
        Returns:
            dict[int, MarkerDetectionResult]: A dictionary mapping marker IDs to their detection results.
                {marker_id: MarkerDetectionResult, ...}
        """

        ## NOTE: You may need to adjust the dictionary type.  -> ARUCO_DICT at the top of this file

        #####
        ## TODO : Implement ArUco marker detection and pose estimation.
        ## You may use cv2.aruco module for this purpose.

        detected_data: dict[int, MarkerDetectionResult] = {}
        if rgb_image is None:
            return detected_data

        gray = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2GRAY) if rgb_image.ndim == 3 else rgb_image
        corners_list, ids = self._detect_corners(gray)
        if ids is None or len(ids) == 0:
            return detected_data

        best_area = {}
        for c, mid in zip(corners_list, ids.flatten()):
            pts = np.asarray(c, dtype=np.float64).reshape(4, 2)
            ok, rvec, tvec = self._solve_pose(pts)
            if not ok:
                continue
            area = cv2.contourArea(pts.astype(np.float32))
            mid = int(mid)
            # same ID seen twice (e.g. two faces of one block) -> keep the biggest one
            if mid in best_area and best_area[mid] >= area:
                continue
            best_area[mid] = area
            detected_data[mid] = MarkerDetectionResult(
                rvec=np.asarray(rvec, dtype=np.float64).reshape(3),
                tvec=np.asarray(tvec, dtype=np.float64).reshape(3),
                corners=pts)

        #####

        return detected_data
