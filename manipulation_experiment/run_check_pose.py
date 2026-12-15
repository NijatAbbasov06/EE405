"""Lab sanity check BEFORE grasping: arm goes to the observation pose and prints every
visible block's position in the robot frame (x forward, y left, z up). Put a block at a
known spot (measure with a ruler from the arm base) and compare. Ctrl+C to stop."""
import time
import numpy as np
import rclpy
from manipulation.grasping import GraspingNode, Q_OBS

def main():
    node = GraspingNode("check_pose")
    try:
        node.move_to(Q_OBS)
        while True:
            q = node.get_joint_positions()
            dets = node.get_detected_markers()
            for mid, r in sorted(dets.items()):
                T = node.get_block_pose(r, q)
                yaw = np.degrees(np.arctan2(T[1, 0], T[0, 0]))
                print(f"id {mid}: x={T[0,3]:+.3f}  y={T[1,3]:+.3f}  z={T[2,3]:+.3f} m  "
                      f"yaw={yaw:+.0f} deg  facing-up={T[2,2]:.2f}  cam-dist={r.tvec[2]:.3f} m")
            time.sleep(0.3)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
