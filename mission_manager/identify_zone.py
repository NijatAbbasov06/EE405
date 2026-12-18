#!/usr/bin/env python3

import argparse
import json
import time
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


ROOT = Path.home() / "ros2_ws/src/mission_manager"
REF_DIR = ROOT / "zone_refs"
PICTURES = {"apple", "bicycle", "bird", "cat", "cow", "dog", "horse", "plane", "zebra"}
MIN_VOTES = 1  # frames (of --frames) that must agree before a label is accepted


class Camera(Node):
    def __init__(self, context=None):
        super().__init__("zone_identification", context=context)
        self.bridge = CvBridge()
        self.frame = None
        self.sequence = 0

        self.sub = self.create_subscription(
            Image,
            "/depth_cam/rgb/image_raw",
            self.callback,
            qos_profile_sensor_data
        )

    def callback(self, msg):
        self.frame = self.bridge.imgmsg_to_cv2(
            msg, desired_encoding="bgr8"
        )
        self.sequence += 1


class ZoneRecognizer:
    def __init__(self):
        self.sift = cv2.SIFT_create(nfeatures=1800)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.references = []

        for path in sorted(REF_DIR.glob("*")):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            if path.stem.lower() not in PICTURES:
                continue

            img = cv2.imread(str(path))
            if img is None:
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            kp, des = self.sift.detectAndCompute(gray, None)

            if des is None or len(kp) < 8:
                print(f"WARNING: Few features in {path.name}")
                continue

            self.references.append({
                "name": path.stem.lower(),
                "image": img,
                "keypoints": kp,
                "descriptors": des
            })

        print("\n========== REFERENCE IMAGES ==========")
        for ref in self.references:
            print(
                f"{ref['name']}: "
                f"{len(ref['keypoints'])} keypoints"
            )

        if not self.references:
            raise RuntimeError("No usable reference images found")

    def recognize(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp_scene, des_scene = self.sift.detectAndCompute(gray, None)

        if des_scene is None or len(kp_scene) < 8:
            return None

        candidates = []

        for ref in self.references:
            matches = self.matcher.knnMatch(
                ref["descriptors"], des_scene, k=2
            )

            good = [
                m for pair in matches
                if len(pair) == 2
                for m, n in [pair]
                if m.distance < 0.75 * n.distance
            ]

            if len(good) < 8:
                continue

            src = np.float32([
                ref["keypoints"][m.queryIdx].pt
                for m in good
            ]).reshape(-1, 1, 2)

            dst = np.float32([
                kp_scene[m.trainIdx].pt
                for m in good
            ]).reshape(-1, 1, 2)

            H, mask = cv2.findHomography(
                src, dst, cv2.RANSAC, 4.0
            )

            if H is None or mask is None:
                continue

            inliers = int(mask.sum())
            ratio = inliers / len(good)

            if inliers < 8 or ratio < 0.45:
                continue

            h, w = ref["image"].shape[:2]

            corners = np.float32([
                [0, 0],
                [w-1, 0],
                [w-1, h-1],
                [0, h-1]
            ]).reshape(-1, 1, 2)

            projected = cv2.perspectiveTransform(
                corners, H
            ).reshape(4, 2)

            if not np.all(np.isfinite(projected)):
                continue

            poly = projected.astype(np.float32).reshape(-1, 1, 2)
            area = abs(cv2.contourArea(poly))
            scene_area = frame.shape[0] * frame.shape[1]

            if not cv2.isContourConvex(poly.astype(np.int32)):
                continue
            if area < 0.002 * scene_area or area > scene_area:
                continue

            score = inliers * ratio

            candidates.append({
                "label": ref["name"],
                "score": float(score),
                "inliers": inliers,
                "ratio": float(ratio),
                "polygon": projected
            })

        if not candidates:
            return None

        candidates.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        best = candidates[0]

        # Reject ambiguous matches between different labels.
        others = [
            c for c in candidates[1:]
            if c["label"] != best["label"]
        ]
        if others and best["score"] < 1.25 * others[0]["score"]:
            return None

        return best


_recognizer = []


def recognizer():
    """SIFT features of the 9 reference pictures, computed once per process."""
    if not _recognizer:
        _recognizer.append(ZoneRecognizer())
    return _recognizer[0]


def identify(waypoint, frames=12):
    """main() for the mission scan, in this process: own ROS context, cached references. Returns the result."""
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.signals import SignalHandlerOptions

    rec = recognizer()
    context = Context()
    rclpy.init(args=[], context=context, signal_handler_options=SignalHandlerOptions.NO)
    camera = Camera(context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(camera)
    votes, observations, latest_debug = [], [], None
    last_sequence, last_sample = -1, 0.0
    try:
        deadline = time.monotonic() + 60
        while context.ok() and len(observations) < frames and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.1)
            if camera.frame is None or camera.sequence == last_sequence:
                continue
            if time.monotonic() - last_sample < 0.3:
                continue
            last_sequence, last_sample = camera.sequence, time.monotonic()
            frame = camera.frame.copy()
            result = rec.recognize(frame)
            latest_debug = frame
            if result is None:
                observations.append(None)
                print(f"Frame {len(observations)}: UNKNOWN", flush=True)
                continue
            label = result["label"]
            votes.append(label)
            observations.append(label)
            latest_debug = frame.copy()
            cv2.polylines(latest_debug, [np.rint(result["polygon"]).astype(np.int32)], True, (0, 255, 0), 2)
            cv2.putText(latest_debug, label, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            print(f"Frame {len(observations)}: {label} | inliers={result['inliers']} | "
                  f"score={result['score']:.1f}", flush=True)
    finally:
        executor.shutdown()
        camera.destroy_node()
        rclpy.try_shutdown(context=context)

    if not observations:
        raise RuntimeError("No camera images received. Check camera node.")

    counts = Counter(votes)
    leaders = counts.most_common(2)
    best_label, best_count = leaders[0] if leaders else (None, 0)
    agreement = best_count / len(votes) if votes else 0.0
    recognized = bool(leaders) and best_count >= MIN_VOTES and (
        len(leaders) == 1 or best_count > leaders[1][1]
    )
    result = {
        "waypoint": waypoint,
        "status": "recognized" if recognized else "uncertain",
        "label": best_label if recognized else None,
        "vote_agreement": round(agreement, 3),
        "frames": len(observations),
        "votes": dict(counts),
    }
    (Path.home() / f"zone_{waypoint}_result.json").write_text(json.dumps(result, indent=2))
    if latest_debug is not None:
        cv2.imwrite(str(Path.home() / f"zone_{waypoint}_debug.jpg"), latest_debug)
    print(f"Zone {waypoint}: {json.dumps(result)}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--waypoint", choices=["A", "B", "C"],
        default="A"
    )
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--result-only", action="store_true")
    args = parser.parse_args()

    recognizer = ZoneRecognizer()

    rclpy.init()
    camera = Camera()

    votes = []
    observations = []
    latest_debug = None
    last_sequence = -1
    last_sample = 0.0

    print("\nWaiting for camera images...")

    try:
        deadline = time.monotonic() + 60

        while (
            rclpy.ok()
            and len(observations) < args.frames
            and time.monotonic() < deadline
        ):
            rclpy.spin_once(camera, timeout_sec=0.1)

            if camera.frame is None:
                continue

            if camera.sequence == last_sequence:
                continue

            if time.monotonic() - last_sample < 0.3:
                continue

            last_sequence = camera.sequence
            last_sample = time.monotonic()

            frame = camera.frame.copy()
            result = recognizer.recognize(frame)

            debug = frame.copy()

            if result is None:
                print(f"Frame {len(observations)+1}: UNKNOWN")
                observations.append(None)
            else:
                label = result["label"]
                votes.append(label)
                observations.append(label)

                polygon = np.rint(
                    result["polygon"]
                ).astype(np.int32)

                cv2.polylines(
                    debug, [polygon], True, (0, 255, 0), 2
                )

                cv2.putText(
                    debug, label,
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2
                )

                print(
                    f"Frame {len(observations)}: "
                    f"{label} | "
                    f"inliers={result['inliers']} | "
                    f"score={result['score']:.1f}"
                )

            latest_debug = debug

        if not observations:
            raise RuntimeError(
                "No camera images received. Check camera node."
            )

        counts = Counter(votes)
        leaders = counts.most_common(2)
        best_label, best_count = leaders[0] if leaders else (None, 0)

        # Unknown frames abstain. Retry if two picture labels tie.
        agreement = best_count / len(votes) if votes else 0.0
        recognized = bool(leaders) and best_count >= MIN_VOTES and (
            len(leaders) == 1 or best_count > leaders[1][1]
        )

        result = {
            "waypoint": args.waypoint,
            "status": "recognized" if recognized else "uncertain",
            "label": best_label if recognized else None,
            "vote_agreement": round(agreement, 3),
            "frames": len(observations),
            "votes": dict(counts)
        }

        output = Path.home() / f"zone_{args.waypoint}_result.json"
        output.write_text(json.dumps(result, indent=2))

        if latest_debug is not None:
            cv2.imwrite(
                str(Path.home() / f"zone_{args.waypoint}_debug.jpg"),
                latest_debug
            )

        if recognized and not args.result_only:
            map_path = ROOT / "zone_map.json"

            zone_map = (
                json.loads(map_path.read_text())
                if map_path.exists()
                else {"zones": {}}
            )

            zone_map.setdefault("zones", {})[args.waypoint] = {
                "label": best_label,
                "vote_agreement": round(agreement, 3)
            }

            map_path.write_text(
                json.dumps(zone_map, indent=2)
            )

        print("\n========== ZONE IDENTIFICATION ==========")
        print(json.dumps(result, indent=2))
        print("\nNo robot movements commanded.")

    finally:
        camera.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
