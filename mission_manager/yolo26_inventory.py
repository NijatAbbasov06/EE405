"""Read live YOLO26 cube and fixture observations for the current waypoint."""

from pathlib import Path
from time import monotonic

from mission_config import CFG   # settings: mission_config.yaml
MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "yolo_detector/checkpoints" / CFG["models"]["yolo"]
)
CAMERA_TOPIC = "/depth_cam/rgb/image_raw"
LABELS = {
    "cube_red": "red_cube",
    "cube_green": "green_cube",
    "cube_blue": "blue_cube",
    "chair": "chair",
    "button": "red_button",
    "hole": "hole",
}
FIXTURES = ("chair", "red_button", "hole")


def waypoint_records(result, frame):
    model_names = result.names.values() if isinstance(result.names, dict) else result.names
    if set(model_names) != set(LABELS):
        raise RuntimeError(f"Unexpected YOLO26 classes: {result.names}")

    cubes, objects = [], []
    for box in result.boxes:
        class_id = int(box.cls.item())
        model_class = result.names[class_id]
        label = LABELS[model_class]
        record = {
            "label": label,
            "class_id": class_id,
            "model_class": model_class,
            "bbox": [round(value, 1) for value in box.xyxy[0].tolist()],
            "confidence": round(float(box.conf.item()), 3),
        }
        (objects if label in FIXTURES else cubes).append(record)

    ids = [record["label"] for record in cubes]
    return {
        "cubes": ids,
        "cubes_observed": len(ids) == len(set(ids)),
        "cube_detections": cubes,
        "object_detections": objects,
        "cube_frame": frame,
        "object_frame": frame,
    }


_model = []


def load_model():
    """The scan's YOLO, loaded once per process."""
    if not _model:
        from ultralytics import YOLO
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"YOLO26 checkpoint missing: {MODEL_PATH}")
        _model.append(YOLO(str(MODEL_PATH)))
    return _model[0]


def observe_waypoint():
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from rclpy.time import Time
    from sensor_msgs.msg import Image
    from ultralytics import YOLO

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"YOLO26 checkpoint missing: {MODEL_PATH}")

    model = load_model()
    context = Context()
    rclpy.init(args=[], context=context, signal_handler_options=SignalHandlerOptions.NO)
    executor = SingleThreadedExecutor(context=context)
    node = rclpy.create_node("mission_yolo26_inventory", context=context)
    executor.add_node(node)
    images = []

    try:
        def receive(message):
            stamp = Time.from_msg(message.header.stamp)
            age = (node.get_clock().now() - stamp).nanoseconds / 1e9
            if stamp.nanoseconds and -0.2 <= age <= 2.0:
                images.append(message)

        node.create_subscription(Image, CAMERA_TOPIC, receive, qos_profile_sensor_data)
        deadline = monotonic() + 15
        while not images and context.ok() and monotonic() < deadline:
            executor.spin_once(timeout_sec=0.2)

        if not images:
            raise RuntimeError(f"No fresh RGB image on {CAMERA_TOPIC}")

        message = images[0]
        image = CvBridge().imgmsg_to_cv2(message, desired_encoding="bgr8")
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown(context=context)

    header = message.header
    frame = {
        "topic": CAMERA_TOPIC,
        "frame_id": header.frame_id,
        "stamp": {"sec": header.stamp.sec, "nanosec": header.stamp.nanosec},
    }
    result = model.predict(image, conf=0.25, imgsz=640, verbose=False)[0]
    return waypoint_records(result, frame)


def assign_observed_objects(zones, fixtures=None):
    objects = dict(fixtures or {})
    for label in FIXTURES:
        if objects.get(label) is not None:
            continue

        matches = [
            (waypoint, record)
            for waypoint, zone in sorted(zones.items())
            for record in zone.get("object_detections", [])
            if record["label"] == label
        ]
        if not matches:
            continue

        waypoint, record = max(
            matches,
            key=lambda match: match[1].get("confidence") or 0.0,
        )
        objects[label] = {
            "waypoint": waypoint,
            "source": "yolo",
            "confidence": record.get("confidence"),
            **{
                key: record[key]
                for key in ("bbox", "class_id", "model_class")
                if key in record
            },
        }
    return objects

CUBE_IDS = frozenset(("red_cube", "green_cube", "blue_cube"))


def assign_observed_cubes(zones):
    winners = {}

    for waypoint, zone in sorted(zones.items()):
        if zone.get("cubes") is None:
            continue

        zone["cubes"] = []
        zone["cubes_observed"] = True

        for detection in zone["cube_detections"]:
            cube = detection["label"]
            if cube not in CUBE_IDS:
                zone["cubes_observed"] = False
                continue

            score = detection.get("confidence") or 0.0
            previous = winners.get(cube)
            if previous is None or score > previous[1]:
                winners[cube] = (waypoint, score)

    for cube, (waypoint, _) in winners.items():
        zones[waypoint]["cubes"].append(cube)