import argparse
import fcntl
import json
from copy import deepcopy

import subprocess
import time
from pathlib import Path
from ament_index_python.packages import get_package_prefix
from std_srvs.srv import Trigger
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String

from mission_scan import scan_all_zones
from navigate_to import ZONE_MAP, WAYPOINTS, navigate_to, resolve_waypoint
from qwen_planner import ROS_COMMAND_TOPIC, ROS_PLAN_TOPIC, plan_mission, warm_up, unload_qwen, gpu_share
import gc
import sys
import pick_cube_new
from zone_inventory import verified_cube_action, write_json

from pick_cube_new import pick_cube
from place_cube_new import place_cube
from stack_cube_temporary_new import stack_cube
from push_red_button_new import push_button
from insert_cube_into_hole import insert_cube, raise_arm
import insert_cube_into_hole as insertion


ACTION_FUNCTIONS = {
    "pick_cube": pick_cube,
    "place_cube": place_cube,
    "stack_cube": stack_cube,
    "push_button": push_button,
    "insert_cube": insert_cube,
}
ARM_ACTIONS = {"pick_cube", "place_cube", "stack_cube"}
FIXTURE_ACTIONS = {"push_button", "insert_cube"}


def apply_fixture(world, step, waypoint):
    push = step["action"] == "push_button"
    target = "red_button" if push else "hole"

    if (
        step["target"] != target
        or world["objects"][target]["waypoint"] != waypoint
    ):
        expected = world["objects"][target]["waypoint"]
        expected_zone = world["zones"][expected]
        current_zone = world["zones"][waypoint]
        destination = expected_zone.get("picture") or expected_zone.get("label") or expected
        current = current_zone.get("picture") or current_zone.get("label") or waypoint
        raise ValueError(
            f"{target} is in {destination}, but the robot is in {current}. "
            f"Use target {target!r} for {step['action']} and navigate to {destination} first."
        )

    held = world["robot"].get("holding")
    if push:
        if held is not None:
            raise ValueError("Gripper occupied")
        world["button_presses"] = world.get("button_presses", 0) + 1
    else:
        if not held or held != step["cube"]:
            raise ValueError("Wrong cube for insertion")
        world.setdefault("inserted", []).append(held)
        world["robot"]["holding"] = None


def blocked(world, step, wp, current):
    """LIVE: why this step can't be done now (an earlier step failed), or None. Same checks as prepare_route."""
    if current != wp:
        return f"the robot is not in {wp}"
    test = deepcopy(world)
    try:
        if step["action"] in ARM_ACTIONS:
            with verified_cube_action(test, step, wp):
                pass
        else:
            apply_fixture(test, step, wp)
    except (RuntimeError, ValueError, KeyError) as error:
        return str(error)
    return None


def back_to_known(world, path):
    """After a failed step: the inventory as it was before it (verified_cube_action marked it uncertain)."""
    world.pop("pending_action", None)
    world["scan_status"] = "complete"
    write_json(path, world)


def put_down(node, world, cube, wp, path):
    """After a failed place, stack or insertion the cube may still be in the gripper: put it on this zone's chair.
    If that fails too, the cube counts as still in the gripper, so later steps that need an empty gripper skip."""
    node.report(f"RECOVER: putting {cube} down on the chair in {wp}")
    step = {"action": "place_cube", "cube": cube, "target": "chair"}
    try:
        with verified_cube_action(world, step, wp, path=path):
            if place_cube(step) is not True:
                raise RuntimeError("placing on the chair failed")
        return True
    except RuntimeError as error:
        back_to_known(world, path)
        node.report(f"RECOVER failed ({error}): {cube} counted as still in the gripper")
        return False


def do_action(node, world, step, wp, path):
    """LIVE: one arm or button/insert action. True when it worked. On failure the run carries on: the inventory goes
    back to what is known, and a cube that may still be in the gripper is put down on the chair."""
    name = step["action"]
    action = ACTION_FUNCTIONS[name]
    try:
        if name in ARM_ACTIONS:
            with verified_cube_action(world, step, wp, path=path):
                if action(step) is not True:
                    raise RuntimeError(f"{name} failed at {wp}")
            return True
        updated = deepcopy(world)
        apply_fixture(updated, step, wp)
        write_json(path, dict(world, scan_status="uncertain", pending_action=step))
        if action(step) is not True:
            raise RuntimeError(f"{name} failed at {wp}")
        write_json(path, updated)
        world.clear()
        world.update(updated)
        return True
    except RuntimeError as error:
        node.report(f"FAILED, carrying on: {error}")
    back_to_known(world, path)
    cube = step.get("cube")
    if name in ("place_cube", "stack_cube"):
        put_down(node, world, cube, wp, path)
    elif name == "insert_cube":
        if "top" in getattr(insertion, "MISSED", {}):   # let go, but not in the hole: the gripper is empty
            world["robot"]["holding"] = None
            world.setdefault("not_inserted", []).append(cube)
            write_json(path, world)
        else:                                         # failed before letting go: still in the gripper
            put_down(node, world, cube, wp, path)
    return False


def drive(node, wp, tries=3):
    """LIVE: Nav2 to wp, up to `tries` times. Returns wp, or None if the robot never got there."""
    for attempt in range(1, tries + 1):
        try:
            if navigate_to(wp, go=True) == wp:
                return wp
        except RuntimeError as error:
            node.report(f"drive to {wp} failed ({attempt}/{tries}): {error}")
    return None


def restore_initial_arm(node):
    executable = Path(get_package_prefix("controller")) / "lib/controller/init_pose"
    params = Path.home() / "ros2_ws/src/driver/controller/config/init_pose.yaml"
    action = Path.home() / "software/arm_pc/ActionGroups/init.d6a"

    for path in (executable, params, action):
        if not path.is_file():
            raise RuntimeError(f"Missing arm initialization file: {path}")

    name = f"mission_return_init_{time.monotonic_ns()}"
    client = node.create_client(Trigger, f"/{name}/init_finish")
    process = None

    try:
        process = subprocess.Popen([
            str(executable),
            "--ros-args",
            "--params-file", str(params),
            "-r", f"__node:={name}",
        ])
        deadline = time.monotonic() + 20.0

        while not client.wait_for_service(timeout_sec=0.25):
            if process.poll() is not None:
                raise RuntimeError(
                    f"Arm init node exited before completion (exit {process.returncode})"
                )
            if time.monotonic() >= deadline:
                raise RuntimeError("Timed out waiting for the arm init action")

        future = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, future, timeout_sec=2.0)
        if not future.done() or future.result() is None or not future.result().success:
            raise RuntimeError("Arm init node did not confirm completion")

        node.report("Arm init action complete")
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        node.destroy_client(client)


def reset_arm(node, world, tries=2):
    """Before the drive home: arm back to the robot's startup pose (the vendor init action, as at boot), the pose the
    zone scan looks from. Skipped while a cube is in the gripper. Tried twice; never stops the run."""
    if world.get("robot", {}).get("holding") is not None:
        node.report("Arm left as it is: a cube is still in the gripper")
        return
    for attempt in range(1, tries + 1):
        try:
            node.report("Returning arm to startup pose")
            restore_initial_arm(node)
            return
        except RuntimeError as error:
            node.report(f"arm reset failed ({attempt}/{tries}): {error}")


class MissionNode(Node):
    def __init__(self):
        super().__init__("mission_controller")
        self.instruction = None
        self.completed_scan_id = None
        self.sub = self.create_subscription(
            String, ROS_COMMAND_TOPIC, self.receive, 10
        )
        self.status = self.create_publisher(String, "/mission_manager/status", 10)
        self.preview = self.create_publisher(String, ROS_PLAN_TOPIC, 10)

    def receive(self, message):
        command, _, instruction = message.data.strip().partition(" ")
        if command.lower() == "run_mission" and instruction.strip():
            self.instruction = instruction.strip()

    def report(self, message):
        print(message, flush=True)
        self.status.publish(String(data=message))


def prepare_route(plan, world, world_path):
    """Replay every action on a copy before allowing live motion."""
    simulated = deepcopy(world)
    robot = simulated.setdefault("robot", {})
    actions = list(plan["actions"])
    if plan["return_home"]:
        actions.append({"action": "return_home"})

    route = []
    waypoint = None
    for step in actions:
        action = step["action"]
        level = 1

        if action == "navigate_to":
            waypoint = resolve_waypoint(step["target"], world_path)
            if waypoint not in simulated["zones"]:
                raise RuntimeError("navigate_to requires a scanned zone.")
        elif action == "return_home":
            if robot.get("holding"):
                raise RuntimeError("Returning home requires an empty gripper.")
            waypoint = "home"
        elif waypoint not in simulated["zones"]:
            raise RuntimeError(f"{action} requires a known zone waypoint.")
        elif action in ARM_ACTIONS:
            if "zone" in step and resolve_waypoint(step["zone"], world_path) != waypoint:
                raise RuntimeError(f"{action} does not match waypoint {waypoint}.")
            with verified_cube_action(simulated, step, waypoint) as level:
                if step.get("level", step.get("support_level", level)) != level:
                    raise RuntimeError(f"Cube height changed at {waypoint}.")

            # The inventory helper replaces the nested world after a cube move.
            robot = simulated["robot"]
        elif action in FIXTURE_ACTIONS:
            apply_fixture(simulated, step, waypoint)
        else:
            raise RuntimeError(f"Unknown action {action}.")

        route.append((step, waypoint, level))

    if robot.get("holding") != plan["holding"]:
        raise RuntimeError("The final gripper state differs from the validated plan.")

    return route, simulated


def drop_file_cache():
    """Jetson: CUDA does not count the Linux file cache as free, so Ollama put Qwen partly on the CPU (28%).
    Dropping the cache (safe: only copies of files already on disk) lets Qwen load 100% on the GPU."""
    try:
        subprocess.run(["sync"], timeout=30)
        r = subprocess.run(["sudo", "-n", "/usr/bin/tee", "/proc/sys/vm/drop_caches"], input=b"3",
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=30)
        print("GPU: file cache dropped" if r.returncode == 0 else
              f"GPU: could not drop the file cache: {r.stderr.decode(errors='replace').strip()}", flush=True)
    except (OSError, subprocess.SubprocessError) as error:
        print(f"GPU: could not drop the file cache: {error}", flush=True)


def qwen_gets_gpu():
    """Before planning: this process lets go of its YOLO models, then Qwen is loaded alone, fully on the GPU."""
    pick_cube_new._model = None                       # pick/place/insert/button YOLO models
    gc.collect()                                      # scan YOLO leftovers
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()                  # give the freed GPU memory back
    except Exception as error:
        print(f"GPU: could not empty the torch cache: {error}", flush=True)
    print("GPU: YOLO models released for Qwen", flush=True)
    try:
        share = gpu_share()
    except (OSError, ValueError):
        share = None
    if share is not None and share < 99.5:            # loaded earlier partly on the CPU: load it again
        unload_qwen()
    drop_file_cache()
    warm_up()                                         # prints "PLANNER: ... X% on the GPU"


def gpu_back_to_actions(args):
    """After planning: Qwen leaves memory, YOLO is loaded again for the actions."""
    unload_qwen()
    if args.execute:
        try:
            pick_cube_new._load()
            print("GPU: YOLO models loaded again", flush=True)
        except Exception as error:                    # the first action loads them again anyway
            print(f"GPU: YOLO reload failed now ({type(error).__name__}: {error}), the first action loads it",
                  flush=True)


def run(node, text, args):
    path = ZONE_MAP
    world = json.loads(path.read_text()) if path.exists() else {}

    if world.get("pending_action") or world.get("scan_status") == "uncertain":
        raise RuntimeError("Check the interrupted action first")

    if args.execute:
        if world.get("robot", {}).get("holding") is not None:
            raise RuntimeError("Check the held cube before rescanning")

        stacked = any(
            isinstance(c, dict) and c.get("on")
            for z in world.get("zones", {}).values()
            for c in z.get("cubes") or []
        )
        finished = (
            bool(world.get("scan_id"))
            and world["scan_id"] == node.completed_scan_id
        )
        if stacked and not finished:
            raise RuntimeError("Previous return home was not confirmed")

        node.report("LIVE scanning A, B, C")
        world = scan_all_zones()

    if world.get("scan_status") != "complete":
        raise RuntimeError("A complete scan is required")

    node.report("Planning: " + text)
    qwen_gets_gpu()
    try:
        plan = plan_mission(
            text,
            world,
            validate_route=lambda candidate: prepare_route(candidate, world, path),
        )
    finally:
        gpu_back_to_actions(args)

    if plan.get("status") != "ready":
        raise RuntimeError(plan.get("reason", "Plan rejected"))

    if args.execute:
        if plan["holding"] is not None:
            raise RuntimeError("Mission must finish with an empty gripper")
        if plan["return_home"] is not True:
            raise RuntimeError("Mission must return home")

    route, sim = prepare_route(plan, world, path)

    preview = dict(
        plan,
        validated=True,
        execution_enabled=args.execute,
    )
    node.preview.publish(String(data=json.dumps(preview)))

    print("========== GENERATED PLAN ==========")
    print(json.dumps([s for s, _, _ in route], indent=2), flush=True)

    if args.execute:
        load_actions()

    mode = "LIVE" if args.execute else "SIM"
    current = WAYPOINTS[-1]
    not_done = []                                     # LIVE: steps that failed or could not be done

    for i, (step, wp, level) in enumerate(route, 1):
        name = step["action"]
        node.report(f"{mode} {i}/{len(route)} {wp} {json.dumps(step)}")

        if not args.execute:
            continue

        if json.loads(path.read_text()) != world:
            raise RuntimeError("Inventory changed")

        if name in ACTION_FUNCTIONS:
            reason = blocked(world, step, wp, current)
            if reason:                                # depends on a step that failed: skip it, carry on
                node.report(f"SKIP {i}/{len(route)} {name}: {reason}")
                not_done.append(f"{i} {json.dumps(step)}: skipped ({reason})")
            elif not do_action(node, world, step, wp, path):
                not_done.append(f"{i} {json.dumps(step)}: failed")
            continue

        if name not in ("navigate_to", "return_home"):
            raise RuntimeError("Unknown action")

        if name == "return_home" and current != wp:
            reset_arm(node, world)                    # camera back to the startup pose for the next scan

        if current != wp:
            if i < len(route) and route[i][0]["action"] == "insert_cube":
                for attempt in range(1, 4):          # the held cube would hang at the box's height
                    if raise_arm() is True:
                        break
                    print(f"arm raise failed ({attempt}/3)" + (", trying again" if attempt < 3 else ""), flush=True)
                else:
                    print("arm not raised after 3 tries: driving to the hole anyway", flush=True)
            current = drive(node, wp)
            if current != wp:
                not_done.append(f"{i} {json.dumps(step)}: did not arrive")

    result = world if args.execute else sim
    held = result["robot"].get("holding")

    if args.execute:
        node.completed_scan_id = result["scan_id"]
        for line in not_done:
            node.report("NOT DONE " + line)
        node.report(f"LIVE mission finished: {len(route) - len(not_done)}/{len(route)} steps done, "
                    f"robot {'at home' if current == 'home' else 'NOT at home'}, holding {held or 'nothing'}.")
    else:
        node.report(f"SIM mission complete. Holding: {held or 'nothing'}")

def _ollama(keep_alive):
    """Load (keep_alive -1) or unload (keep_alive 0) the planner model in Ollama."""
    import urllib.request
    import qwen_planner as qp
    url = qp.OLLAMA_URL.rsplit("/api/", 1)[0] + "/api/generate"
    body = json.dumps({"model": qp.MODEL_NAME, "keep_alive": keep_alive}).encode()
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        response.read()


def preload():
    """Before 'LIVE ready': Qwen first (so it gets the GPU), then the scan's YOLO, SIFT references, Nav2."""
    import time
    import numpy as np
    t0 = time.time()
    try:
        _ollama(-1)
        print(f"Qwen loaded in {time.time() - t0:.1f} s", flush=True)
        import yolo26_inventory as yi
        import identify_zone as iz
        import waypoint_nav_test as wn
        yi.load_model().predict(np.zeros((480, 640, 3), np.uint8), conf=0.25, imgsz=640, verbose=False)
        iz.recognizer()
        wn.shared_node()
        print(f"Preloaded in {time.time() - t0:.1f} s", flush=True)
    except Exception as error:
        print(f"Preload incomplete after {time.time() - t0:.1f} s: {type(error).__name__}: {error}", flush=True)


def load_actions():
    """After the plan: unload Qwen, then load the pick models and compile JAX, before the first action."""
    import time
    import numpy as np
    t0 = time.time()
    try:
        _ollama(0)
        print("Qwen unloaded", flush=True)
    except Exception as error:
        print(f"Qwen unload failed: {type(error).__name__}: {error}", flush=True)
    try:
        import pick_cube_new as pc
        g = pc._load()                                          # corners model + Lab 4 code (boxes model shared)
        q = np.array([0.0, 0.0, 1.24, 1.9, 0.0])
        for name in ("cam", "tcp", "j3", "j4", "j5"):
            pc._fk(g, q, name)                                  # JAX compiles each FK once
        g.inverse_kinematics(q, pc._fk(g, q, "tcp"), n_restarts=0)   # JAX compiles IK once
        pc._model.predict(np.zeros((480, 640, 3), np.uint8), verbose=False)
        print(f"Action models loaded in {time.time() - t0:.1f} s", flush=True)
    except Exception as error:                                   # the actions still load on first use
        print(f"Action preload incomplete after {time.time() - t0:.1f} s: {type(error).__name__}: {error}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()

    lock = ZONE_MAP.with_name(".mission.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = MissionNode()
    if args.execute:
        preload()
        if ZONE_MAP.exists():          # every controller start is a fresh arena: the scan rebuilds the world
            import time
            stale = ZONE_MAP.with_name(f"zone_map.before_start_{time.strftime('%Y%m%d-%H%M%S')}.json")
            ZONE_MAP.rename(stale)
            print(f"Old world file moved to {stale.name}; the scan starts fresh", flush=True)

    try:
        while rclpy.ok():
            node.instruction = None
            unload_qwen()                             # scan first; Qwen is loaded alone right before planning
            print("LIVE ready" if args.execute else "SIM ready", flush=True)

            while rclpy.ok() and node.instruction is None:
                rclpy.spin_once(node, timeout_sec=0.2)
            if not rclpy.ok():
                break

            node.destroy_subscription(node.sub)
            try:
                run(node, node.instruction, args)
            except Exception as error:
                node.report(f"STOPPED - {error}")
                if args.execute:
                    return 1

            node.sub = node.create_subscription(
                String, ROS_COMMAND_TOPIC, node.receive, 1
            )
    except KeyboardInterrupt:
        return 130
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())