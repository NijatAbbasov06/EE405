#!/usr/bin/env python3
"""Run the current Qwen planner (qwen_planner.plan_mission, same call as mission_controller.py)
on fixed test instructions with made-up zone maps, and print RIGHT/WRONG for each.
Nothing moves and zone_map.json is not read or written."""
import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path.home() / "ros2_ws/src/mission_manager"))
import qwen_planner as qp                       # noqa: E402
from mission_controller import prepare_route    # noqa: E402


def world(a, b, c, objects):
    """Zone map in the same shape mission_scan.py writes (cubes as plain names, robot holding nothing)."""
    zones = {wp: {"picture": pic, "label": pic, "cubes": list(cubes), "cubes_observed": True}
             for wp, (pic, cubes) in zip("ABC", (a, b, c))}
    return {"scan_id": "test", "scan_status": "complete", "zones": zones,
            "objects": {name: {"waypoint": wp, "source": "yolo"} for name, wp in objects.items()},
            "robot": {"holding": None}}


# The scan stores "chair" in objects for one zone only (yolo26_inventory.py), so the test maps do too.
W1 = world(("horse", ["blue_cube"]), ("cat", []), ("bird", ["red_cube"]),
           {"chair": "B", "red_button": "B", "hole": "A"})
W2 = world(("bird", ["green_cube"]), ("horse", ["blue_cube"]), ("apple", ["red_cube"]),
           {"chair": "C", "red_button": "A", "hole": "C"})
W3 = world(("zebra", []), ("dog", ["red_cube", "blue_cube"]), ("plane", ["green_cube"]),
           {"chair": "A", "red_button": "C", "hole": "B"})

# cubes: where each cube must end: "<zone>", "<zone>:<cube under it>", "hole" (inserted), "*" (anywhere)
# order: steps that must appear in this order (start of the step text below)
CASES = [
    # slide 7 examples ("chair zone" in Easy 2 replaced by "cat zone")
    dict(w=W1, text="Switch the cube in the bird zone and the cube in the horse zone.",
         cubes={"red_cube": "horse", "blue_cube": "bird"}),
    dict(w=W1, text="Place the cube in the horse zone into the cat zone, then push the red button.",
         cubes={"blue_cube": "cat", "red_cube": "bird"}, presses=1,
         order=["place blue_cube cat", "press"]),
    dict(w=W2, text="Stack the green cube onto the blue cube in the horse zone.",
         cubes={"green_cube": "horse:blue_cube", "blue_cube": "horse", "red_cube": "apple"}),
    dict(w=W2, text="Place the cube in the bird zone into the horse zone, then insert the blue cube into the hole.",
         cubes={"green_cube": "horse", "blue_cube": "hole", "red_cube": "apple"},
         order=["place green_cube horse", "insert blue_cube"]),
    # harder
    dict(w=W1, text="Press the red button twice.",
         cubes={"blue_cube": "horse", "red_cube": "bird"}, presses=2),
    dict(w=W1, text="Move the red cube to the cow zone.", expect="cannot_plan"),
    dict(w=W2, text="Swap the red cube and the blue cube.",
         cubes={"red_cube": "horse", "blue_cube": "apple", "green_cube": "bird"}),
    dict(w=W2, text="Put the red cube on the box with the hole.",
         cubes={"red_cube": "apple", "green_cube": "bird", "blue_cube": "horse"},
         order=["place red_cube apple hole_box"]),
    dict(w=W2, text="Insert the red cube into the hole, then press the red button.",
         cubes={"red_cube": "hole", "green_cube": "bird", "blue_cube": "horse"}, presses=1,
         order=["insert red_cube", "press"]),
    dict(w=W3, text="Stack the blue cube on the red cube, then stack the green cube on the blue cube.",
         cubes={"red_cube": "dog", "blue_cube": "dog:red_cube", "green_cube": "dog:blue_cube"},
         order=["stack blue_cube on red_cube", "stack green_cube on blue_cube"]),
    dict(w=W3, text="Switch the cube in the plane zone and the blue cube.",
         cubes={"green_cube": "dog", "blue_cube": "plane", "red_cube": "dog"}),
    dict(w=W3, text="Move the red cube to the zebra zone, then move the blue cube to the zebra zone, "
                    "then press the button.",
         cubes={"red_cube": "zebra", "blue_cube": "zebra", "green_cube": "plane"}, presses=1,
         order=["place red_cube zebra", "place blue_cube zebra", "press"]),
    dict(w=W3, text="Put the green cube on top of the red cube, then press the red button twice.",
         cubes={"green_cube": "dog:red_cube", "red_cube": "dog", "blue_cube": "dog"}, presses=2,
         order=["stack green_cube on red_cube", "press", "press"]),
    dict(w=W3, text="Press the red button, then put the green cube on the hole box.",
         cubes={"green_cube": "dog", "red_cube": "dog", "blue_cube": "dog"}, presses=1,
         order=["press", "place green_cube dog hole_box"]),
    dict(w=W3, text="Stack the red cube on the green cube, then move the green cube to the zebra zone.",
         cubes={"red_cube": "*", "green_cube": "zebra", "blue_cube": "dog"},
         order=["stack red_cube on green_cube", "place green_cube zebra"]),
]


def step_text(s):
    a = s.get("action")
    if a == "place_cube":
        return f"place {s.get('cube')} {s.get('zone')} {s.get('target', 'auto')}"
    if a == "stack_cube":
        return f"stack {s.get('cube')} on {s.get('on')}"
    if a == "insert_cube":
        return f"insert {s.get('cube')}"
    if a == "push_button":
        return "press"
    return None


def show(actions):
    return " | ".join(" ".join([str(s.get("action"))] + [f"{k}={v}" for k, v in s.items() if k != "action"])
                      for s in actions)


def judge(case, plan, w, path, last):
    if case.get("expect") == "cannot_plan":
        if isinstance(last, dict) and last.get("reason") and last.get("actions") == []:
            return True, ""
        return False, "Qwen did not refuse (expected empty actions + reason)"
    if plan["status"] != "ready":
        return False, "cannot_plan: " + str(plan.get("reason"))
    if plan["holding"] is not None:
        return False, f"ends holding {plan['holding']}"
    _, sim = prepare_route(plan, w, path)        # same replay mission_controller.py runs
    final = {c: "hole" for c in sim.get("inserted", [])}
    for z in sim["zones"].values():
        for c in z["cubes"]:
            cid, on = (c, None) if isinstance(c, str) else (c["id"], c.get("on"))
            final[cid] = z["picture"] + (f":{on}" if on else "")
    for cube, want in case["cubes"].items():
        if want != "*" and final.get(cube) != want:
            return False, f"{cube} ends at {final.get(cube)}, expected {want}"
    presses = sim.get("button_presses", 0)
    if presses != case.get("presses", 0):
        return False, f"{presses} button presses, expected {case.get('presses', 0)}"
    done = [t for t in map(step_text, plan["actions"]) if t]
    i = 0
    for t in done:
        if i < len(case.get("order", [])) and t.startswith(case["order"][i]):
            i += 1
    if i < len(case.get("order", [])):
        return False, f"missing or out of order: {case['order'][i]}"
    return True, ""


def main():
    base = qp.OLLAMA_URL.rsplit("/api/", 1)[0]
    try:
        with urllib.request.urlopen(base + "/api/tags", timeout=5) as r:
            models = [m["name"] for m in json.load(r)["models"]]
    except OSError as e:
        sys.exit(f"Ollama not reachable at {base}: {e}")
    if qp.MODEL_NAME not in models:
        sys.exit(f"{qp.MODEL_NAME} not in Ollama models: {models}")
    load = urllib.request.Request(base + "/api/generate", headers={"Content-Type": "application/json"},
                                  data=json.dumps({"model": qp.MODEL_NAME, "keep_alive": "15m"}).encode())
    urllib.request.urlopen(load, timeout=qp.OLLAMA_TIMEOUT).read()   # load the model first so times compare

    replies = []
    real_query = qp.query_qwen

    errors = []

    def counted_query(instruction, inventory, previous_error=None, *rest):
        errors.append(previous_error)
        reply = real_query(instruction, inventory, previous_error, *rest)
        replies.append(reply)
        return reply

    qp.query_qwen = counted_query
    if "--think" in sys.argv:
        qp.THINK = True
    if "--think-low" in sys.argv:
        qp.THINK = "low"
    if "--brief" in sys.argv:
        qp.SYSTEM_PROMPT += "\nThink briefly: at most 8 short lines, then write the JSON answer."
    print(f"model {qp.MODEL_NAME}, think={qp.THINK!r}, brief={'--brief' in sys.argv}, {len(CASES)} instructions, "
          "one run each", flush=True)
    right = 0
    for n, case in enumerate(CASES, 1):
        replies.clear()
        errors.clear()
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(case["w"], f)
        path = Path(f.name)
        start = time.monotonic()
        plan = qp.plan_mission(case["text"], case["w"],
                               validate_route=lambda c, w=case["w"], p=path: prepare_route(c, w, p))
        seconds = time.monotonic() - start
        last = replies[-1] if replies else {}
        try:
            ok, why = judge(case, plan, case["w"], path, last)
        except Exception as e:  # noqa: BLE001
            ok, why = False, f"replay failed: {e}"
        path.unlink()
        right += ok
        tries = len(replies)
        print(f"{n:2d} {'RIGHT' if ok else 'WRONG'} {seconds:5.1f}s {tries} {'try' if tries == 1 else 'tries'}  "
              f"{case['text']}", flush=True)
        for k, reply in enumerate(replies, 1):
            acts = reply.get("actions") if isinstance(reply, dict) else None
            if isinstance(acts, list) and acts and all(isinstance(a, dict) for a in acts):
                text = show(acts)
            else:
                text = json.dumps(reply) if acts else "(empty)"
            print(f"     try {k} plan: {text}", flush=True)
            if isinstance(reply, dict) and reply.get("reason"):
                print(f"     try {k} qwen reason: {reply['reason']}", flush=True)
            if k < len(errors) and errors[k]:
                print(f"     try {k} rejected by checks: {errors[k]}", flush=True)
        if not ok:
            print("     why:  " + why, flush=True)
            if isinstance(last, dict) and last.get("steps"):
                print("     qwen steps: " + " / ".join(str(last["steps"]).splitlines()), flush=True)
    print(f"RESULT: {right}/{len(CASES)} right", flush=True)


if __name__ == "__main__":
    main()
