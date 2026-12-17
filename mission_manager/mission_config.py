"""All mission_manager settings, read once from mission_config.yaml (next to this file).
For a test with another file:  MISSION_CONFIG=test.yaml q pick_cube_new.py green_cube"""

import os
from pathlib import Path

import yaml

FILE = Path(os.environ.get("MISSION_CONFIG") or Path(__file__).with_name("mission_config.yaml"))
with open(FILE) as f:
    CFG = yaml.safe_load(f)
if os.environ.get("MISSION_CONFIG"):
    print(f"settings from {FILE.resolve()}", flush=True)
