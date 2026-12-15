"""Translate YOLO class names into labels used by the robot mission."""

import re

CUBE_CLASSES = frozenset(("cube", "red_cube", "green_cube", "blue_cube"))
OBJECT_CLASSES = frozenset(("chair", "red_button", "hole"))

ALIASES = {
    "cube_red": "red_cube",
    "cube_green": "green_cube",
    "cube_blue": "blue_cube",
    "insertion_hole": "hole",
}


def category(name):
    label = re.sub(r"[^a-z0-9]+", "_", str(name).casefold()).strip("_")
    return ALIASES.get(label, label)