"""Export the existing Fuse geometry into a standalone, Panda-free MJCF."""

import json
from pathlib import Path
from xml.etree.ElementTree import Element, indent, tostring

import numpy as np

from fuse_demo import GRASP_HEIGHT, seat
from fuse_scene import PIECES, PRACTICE_STAGING, SCALE, TABLE_Z, geom, workcell_arena


STAGING = {
    "lower_electrode": (62, 155), "lower_insulator": (-205, -79),
    "midplane": (210, 86), "upper_insulator": (-200, 108), "upper_electrode": (180, -130),
    **{f"tie_rod_{i+1:02d}": (x, y) for i, (x, y) in enumerate(
        [(-246, -191), (-208, -191), (-170, -191), (-132, -227),
         (120, -208), (161, -208), (200, -208), (240, -208)])},
    "trigger_rod_01": (140, -38), "trigger_rod_02": (-108, -166),
    "gas_fitting_01": (278, -146), "gas_fitting_02": (-76, 158),
    "gas_fitting_03": (92, -123), "gas_fitting_04": (235, -60),
}
MARKERS = ((0, 0, 30.5), (59, 0, 41.4), (59, 0, 3.9), (59, 0, 41.4), (0, 0, 46.5),
           *((0, 0, 91.55),) * 8, *((16, 0, 13.3),) * 2, *((31, 0, 17.3),) * 4)


def main():
    destination = Path(__file__).resolve().parents[1] / "yam_starter" / "assets"
    PRACTICE_STAGING.update(STAGING)
    arena = workcell_arena(practice_parts=True)
    root = Element("mujoco", model="fuse_single_yam_workcell")
    root.extend([arena.asset, arena.worldbody])
    for camera in list(arena.worldbody.findall("camera")):
        arena.worldbody.remove(camera)
    controls = []
    for index, (name, kind, _, _) in enumerate(PIECES):
        body = arena.worldbody.find(f"./body[@name='{name}']")
        body.remove(body.find("freejoint"))
        source = np.fromstring(body.attrib["pos"], sep=" ")
        q = np.fromstring(body.attrib["quat"], sep=" ")
        target, end_yaw, outward = seat(index, practice_parts=True)
        color = (.04, .95, .60, 1.) if kind == "rod_down" else (1., .10, .55, 1.)
        geom(body, "cylinder", (2.7 if index < 13 else 2.4, .07),
             MARKERS[index], color, visual=True, name=f"cal_marker_{name}")
        if 5 <= index < 13:
            for child in list(body):
                if child.tag == "geom" and child.get("size") == "0.0035 7e-05":
                    body.remove(child)
        controls.append({
            "name": name, "kind": kind, "source": source.tolist(), "quaternion": q.tolist(),
            "target": target.tolist(), "yaw": end_yaw,
            "outward": None if outward is None else outward.tolist(),
            "marker_local": (np.asarray(MARKERS[index]) * SCALE).tolist(),
            "grasp_height": GRASP_HEIGHT[kind] * SCALE,
        })
    indent(root, space="  ")
    (destination / "fuse_geometry.xml").write_bytes(tostring(root, encoding="utf-8") + b"\n")
    (destination / "fuse_recipe.json").write_text(json.dumps(controls, indent=2) + "\n")


if __name__ == "__main__":
    main()
