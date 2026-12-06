"""Run the existing round-part pickup on the upright brass electrode."""

from contextlib import contextmanager
from dataclasses import replace
from xml.etree.ElementTree import SubElement, fromstring, tostring

from .contact_trial import CONTACT_RODS, contact_scene, open_contact_scene, pick_rod
from .core import Failed
from .fuse_workcell import PROFILES, recipe


PART_NAME = "Brass electrode"
BRASS = replace(CONTACT_RODS["tie_rod_05"], tip_radius_m=.0125, tip_height_m=.0419,
                grasp_tcp_height_m=.035, max_axial_grip_shift_m=.004, pickup_lift_m=.035)


@contextmanager
def open_brass_pickup(profile="nominal", *, on_pose=None):
    profile = PROFILES[profile]
    xml, assets = contact_scene(profile, config=BRASS)
    root = fromstring(xml)
    world = root.find("worldbody")
    target = world.find(f"./body[@name='{BRASS.rod}']")
    for body in world.findall("body"):
        if body is not target and body.get("name", "").startswith("tie_rod_"):
            world.remove(body)
    for geom in target.findall("geom"):
        target.remove(geom)
    for name, bottom, top, diameter, color in (
        ("thread", 0., .01506, .0209, ".64 .39 .12 1"),
        ("shoulder", .01506, .02604, .020, ".63 .40 .14 1"),
        ("cap", .02604, .0419, .025, ".76 .53 .25 1"),
    ):
        SubElement(target, "geom", name=f"brass_{name}", type="cylinder",
                   pos=f"0 0 {(bottom+top)/2}", size=f"{diameter/2} {(top-bottom)/2}",
                   rgba=color, density="8900", friction=".8 .01 .001", conaffinity="3")
    part = next(part for part in recipe() if part["name"] == BRASS.rod)
    with open_contact_scene(tostring(root, encoding="unicode"), assets, profile, BRASS, part, on_pose=on_pose) as station:
        yield station, part


def run_brass_pickup(station, part, on_event):
    step = {"step": PART_NAME}

    def phase(state, **event):
        on_event({"state": state, "step": PART_NAME, **event})

    def progress(status):
        if status == "approaching":
            phase("grasp")
        phase("pickup_progress", pickup={"status": status, **step.get("pickup_alignment", {})})

    phase("locate")
    try:
        pick_rod(station, part, step, progress)
    except Failed as exc:
        phase("blocked", failure=str(exc))
        return {"passed": False, "reason": str(exc), **step}
    phase("verify")
    progress("verified")
    phase("complete")
    return {"passed": True, **step}
