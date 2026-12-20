"""Locate, grasp, and verify head-up hex screws in a calibrated rack."""

import numpy as np
from scipy.spatial.transform import Rotation

from .contact_trial import observe_open_bore
from .core import Failed, Pose
from .fuse_workcell import project
from .hex_rgb import HEX_PERIOD, observe_hex_head


MIN_SHAFT_SCORE = .50
DOWNWARD = Rotation.from_matrix([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])


def locate_screw_head(frame, prior, head_radius):
    head = observe_hex_head(frame, prior, radius_m=head_radius)
    if np.linalg.norm(head.center[:2] - np.asarray(prior)[:2]) > .004:
        raise Failed("RGB did not find a hex head in the requested rack slot")
    return head


def wrist_shaft_score(frame, tcp, shaft_radius):
    tcp = np.asarray(tcp)
    side = frame.world_from_camera[:2, 3] - tcp[:2]
    side = np.r_[-side[1], side[0], 0.] / np.linalg.norm(side)
    radii = np.asarray([-1.5, -.65, 0., .65, 1.5]) * shaft_radius
    samples = []
    for dz in np.linspace(-.030, -.015, 12):
        points = [project(frame, tcp + [0., 0., dz] + radius * side) for radius in radii]
        if any(point is None for point in points):
            continue
        pixels = np.rint(points).astype(int)
        if np.any(pixels < 0) or np.any(pixels >= frame.rgb.shape[1::-1]):
            continue
        samples.append(frame.rgb[pixels[:, 1], pixels[:, 0]])
    if len(samples) < 6:
        raise Failed("The wrist camera cannot see the expected shaft region")
    colors = np.asarray(samples, dtype=float)
    inside = np.mean(colors[:, 1:4], axis=1)
    edge = np.maximum(np.linalg.norm(inside - colors[:, 0], axis=1),
                      np.linalg.norm(inside - colors[:, 4], axis=1))
    pale = (inside.mean(axis=1) > 105.) & (np.ptp(inside, axis=1) < 55.)
    return float(np.mean(pale & (edge > 26.)))


def pick_rack_screw(station, head_prior, rack_opening, inspection_yaw, on_phase, *,
                   head_radius, shaft_radius, grasp_depth, turn_bias=0.):
    def move(xyz, heading):
        orientation = (Rotation.from_euler("z", heading) * DOWNWARD).as_quat(scalar_first=True)
        if not station.move_pose(Pose(tuple(xyz), tuple(orientation))):
            raise Failed("Could not reach the screw pickup waypoint")

    head = locate_screw_head(station.capture("top"), head_prior, head_radius)
    on_phase("overhead_locate", head_m=head.center.tolist())
    on_phase("wrist_inspect")
    move(head.center + [0., 0., .088], inspection_yaw)
    station.set_gripper(True)
    move(head.center + [0., 0., .042], inspection_yaw)
    head = locate_screw_head(station.capture("wrist"), head.center, head_radius)
    flat = head.yaw_rad + np.pi / 6
    delta = (flat + np.pi / 2 - inspection_yaw + HEX_PERIOD / 2) % HEX_PERIOD - HEX_PERIOD / 2
    heading = inspection_yaw + delta + turn_bias
    on_phase("align_flats", yaw_deg=float(np.rad2deg(head.yaw_rad)), turn_deg=float(np.rad2deg(delta + turn_bias)))
    move(head.center + [0., 0., .025], heading)
    grasp = head.center - [0., 0., grasp_depth]
    on_phase("grasp")
    move(grasp, heading)
    measured = np.asarray(station.read_pose().xyz)
    move(grasp + np.clip(grasp - measured, -.001, .001), heading)
    station.set_gripper(False)
    on_phase("lift")
    for height in (.004, .011, .025, .040, .065, .089):
        move(grasp + [0., 0., height], heading)
    wrist_score = wrist_shaft_score(station.capture("wrist"), station.read_pose().xyz, shaft_radius)
    if wrist_score < MIN_SHAFT_SCORE:
        raise Failed(f"Wrist RGB did not see the shaft after lift ({wrist_score:.2f})")
    on_phase("carry")
    move(grasp + [-.035, .065, .089], heading)
    carried_score = wrist_shaft_score(station.capture("wrist"), station.read_pose().xyz, shaft_radius)
    if carried_score < MIN_SHAFT_SCORE:
        raise Failed(f"Wrist RGB lost the shaft during carry ({carried_score:.2f})")
    on_phase("verify_slot")
    observe_open_bore(station.capture("top"), rack_opening, radius_m=shaft_radius, clear_center=True)
    on_phase("pickup_verified", lift_shaft_score=wrist_score, carry_shaft_score=carried_score, slot_empty=True)
