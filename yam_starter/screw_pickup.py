"""Pick up the large brown screw using calibrated overhead and wrist RGB."""

import numpy as np

from .core import Failed, Pose, triangulate_pixels
from .hex_rgb import observe_round_tip


CAP_FACE_RADIUS = .011


def has_brown_cap_color(frame, pixel):
    x, y = np.rint(pixel).astype(int)
    if not (1 <= x < frame.rgb.shape[1] - 1 and 1 <= y < frame.rgb.shape[0] - 1):
        raise Failed("Screw cap is outside the RGB image")
    red, green, blue = np.median(frame.rgb[y-1:y+2, x-1:x+2], axis=(0, 1))
    return bool(red - green > 10 and green - blue > 10)


def pick_brown_screw(station, source_prior, down_wxyz, on_phase):
    def move(xyz):
        if not station.move_pose(Pose(tuple(xyz), tuple(down_wxyz))):
            raise Failed("Could not reach the screw pickup waypoint")

    overhead = station.capture("top")
    cap = observe_round_tip(overhead, source_prior, radius_m=CAP_FACE_RADIUS, grid_step_m=.0002)
    if not has_brown_cap_color(overhead, cap.pixel):
        raise Failed("Overhead RGB did not find the brown cap at the source")
    on_phase("locate", cap_m=cap.center.tolist())
    grasp = cap.center - [0., 0., .006]
    hover = grasp + [0., 0., .098]
    on_phase("approach")
    move(hover)
    station.set_gripper(True)
    on_phase("grasp")
    move(grasp)
    station.set_gripper(False)
    on_phase("lift")
    move(grasp + [0., 0., .024])
    move(hover)

    def held_cap(frame, tcp):
        cap_prior = np.asarray(tcp.xyz) + [0., 0., .010]
        return observe_round_tip(frame, cap_prior, radius_m=CAP_FACE_RADIUS,
                                 estimate_height=True, search_m=.004, grid_step_m=.0006)

    tcp = station.read_pose()
    frames = [station.capture(role) for role in ("top", "wrist")]
    top_cap, wrist_cap = [held_cap(frame, tcp) for frame in frames]
    lifted = triangulate_pixels(frames, [top_cap.pixel, wrist_cap.pixel], max_ray_gap=.006)
    if lifted is None or not has_brown_cap_color(frames[1], wrist_cap.pixel):
        raise Failed("RGB could not confirm the brown cap in the gripper")
    lift_m = float(lifted[2] - cap.center[2])
    if lift_m < .065 or np.linalg.norm(lifted - (np.asarray(tcp.xyz) + [0., 0., .006])) > .009:
        raise Failed("RGB did not confirm the screw lifted with the gripper")
    on_phase("lift_verified", rgb_lift_mm=lift_m*1000)

    on_phase("carry")
    move(hover + [-.056, -.018, .006])
    wrist = station.capture("wrist")
    after = held_cap(wrist, station.read_pose())
    if (not has_brown_cap_color(wrist, after.pixel) or np.linalg.norm(after.pixel - wrist_cap.pixel) > .025 * wrist.rgb.shape[1]
            or has_brown_cap_color(station.capture("top"), cap.pixel)):
        raise Failed("RGB did not confirm transport from the source with a stable grip")
    on_phase("pickup_verified", wrist_shift_px=float(np.linalg.norm(after.pixel - wrist_cap.pixel)))
