"""RGB-verified single-arm runner for the event's simulator and hardware."""

from dataclasses import dataclass
from typing import Callable, Protocol

import cv2
import numpy as np

from ._hub import align_pre_insert, approach_above_target, push_insert, recover_empty_grasp


class Failed(RuntimeError):
    pass


@dataclass(frozen=True)
class Pose:
    xyz: tuple[float, float, float]
    wxyz: tuple[float, float, float, float]


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    intrinsics: np.ndarray
    world_from_camera: np.ndarray
    depth_m: np.ndarray | None = None


class Station(Protocol):
    """Blocking station operations with measured poses in metres."""

    def read_pose(self) -> Pose: ...
    def move_pose(self, pose: Pose) -> bool: ...
    def set_gripper(self, opened: bool) -> None: ...
    def capture(self, role: str) -> Frame: ...
    def stop(self) -> None: ...


@dataclass(frozen=True)
class Bounds:
    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]


@dataclass(frozen=True)
class Marker:
    hsv_low: tuple[int, int, int]
    hsv_high: tuple[int, int, int]
    min_pixels: int = 12


@dataclass(frozen=True)
class Insert:
    mouth: tuple[float, float, float]
    inward: tuple[float, float, float]
    tip_in_tcp: Pose
    depth: float
    minimum_depth: float
    observe_opening: Callable[[tuple[Frame, Frame]], np.ndarray | None] | None = None
    mouth_tolerance: float = .006
    standoff: float = .025
    finger_clearance: float = .015
    push_step: float = .002


@dataclass(frozen=True)
class Step:
    name: str
    marker: Marker
    expected_marker: tuple[float, float, float]
    marker_to_tcp_z: float
    seat_tolerance: tuple[float, float]
    hover: float
    grasp_wxyz: tuple[float, float, float, float] | None = None
    inspection_pose: Pose | None = None
    insertion: Insert | None = None


def find_marker(frame: Frame, marker: Marker) -> np.ndarray | None:
    hsv = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array(marker.hsv_low), np.array(marker.hsv_high))
    _, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    candidates = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= marker.min_pixels) + 1
    if len(candidates) != 1:
        return None
    return centroids[candidates[0]]


def triangulate(frames, marker, *, max_ray_gap=.004, min_sine=.12):
    frames = tuple(frames)
    pixels = [find_marker(frame, marker) for frame in frames]
    if any(pixel is None for pixel in pixels):
        return None
    return triangulate_pixels(frames, pixels, max_ray_gap=max_ray_gap, min_sine=min_sine)


def triangulate_pixels(frames, pixels, *, max_ray_gap=.004, min_sine=.12):
    origins, rays = [], []
    for frame, pixel in zip(frames, pixels, strict=True):
        camera_ray = np.linalg.solve(frame.intrinsics, np.r_[pixel, 1.])
        ray = frame.world_from_camera[:3, :3] @ camera_ray
        rays.append(ray / np.linalg.norm(ray))
        origins.append(frame.world_from_camera[:3, 3])
    a, b = rays
    if np.linalg.norm(np.cross(a, b)) < min_sine:
        return None
    travel = np.linalg.lstsq(np.column_stack((a, -b)), origins[1] - origins[0], rcond=None)[0]
    points = np.asarray(origins) + travel[:, None] * rays
    if min(travel) <= 0 or np.linalg.norm(points[1] - points[0]) > max_ray_gap:
        return None
    return points.mean(axis=0)



def depth_position(frames, marker, max_disagreement=.012):
    frames = tuple(frames)
    pixels = [find_marker(frame, marker) for frame in frames]
    return depth_at_pixels(frames, pixels, max_disagreement)


def depth_at_pixels(frames, pixels, max_disagreement=.012):
    estimates = []
    for frame, pixel in zip(frames, pixels, strict=True):
        if pixel is None or frame.depth_m is None:
            continue
        col, row = np.rint(pixel).astype(int)
        z = frame.depth_m[row, col]
        if not np.isfinite(z) or z <= 0:
            continue
        ray = np.linalg.solve(frame.intrinsics, np.r_[pixel, 1.])
        estimates.append((frame.world_from_camera @ np.r_[z * ray, 1.])[:3])
    if not estimates or (len(estimates) == 2 and np.linalg.norm(estimates[0] - estimates[1]) > max_disagreement):
        return None
    return np.mean(estimates, axis=0)

def pose_dict(pose):
    return {"position": vector(pose.xyz), "rotation": dict(zip("wxyz", pose.wxyz, strict=True))}


def vector(xyz):
    return dict(zip("xyz", map(float, xyz), strict=True))


def read_hub_pose(value):
    return Pose(tuple(float(value["position"][k]) for k in "xyz"),
                tuple(float(value["rotation"][k]) for k in "wxyz"))


class HubContext:
    """Bind only the connector calls used by the selected RoboSkillHub scripts."""

    def __init__(self, station, bounds, gripper_open_m, gripper_closed_m):
        self.station = station
        self.bounds = bounds
        self.gripper_open_m = gripper_open_m
        self.gripper_closed_m = gripper_closed_m
        self.contact_fault = False
        self.tools = {
            "robot.get_ee_pose": lambda: {"pose": pose_dict(station.read_pose())},
            "robot.go_to_pose": self.move,
            "robot.go_to_pose_cartesian": self.move,
            "robot.open_gripper": lambda: station.set_gripper(True),
            "robot.close_gripper": lambda: station.set_gripper(False),
            "robot.get_gripper": self.get_gripper,
            "robot.describe_gripper": lambda: {
                "width_fit": {"at_open_m": gripper_open_m, "at_closed_m": gripper_closed_m},
            },
            "robot.move_cartesian_until_contact": self.contact,
        }

    def tool(self, name, **kwargs):
        return self.tools[name](**kwargs)

    def checked(self, pose):
        if (not np.all(np.isfinite((*pose.xyz, *pose.wxyz)))
                or not np.isclose(np.linalg.norm(pose.wxyz), 1., atol=.001)
                or np.any(np.asarray(pose.xyz) < self.bounds.minimum)
                or np.any(np.asarray(pose.xyz) > self.bounds.maximum)):
            raise Failed("target_outside_workspace_or_invalid")
        return pose

    def move(self, pose, tolerance=None):
        target = self.checked(read_hub_pose(pose))
        arrived = self.station.move_pose(target)
        measured = self.station.read_pose()
        err = np.linalg.norm(np.asarray(measured.xyz) - target.xyz)
        turn = abs(np.dot(measured.wxyz, target.wxyz))
        return {"reached": bool(arrived and err <= (tolerance or .004)
                                and turn >= np.cos(np.deg2rad(2.)))}

    def get_gripper(self):
        width = self.station.jaw_width_m()
        if not np.isfinite(width) or not 0 <= width <= self.gripper_open_m + .002:
            raise Failed("invalid_measured_jaw_width")
        travel = self.gripper_open_m - self.gripper_closed_m
        return {"position": (width - self.gripper_closed_m) / travel}

    def contact(self, pose):
        self.contact_fault = True
        target = self.checked(read_hub_pose(pose))
        outcome = self.station.contact_step(target)
        if outcome not in {"reached", "contact", "stalled"}:
            raise Failed("invalid_contact_outcome")
        if outcome == "reached" and np.linalg.norm(np.asarray(self.station.read_pose().xyz) - target.xyz) > .003:
            outcome = "stalled"
        self.contact_fault = False
        return {"outcome": outcome}


class Runner:
    def __init__(self, station: Station, bounds: Bounds, *, gripper_open_m=.06, gripper_closed_m=0., advisor=None,
                 escalation_after=1, on_event=None, sensor_mode="rgb"):
        if not np.all(np.isfinite((gripper_open_m, gripper_closed_m))) or not 0 <= gripper_closed_m < gripper_open_m:
            raise ValueError("expected 0 <= gripper_closed_m < gripper_open_m")
        self.station = station
        self.hub = HubContext(station, bounds, gripper_open_m, gripper_closed_m)
        self.advisor = advisor
        if escalation_after < 1 or sensor_mode not in {"rgb", "depth"}:
            raise ValueError("invalid escalation threshold or sensor mode")
        self.escalation_after = escalation_after
        self.on_event = on_event
        self.localize = triangulate if sensor_mode == "rgb" else depth_position

    def emit(self, report, state):
        if self.on_event is not None:
            self.on_event({"step": report["step"], "state": state, "failure": report.get("failure"),
                           "recovery": report.get("recovery"), "rgb_delta_m": report.get("rgb_delta_m")})

    def observe(self):
        return self.station.capture("top"), self.station.capture("wrist")

    def run(self, steps):
        results = []
        for step in steps:
            report = {"step": step.name, "advance": False, "skills": {}}
            results.append(report)
            try:
                self.run_step(step, report)
                self.emit(report, "complete")
            except Exception as exc:
                report["failure"] = str(exc) or type(exc).__name__
                try:
                    self.station.stop()
                except Exception as stop_exc:
                    report["stop_error"] = str(stop_exc) or type(stop_exc).__name__
                self.emit(report, "blocked")
                break
        return {"passed": bool(results) and all(r["advance"] for r in results), "steps": results}

    def move(self, pose):
        if not self.hub.move(pose_dict(pose))["reached"]:
            raise Failed("motion_not_verified")

    def hover(self, point, step, rotation, report, key):
        result = approach_above_target.run(
            self.hub, {"center": vector(point), "extent": {"z": 0.}},
            clearance=step.hover, rotation=dict(zip("wxyz", rotation, strict=True)),
        )
        report["skills"][key] = result
        if result["route"] != "above":
            raise Failed(f"{key}: {result['detail']}")

    def grasp(self, step, point, rotation, report, suffix=""):
        tcp = point + [0., 0., step.marker_to_tcp_z]
        self.hover(tcp, step, rotation, report, f"source_hover{suffix}")
        if not callable(getattr(self.station, "jaw_width_m", None)):
            self.station.set_gripper(True)
            self.move(Pose(tuple(tcp), rotation))
            self.station.set_gripper(False)
            report["skills"][f"grasp{suffix}"] = {"route": "rgb_lift_check_pending"}
            return "held"
        result = recover_empty_grasp.run(
            self.hub, pose_dict(Pose(tuple(tcp), rotation)),
            pre_grasp_height_m=step.hover, max_total_retries=0,
        )
        report["skills"][f"grasp{suffix}"] = result
        return result["route"]

    def recovery(self, report, cause, actions, frames, *, skill_spec=None, advisor_source="model"):
        counts = report.setdefault("failure_counts", {})
        count = counts[cause] = counts.get(cause, 0) + 1
        menu = tuple(actions)
        use_model = self.advisor is not None and count >= self.escalation_after
        trace = {"cause": cause, "attempt": count, "via": advisor_source if use_model else "local"}
        report["recovery"] = {**trace, "status": "consulting" if use_model else "evaluating"}
        self.emit(report, "recovery")
        decision = {"action": menu[1], "reason": "configured recovery"} if len(menu) > 1 else {"action": "stop"}
        if use_model:
            try:
                evidence = {
                    "step": report["step"], "failure": cause, "failure_count": count, "views": ["top", "wrist"],
                    "allowed_actions": list(menu),
                }
                if "contact" in report:
                    evidence["contact"] = report["contact"]
                if skill_spec:
                    evidence["skill_spec"] = skill_spec
                decision = self.advisor(evidence, frames)
            except Exception as exc:
                decision = {"action": "stop", "reason": f"advisor error: {type(exc).__name__}"}
        if not isinstance(decision, dict) or decision.get("action") not in menu:
            decision = {"action": "stop", "reason": "unavailable action"}
        skill = {}
        if decision["action"] == "compose_skill":
            from .recovery_agent import valid_recovery_skill

            proposal = decision.get("skill")
            if skill_spec and valid_recovery_skill(proposal, skill_spec["operations"], skill_spec["required_order"]):
                skill = {"skill": proposal}
            else:
                decision = {"action": "stop", "reason": "invalid composed recovery skill"}
        report["recovery"] = {**trace, "status": "decided", "action": decision["action"],
                              "reason": str(decision.get("reason", ""))[:400], **skill}
        self.emit(report, "recovery")
        return decision["action"]

    def run_step(self, step, report):
        insertion = step.insertion
        if insertion is not None:
            if not callable(getattr(self.station, "contact_step", None)):
                raise Failed("contact_control_unavailable")
            if insertion.observe_opening is None:
                raise Failed("rgb_opening_verifier_unavailable")
            if not 0 < insertion.minimum_depth <= insertion.depth:
                raise Failed("invalid_insertion_depth")
        if (not np.isfinite(step.hover) or step.hover <= 0
                or not np.all(np.isfinite(step.seat_tolerance)) or min(step.seat_tolerance) <= 0):
            raise Failed("invalid_step_geometry")
        rotation = step.grasp_wxyz or self.station.read_pose().wxyz
        self.emit(report, "locate")
        start = self.localize(self.observe(), step.marker)
        if start is None:
            raise Failed("object_not_localized")
        self.emit(report, "grasp")
        route = self.grasp(step, start, rotation, report)
        max_retries = self.escalation_after if self.advisor is not None else 1
        for retry in range(max_retries):
            if route != "gave_up":
                break
            pose = self.station.read_pose()
            self.move(Pose((pose.xyz[0], pose.xyz[1], pose.xyz[2] + step.hover), pose.wxyz))
            if self.recovery(report, "empty_grasp", ("stop", "retry_grasp"), self.observe()) != "retry_grasp":
                break
            start = self.localize(self.observe(), step.marker)
            if start is None:
                break
            self.emit(report, "grasp")
            suffix = "_retry" if retry == 0 else f"_retry_{retry + 1}"
            route = self.grasp(step, start, rotation, report, suffix)
        if route != "held":
            raise Failed(f"grasp_{route}")

        held_at = self.station.read_pose()
        self.move(Pose((held_at.xyz[0], held_at.xyz[1], held_at.xyz[2] + step.hover), held_at.wxyz))
        held = self.localize(self.observe(), step.marker)
        tool = np.asarray(self.station.read_pose().xyz)
        if held is None or np.linalg.norm(held - tool + [0., 0., step.marker_to_tcp_z]) > .018:
            raise Failed("grasp_not_rgb_verified")
        report["rgb_grasp_verified"] = True

        expected = np.asarray(step.expected_marker)
        target = expected + [0., 0., step.marker_to_tcp_z]
        self.emit(report, "align")
        self.hover(target, step, rotation, report, "target_hover")
        self.emit(report, "mate")
        if insertion is not None:
            retreat = self.insert(insertion, report)
        else:
            self.move(Pose(tuple(target), rotation))
        self.emit(report, "release")
        self.station.set_gripper(True)
        if insertion is None:
            after = self.station.read_pose()
            retreat = Pose((after.xyz[0], after.xyz[1], after.xyz[2] + step.hover), after.wxyz)
        self.move(retreat)
        if step.inspection_pose is not None:
            self.move(step.inspection_pose)
        self.emit(report, "verify")
        for retry in range(max_retries + 1):
            if self.verify(step, report):
                break
            if (retry == max_retries
                    or self.recovery(report, "placement_unverified", ("stop", "rescan"), self.observe()) != "rescan"):
                raise Failed("placement_unverified")
            self.emit(report, "verify")
        report["advance"] = True

    def verify(self, step, report):
        center = self.localize(self.observe(), step.marker)
        if center is None:
            report["rgb_delta_m"] = None
            return False
        delta = center - step.expected_marker
        report["rgb_delta_m"] = delta.tolist()
        return np.linalg.norm(delta[:2]) <= step.seat_tolerance[0] and abs(delta[2]) <= step.seat_tolerance[1]

    def insert(self, spec, report, *, retry=0):
        mouth = spec.observe_opening(self.observe())
        if (mouth is None or np.shape(mouth) != (3,) or not np.all(np.isfinite(mouth))
                or np.linalg.norm(mouth - spec.mouth) > spec.mouth_tolerance):
            raise Failed("requested_opening_not_rgb_verified")
        inputs = dict(hole_centre=vector(mouth), hole_axis=vector(spec.inward),
                      peg_in_tcp=pose_dict(spec.tip_in_tcp), check_reach=False)
        aligned = align_pre_insert.run(self.hub, **inputs, standoff=spec.standoff)
        suffix = ("_retry" if retry == 1 else f"_retry_{retry}") if retry else ""
        report["skills"][f"pre_insert{suffix}"] = aligned
        if aligned["route"] != "aligned":
            raise Failed(f"pre_insert_{aligned['route']}")
        self.hub.contact_fault = False
        pushed = push_insert.run(
            self.hub, **inputs, pre_insert_pose=aligned["pre_insert_pose"],
            insert_depth=spec.depth, min_depth=spec.minimum_depth, finger_clear=spec.finger_clearance,
            push_step=spec.push_step, back_off=False,
        )
        report["skills"][f"guarded_push{suffix}"] = pushed
        if self.hub.contact_fault:
            raise Failed("contact_controller_failed")
        if pushed["route"] == "inserted":
            return read_hub_pose(aligned["pre_insert_pose"])
        withdraw = getattr(self.station, "withdraw_pose", None)
        read_width = getattr(self.station, "jaw_width_m", None)
        max_retries = self.escalation_after if self.advisor is not None else 1
        if (retry < max_retries and pushed["route"] == "stopped_short" and callable(withdraw)
                and callable(read_width) and read_width() > self.hub.gripper_closed_m + .003
                and self.recovery(report, "insertion_blocked", ("stop", "withdraw_and_retry"),
                                  self.observe()) == "withdraw_and_retry"):
            clear = self.hub.checked(read_hub_pose(aligned["pre_insert_pose"]))
            if (not withdraw(clear)
                    or np.linalg.norm(np.asarray(self.station.read_pose().xyz) - clear.xyz) > .004):
                raise Failed("withdrawal_not_verified")
            return self.insert(spec, report, retry=retry + 1)
        raise Failed(f"guarded_push_{pushed['route']}")
