"""Contact-driven YAM insertion from a prepared Fuse tie-rod checkpoint."""

from contextlib import contextmanager
import json
from xml.etree.ElementTree import SubElement, fromstring, tostring

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .calibration import image_to_plane
from .core import Bounds, Failed, Runner
from .fuse_workcell import (
    PROFILES, TABLE, UP, YamRehearsal, as_calibration, build_scene, measure, project, recipe, seat_target, xyz, yaw,
)

ROD = "tie_rod_01"
BORE_Z = TABLE + .0014 * 97.5
BORE_RADIUS = .0014 * 4.7
STANDOFF = .023
JAM_OFFSET = np.array((.008, 0., 0.))
FORCE_TRIGGER_N = 3.0
FORCE_ABORT_N = 10.0


def contact_scene(profile):
    xml, assets = build_scene(profile)
    root = fromstring(xml)
    world = root.find("worldbody")
    rotation = yaw(np.deg2rad(profile.yaw_deg))
    for index, part in enumerate(recipe()):
        body = world.find(f"./body[@name='{part['name']}']")
        if part["name"] != ROD:
            body.remove(body.find("freejoint"))
        if index < 5:
            target = rotation.apply(part["target"]) + [*profile.xy, 0.]
            body.set("pos", xyz(target))
            body.set("quat", xyz((rotation * yaw(part["yaw"])).as_quat(scalar_first=True)))
    SubElement(root.find("equality"), "weld", name="trial_grasp", body1="link_6", body2=ROD,
               active="false", solref=".006 1", torquescale=".08")
    # In this prepared-grasp trial the weld stands in for fingertip retention.
    # The rod still collides with the entire fixture and every other part.
    for name in ("left_finger", "right_finger", "left_pad", "right_pad", "link_6"):
        SubElement(root.find("contact"), "exclude", body1=name, body2=ROD)
    return tostring(root, encoding="unicode"), assets


class ContactStation(YamRehearsal):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rod_id = self.model.body(ROD).id
        self.rod_address = self.model.jnt_qposadr[self.model.body_jntadr[self.rod_id]]
        self.weld = self.model.equality("trial_grasp").id
        self.data.ctrl[:6] = self.data.qpos[:6]
        self.data.ctrl[6] = .016

    def prepare_held_rod(self, base, tool, orient):
        joints = self.find_ik(tool, orient)
        if joints is None:
            raise Failed("Contact checkpoint is outside YAM reach")
        self.data.qpos[:6] = joints
        self.data.qpos[6:8] = .016
        address = self.rod_address
        self.data.qpos[address:address + 7] = np.r_[base, 1., 0., 0., 0.]
        self.mj.mj_forward(self.model, self.data)
        wrist = self.model.body("link_6").id
        wrist_rot = Rotation.from_quat(self.data.xquat[wrist], scalar_first=True)
        self.model.eq_data[self.weld, 3:10] = np.r_[
            wrist_rot.inv().apply(base - self.data.xpos[wrist]),
            wrist_rot.inv().as_quat(scalar_first=True),
        ]
        self.data.eq_active[self.weld] = True
        self.data.ctrl[:6] = joints
        self.mj.mj_forward(self.model, self.data)
        self.physics(45)

    def forces(self):
        force = np.zeros(6)
        rod_force = 0.
        other_force = 0.
        body = None
        for i, contact in enumerate(self.data.contact[:self.data.ncon]):
            a, b = [int(self.model.geom_bodyid[g]) for g in contact.geom]
            if self.rod_id not in (a, b) and not (a in self.robot_bodies or b in self.robot_bodies):
                continue
            self.mj.mj_contactForce(self.model, self.data, i, force)
            if self.rod_id in (a, b) and not (a in self.robot_bodies or b in self.robot_bodies):
                if force[0] > rod_force:
                    rod_force = float(force[0])
                    receiver = b if a == self.rod_id else a
                    geom = int(contact.geom[1] if a == self.rod_id else contact.geom[0])
                    body = self.model.body(receiver).name or self.model.geom(geom).name or "fixture"
            else:
                other_force = max(other_force, float(force[0]))
        return rod_force, body, other_force

    def physics(self, ticks, stop_force=None):
        peak = 0.
        struck = None
        for _ in range(ticks):
            self.mj.mj_step(self.model, self.data)
            normal, body, other = self.forces()
            if other > 4.:
                self.data.ctrl[:6] = self.data.qpos[:6]
                raise Failed(f"Unexpected arm or camera contact ({other:.1f} N)")
            if stop_force is not None and normal > FORCE_ABORT_N:
                self.data.ctrl[:6] = self.data.qpos[:6]
                raise Failed(f"Rod contact exceeded the trial limit ({normal:.1f} N)")
            if normal > peak:
                peak, struck = normal, body
            if stop_force is not None and normal >= stop_force:
                self.data.ctrl[:6] = self.data.qpos[:6]
                break
        return peak, struck

    def drive(self, target, orient, *, insertion=False):
        """Drive real model actuators. Only the insertion segment permits rim contact."""
        target = np.asarray(target)
        measured = self.read_pose()
        start = np.asarray(measured.xyz)
        count = max(1, int(np.ceil(np.linalg.norm(target - start) / (.0012 if insertion else .006))))
        rotate = Slerp([0., 1.], Rotation.concatenate([
            Rotation.from_quat(measured.wxyz, scalar_first=True), orient,
        ]))
        peak, struck = 0., None
        for index, point in enumerate(np.linspace(start, target, count + 1)[1:], 1):
            goal = self.solve(point, rotate(index / count), self.data.ctrl[:6])
            if goal is None:
                raise Failed(f"YAM actuator target unreachable at {point.round(3).tolist()}")
            if not insertion and self.sweep(self.data.qpos[:6].copy(), goal):
                raise Failed("Free-space or withdrawal path blocked")
            self.data.ctrl[:6] = goal
            force, body = self.physics(13 if insertion else 24, FORCE_TRIGGER_N if insertion else None)
            if force > peak:
                peak, struck = force, body
            if self.on_pose is not None and (not insertion or index % 5 == 0 or force >= FORCE_TRIGGER_N):
                self.on_pose(self)
            if insertion and force >= FORCE_TRIGGER_N:
                return "contact", peak, struck
        force, body = self.physics(54 if insertion else 105, FORCE_TRIGGER_N if insertion else None)
        if force > peak:
            peak, struck = force, body
        if insertion and force >= FORCE_TRIGGER_N:
            return "contact", peak, struck
        xyz_now = np.asarray(self.read_pose().xyz)
        if np.linalg.norm(xyz_now - target) > (.004 if insertion else .006):
            if insertion:
                return "stalled", peak, struck
            raise Failed(f"Arm did not reach the clear pose ({1000*np.linalg.norm(xyz_now-target):.1f} mm)")
        return "reached", peak, struck

    def drop(self):
        self.data.eq_active[self.weld] = False
        self.data.ctrl[6] = .024
        self.physics(95)


@contextmanager
def open_contact_trial(profile="nominal", *, depth=False, on_pose=None):
    import mujoco

    xml, assets = contact_scene(PROFILES[profile])
    model = mujoco.MjModel.from_xml_string(xml, assets)
    # Tune the simulation's position servo for this slow Cartesian trial.
    model.actuator_gainprm[:6, 0] *= 3.
    model.actuator_biasprm[:6, 1] *= 3.
    model.actuator_biasprm[:6, 2] *= 1.5
    with mujoco.Renderer(model, width=840, height=630) as renderer:
        yield ContactStation(mujoco, model, mujoco.MjData(model), renderer, depth=depth, on_pose=on_pose)


def observe_open_bore(frame, prior):
    center = project(frame, prior)
    edge = project(frame, prior + [BORE_RADIUS, 0, 0])
    if center is None or edge is None:
        raise Failed("Requested bore is outside the top view")
    radius = float(np.linalg.norm(edge - center))
    gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
    u0, v0 = np.rint(center).astype(int)
    n = int(np.ceil(radius * 2.5))
    best = None
    for v in np.arange(v0 - n // 2, v0 + n // 2 + 1):
        for u in np.arange(u0 - n // 2, u0 + n // 2 + 1):
            if np.linalg.norm(np.array((u, v)) - center) > .65 * radius:
                continue
            if u - n < 0 or v - n < 0 or u + n >= gray.shape[1] or v + n >= gray.shape[0]:
                continue
            ys, xs = np.ogrid[-n:n+1, -n:n+1]
            r = np.hypot(xs, ys)
            sample = gray[v-n:v+n+1, u-n:u+n+1]
            inner = float(np.median(sample[r <= .7 * radius]))
            rim = float(np.median(sample[(r >= 1.12 * radius) & (r <= 1.5 * radius)]))
            neighborhood = float(np.mean(sample[r <= .9 * radius]))
            if rim - inner < 30 or inner > 120:
                continue
            score = rim - neighborhood - 3. * np.linalg.norm(np.array((u, v)) - center)
            if best is None or score > best[0]:
                best = score, (u, v)
    if best is None:
        raise Failed("RGB could not confirm an open bore at the requested slot")
    return image_to_plane(frame, best[1], prior[2])


def run_contact_trial(station, *, jams=1, advisor=None, on_event=None, mode="rgb"):
    if not 0 <= jams <= 2:
        raise ValueError("Contact trial supports zero, one, or two deliberate misalignment attempts")
    runner = Runner(station, Bounds((-.7, -.6, .79), (.7, .6, 1.45)),
                    advisor=advisor, escalation_after=2, on_event=on_event)
    step = {"step": "Tie Rod 01", "advance": False}
    attempts = []
    seat = None

    def emit(state):
        runner.emit(step, state)

    try:
        emit("locate")
        fit, elapsed = station.calibrate()
        if on_event is not None:
            on_event({"state": "calibration", "calibration": as_calibration(fit, elapsed)})
        part = recipe()[5]
        seat, _ = seat_target(part, fit)
        prior = np.r_[seat[:2], BORE_Z]
        overview = np.array((0., -.135, 1.141))
        station.move(overview, station.tool_down(overview), pace=3)
        mouth = observe_open_bore(station.capture("top"), prior)
        clear = mouth + [.0, .0, STANDOFF]
        lift = np.array((0., 0., part["grasp_height"] + .013))
        orient = station.tool_down(clear + lift)
        emit("grasp")
        station.prepare_held_rod(clear, clear + lift, orient)

        for index in range(3):
            # Inject a calibration-error-like offset in the commanded target only.
            target = mouth + (JAM_OFFSET if index < jams else 0.)
            clear = target + STANDOFF * UP
            emit("align")
            station.drive(clear + lift, orient)
            seated_tcp = np.r_[target[:2], seat[2]] + lift
            emit("mate")
            outcome, peak, obstacle = station.drive(seated_tcp, orient, insertion=True)
            actual_z = station.read_pose().xyz[2]
            attempt = {"index": index + 1, "outcome": outcome, "peak_normal_n": peak,
                       "contact_body": obstacle, "offset_mm": 8 if index < jams else 0,
                       "tcp_above_seat_mm": float(1000. * (actual_z - seated_tcp[2]))}
            attempts.append(attempt)
            if outcome == "contact":
                step["contact"] = {key: attempt[key] for key in ("contact_body", "peak_normal_n", "tcp_above_seat_mm")}
            if outcome == "contact" and obstacle and on_event is not None:
                on_event({"state": "contact", "contact": dict(attempt)})
            if actual_z <= seated_tcp[2] + .003 and index >= jams:
                break
            if index == 2 or outcome not in {"contact", "stalled"}:
                raise Failed("Guarded push did not seat the rod")
            if runner.recovery(step, "insertion_blocked", ("stop", "withdraw_and_retry"),
                               station.observe()) != "withdraw_and_retry":
                raise Failed("Recovery stopped at contact")
            current = np.asarray(station.read_pose().xyz)
            retreat = np.r_[current[:2], clear[2] + lift[2] + .012]
            # Retract on the same axis before moving sideways or inspecting.
            station.drive(retreat, orient, insertion=False)
            if station.forces()[0] > FORCE_TRIGGER_N or not station.data.eq_active[station.weld]:
                raise Failed("Withdrawal did not clear contact while retaining the rod")
            attempt["withdrawal_verified"] = True
            inspect = np.r_[mouth[:2] - [.075, .115], retreat[2]]
            station.drive(inspect, station.tool_down(inspect))
            mouth = observe_open_bore(station.capture("top"), prior)
            attempt["rgb_opening_verified"] = True
        else:
            raise Failed("Rod did not reach its seating depth")

        emit("release")
        station.drop()
        current = np.asarray(station.read_pose().xyz)
        station.drive(np.r_[current[:2], BORE_Z + STANDOFF + lift[2]], orient)
        emit("verify")
        expected = np.r_[mouth[:2], seat[2] + part["marker_local"][2]]
        for shift in ((.03, -.105, .165), (-.095, -.095, .17), (.09, -.095, .19)):
            scan = expected + shift
            try:
                station.drive(scan, station.tool_down(scan))
            except Failed:
                continue
            seen = measure(station.observe(), expected, mode)
            if seen is not None and np.linalg.norm(seen[:2] - expected[:2]) < .003 and abs(seen[2] - expected[2]) < .003:
                step["rgb_delta_m"] = (seen - expected).tolist()
                step["advance"] = True
                emit("complete")
                break
        if not step["advance"]:
            raise Failed("Fresh views did not verify seating")
    except Failed as exc:
        step["failure"] = str(exc)
        emit("blocked")
    score = None
    if seat is not None and not station.data.eq_active[station.weld]:
        delta = station.data.xpos[station.rod_id] - seat
        axis = station.data.xmat[station.rod_id].reshape(3, 3)[:, 2]
        score = {"position_delta_mm": (1000. * delta).tolist(),
                 "tilt_deg": float(np.rad2deg(np.arccos(np.clip(axis[2], -1., 1.))))}
    return {"passed": step["advance"], "mode": "actuator-driven contact trial",
            "attempts": attempts, "steps": [step], "mujoco_score": score}


if __name__ == "__main__":
    with open_contact_trial() as trial:
        print(json.dumps(run_contact_trial(trial), indent=2))
