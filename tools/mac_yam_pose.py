"""Read stationary YAM joint telemetry through the event's Candlelight bridge."""

from math import isfinite
from pathlib import Path
from struct import pack, unpack
from threading import Event, Lock, Thread
from time import monotonic

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

MODEL = Path(__file__).resolve().parents[1] / "yam_starter/assets/yam4310/yam_linear_4310.xml"
READ_REGISTER = 0x33
MOTOR_POSITION = 80


class YAMPose:
    def __init__(self):
        self.stop = Event()
        self.lock = Lock()
        self.latest = {"status": "Connecting to Candlelight"}
        self.updated_at = 0.
        self.worker = Thread(target=self.run, daemon=True)
        self.worker.start()

    def close(self):
        self.stop.set()
        self.worker.join(timeout=2)

    def snapshot(self):
        with self.lock:
            if "joints_deg" in self.latest and monotonic() - self.updated_at > 2.:
                return {"status": "Waiting for fresh joint positions"}
            return self.latest.copy()

    def publish(self, **values):
        with self.lock:
            self.latest = values
            self.updated_at = monotonic()

    def run(self):
        try:
            import usb.core
            import usb.util
            from usb.backend.libusb1 import get_backend
        except ImportError:
            self.publish(status="PyUSB is unavailable")
            return
        model = mujoco.MjModel.from_xml_path(str(MODEL))
        data = mujoco.MjData(model)
        ids = np.array([model.joint(f"joint{i}").id for i in range(1, 7)])
        addresses = model.jnt_qposadr[ids]
        lower, upper = np.rad2deg(model.jnt_range[ids]).T
        backend = get_backend(find_library=lambda _: "/opt/homebrew/lib/libusb-1.0.0.dylib")
        if backend is None:
            self.publish(status="Homebrew libusb is unavailable")
            return
        while not self.stop.is_set():
            device = usb.core.find(idVendor=0x1d50, idProduct=0x606f, backend=backend)
            if device is None:
                self.publish(status="Candlelight is disconnected")
                self.stop.wait(2.)
                continue
            claimed = False
            started = False
            try:
                usb.util.claim_interface(device, 0)
                claimed = True
                device.ctrl_transfer(0x41, 0, 1, 0, pack("<I", 0xbeef), timeout=300)
                fields = unpack("<10I", device.ctrl_transfer(0xc1, 4, 0, 0, 40, timeout=300))
                if fields[1] != 160_000_000 or not fields[0] & 8:
                    self.publish(status="Unexpected Candlelight clock or capabilities")
                    return
                # 160 MHz divided by 8 prescaler and 20 time quanta is 1 Mbit/s.
                device.ctrl_transfer(0x41, 1, 0, 0, pack("<5I", 1, 15, 3, 1, 8), timeout=300)
                device.ctrl_transfer(0x41, 2, 0, 0, pack("<II", 1, 8), timeout=300)
                started = True
                while not self.stop.is_set():
                    joints = [self.read_position(device, usb.core, motor) for motor in range(1, 7)]
                    if any(value is None for value in joints):
                        self.publish(status="Waiting for all six YAM joint replies")
                    else:
                        q = (np.array(joints) + np.pi) % (2 * np.pi) - np.pi
                        degrees = np.rad2deg(q)
                        data.qpos[addresses] = q
                        mujoco.mj_kinematics(model, data)
                        grasp = data.site("grasp_site")
                        quat = Rotation.from_matrix(grasp.xmat.reshape(3, 3)).as_quat(scalar_first=True)
                        margins = np.minimum(degrees - lower, upper - degrees)
                        self.publish(status="Live · joint zeros and TCP unverified",
                                     joints_deg=np.round(degrees, 2).tolist(),
                                     tcp_xyz_m=np.round(grasp.xpos, 4).tolist(),
                                     tcp_wxyz=np.round(quat, 4).tolist(),
                                     limit_margin_deg=np.round(margins, 2).tolist())
                    self.stop.wait(.35)
            except usb.core.USBError as exc:
                self.publish(status=f"Candlelight unavailable · {exc}")
            finally:
                try:
                    if started:
                        device.ctrl_transfer(0x41, 2, 0, 0, pack("<II", 0, 0), timeout=300)
                    if claimed:
                        usb.util.release_interface(device, 0)
                except usb.core.USBError:
                    pass
                usb.util.dispose_resources(device)
            self.stop.wait(2.)

    def read_position(self, device, usb_core, motor):
        payload = bytes([motor, 0, READ_REGISTER, MOTOR_POSITION, 0, 0, 0, 0])
        # Only DM register reads are transmitted. No motor or gripper control frames.
        device.write(0x02, pack("<IIBBBB8s", motor, 0x7ff, 8, 0, 0, 0, payload), timeout=120)
        until = monotonic() + .12
        while monotonic() < until:
            try:
                data = bytes(device.read(0x81, 64, timeout=30))
            except usb_core.USBTimeoutError:
                continue
            if len(data) < 20:
                continue
            echo, can_id, length, channel, _, _, reply = unpack("<IIBBBB8s", data[:20])
            if (echo, can_id, length, channel) == (0xffffffff, motor + 0x10, 8, 0) and reply[:4] == payload[:4]:
                position, = unpack("<f", reply[4:])
                return position if isfinite(position) else None
        return None
