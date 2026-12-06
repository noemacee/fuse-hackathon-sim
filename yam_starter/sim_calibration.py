"""Load camera measurements and attach the optical frames to MuJoCo cameras."""

from dataclasses import dataclass
import json
from xml.etree.ElementTree import SubElement

import numpy as np
from scipy.spatial.transform import Rotation


OPTICAL_AXES = np.diag([1., -1., -1.])


def numbers(values):
    return " ".join(f"{value:.12g}" for value in values)


def rigid_transform(value, label):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1.)):
        raise ValueError(f"{label} must be a rigid 4×4 transform")
    return matrix


@dataclass(frozen=True)
class CameraCalibration:
    intrinsics: np.ndarray
    resolution: tuple[int, int]

    @classmethod
    def from_json(cls, spec, label):
        k = np.asarray(spec["intrinsics"], dtype=float)
        width, height = spec["resolution_px"]
        if (k.shape != (3, 3) or not np.isfinite(k).all() or not np.allclose(k[2], [0, 0, 1])
                or not np.isclose(k[0, 1], 0) or not np.isclose(k[1, 0], 0) or min(k[0, 0], k[1, 1]) <= 0):
            raise ValueError(f"{label} needs a finite pinhole camera matrix with positive focal lengths")
        if type(width) is not int or type(height) is not int or min(width, height) < 2:
            raise ValueError(f"{label} needs a resolution in whole pixels")
        return cls(k, (width, height))

    def add_camera(self, parent, name, parent_from_camera):
        width, height = self.resolution
        k = self.intrinsics
        rotation = parent_from_camera[:3, :3] @ OPTICAL_AXES
        return SubElement(
            parent, "camera", name=name, mode="fixed", pos=numbers(parent_from_camera[:3, 3]),
            quat=numbers(Rotation.from_matrix(rotation).as_quat(scalar_first=True)), resolution=f"{width} {height}",
            sensorsize=numbers(np.array(self.resolution) * .0001),
            focalpixel=numbers((k[0, 0], k[1, 1])),
            principalpixel=numbers(((width - 1) / 2 - k[0, 2], (height - 1) / 2 - k[1, 2])),
        )


@dataclass(frozen=True)
class SimCalibration:
    top: CameraCalibration
    wrist: CameraCalibration
    base_from_top: np.ndarray
    tcp_from_wrist: np.ndarray
    base_from_board: np.ndarray

    @classmethod
    def load(cls, path):
        raw = json.loads(path.read_text())
        try:
            return cls(*(CameraCalibration.from_json(raw["cameras"][role], role) for role in ("top", "wrist")),
                       *(rigid_transform(raw[key], key) for key in ("base_from_top", "tcp_from_wrist", "base_from_board")))
        except KeyError as exc:
            raise ValueError(f"Missing calibration field {exc}. Rerun solve_apriltag_rig on the source dataset.") from exc

    def add_cameras(self, base_body, tcp_body):
        """Add cameras to bodies aligned with the robot base and calibrated TCP."""
        self.top.add_camera(base_body, "top", self.base_from_top)
        self.wrist.add_camera(tcp_body, "wrist", self.tcp_from_wrist)

    def apply_to_yam(self, root):
        """Replace only the optical cameras in the built-in workcell."""
        world = root.find("worldbody")
        arm = world.find("./body[@name='arm']")
        tcp_body = next(body for body in arm.iter("body") if body.find("./site[@name='grasp_site']") is not None)
        site = tcp_body.find("./site[@name='grasp_site']")
        wrist_mount = arm.find(".//body[@name='wrist_camera']")
        world.remove(world.find("./camera[@name='top']"))
        wrist_mount.remove(wrist_mount.find("./camera[@name='wrist']"))
        self.top.add_camera(world, "top", xml_pose(arm) @ self.base_from_top)
        self.wrist.add_camera(tcp_body, "wrist", xml_pose(site) @ self.tcp_from_wrist)
        width, height = (max(values) for values in zip(self.top.resolution, self.wrist.resolution))
        buffer = root.find("./visual/global")
        buffer.set("offwidth", str(max(width, int(buffer.get("offwidth", "0")))))
        buffer.set("offheight", str(max(height, int(buffer.get("offheight", "0")))))


def xml_pose(element):
    transform = np.eye(4)
    quat = np.fromstring(element.get("quat", "1 0 0 0"), sep=" ")
    transform[:3, :3] = Rotation.from_quat(quat, scalar_first=True).as_matrix()
    transform[:3, 3] = np.fromstring(element.get("pos", "0 0 0"), sep=" ")
    return transform
