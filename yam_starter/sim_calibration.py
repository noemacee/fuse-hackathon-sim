"""Load camera measurements and attach the optical frames to MuJoCo cameras."""

from dataclasses import dataclass
import json
from xml.etree.ElementTree import SubElement

import numpy as np
from scipy.spatial.transform import Rotation


OPTICAL_AXES = np.diag([1., -1., -1.])


def native_camera_rays(camera, size):
    """Return pinhole rays for a native RGB frame, with the configured display roll."""
    native = CameraCalibration.from_json(camera, "native RGB")
    width, height = size
    yy, xx = np.mgrid[:height, :width].astype(float)
    pixels = np.stack((xx, yy), axis=-1)
    pixels = (pixels + .5) * (np.asarray(native.resolution) / size) - .5
    rotate = camera.get("rotate_180", False)
    if rotate:
        pixels = np.asarray(native.resolution) - 1 - pixels
    optical = (pixels - native.intrinsics[:2, 2]) / native.intrinsics.diagonal()[:2]
    k1, k2, p1, p2, k3 = camera["distortion"]
    limit = float(camera.get("radial_limit", 2.0))

    def radial(radius):
        clipped = np.minimum(radius, limit)
        squared = clipped**2
        distorted = clipped * (1 + squared * (k1 + squared * (k2 + squared * k3)))
        slope = 1 + 3*k1*limit**2 + 5*k2*limit**4 + 7*k3*limit**6
        return distorted + np.maximum(radius - limit, 0.) * slope

    rays = optical.copy()
    for _ in range(4):
        x, y = np.moveaxis(rays, -1, 0)
        r2 = x*x + y*y
        offset = np.stack((2*p1*x*y + p2*(r2 + 2*x*x), p1*(r2 + 2*y*y) + 2*p2*x*y), axis=-1)
        centered = optical - offset
        magnitude = np.linalg.norm(centered, axis=-1)
        low, high = np.zeros_like(magnitude), np.full_like(magnitude, 3.)
        for _ in range(21):
            mid = (low + high) / 2
            above = radial(mid) >= magnitude
            low, high = np.where(above, low, mid), np.where(above, mid, high)
        rays = centered * np.divide((low + high) / 2, magnitude, out=np.ones_like(magnitude), where=magnitude > 0)[..., None]
    return -rays if rotate else rays


def native_render_intrinsics(camera):
    """Choose an oversized pinhole frustum containing the complete native image."""
    resolution = np.asarray(camera["resolution_px"])
    rays = native_camera_rays(camera, (100, 60))
    low, high = rays.min(axis=(0, 1)), rays.max(axis=(0, 1))
    focal = .96 * resolution / (high - low)
    k = np.eye(3)
    k[:2, :2] = np.diag(focal)
    k[:2, 2] = (resolution - 1) / 2 - focal * (low + high) / 2
    return k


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
