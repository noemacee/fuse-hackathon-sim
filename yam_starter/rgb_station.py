"""Calibrated top and wrist RGB for a real driver or event simulator."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .core import Failed, Frame


@dataclass(frozen=True)
class Camera:
    read_rgb: Callable[[], np.ndarray]
    intrinsics: np.ndarray
    mount_from_camera: np.ndarray
    distortion: np.ndarray | None = None
    read_depth_m: Callable[[], np.ndarray] | None = None

    def capture(self, world_from_mount):
        rgb = self.read_rgb()
        if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise Failed("rgb_frame_unavailable")
        depth = self.read_depth_m() if self.read_depth_m is not None else None
        if depth is not None and np.shape(depth) != rgb.shape[:2]:
            raise Failed("depth_not_registered_to_rgb")
        if self.distortion is not None:
            rgb = cv2.undistort(rgb, self.intrinsics, self.distortion)
            if depth is not None:
                h, w = depth.shape
                mx, my = cv2.initUndistortRectifyMap(self.intrinsics, self.distortion, None, self.intrinsics,
                                                     (w, h), cv2.CV_32FC1)
                depth = cv2.remap(depth, mx, my, cv2.INTER_NEAREST)
        return Frame(rgb.copy(), self.intrinsics, world_from_mount @ self.mount_from_camera,
                     None if depth is None else depth.copy())


def open_cv_reader(device):
    capture = cv2.VideoCapture(device)
    if not capture.isOpened():
        capture.release()
        raise Failed(f"camera_unavailable: {device}")

    def read_rgb():
        ok, bgr = capture.read()
        if not ok:
            raise Failed(f"frame_unavailable: {device}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    return read_rgb, capture.release


def mujoco_frame(model, data, renderer, camera_name, *, depth=False):
    renderer.update_scene(data, camera=camera_name)
    rgb = renderer.render().copy()
    h, w = rgb.shape[:2]
    cam = model.camera(camera_name).id
    cx, cy = (w - 1) / 2, (h - 1) / 2
    if np.all(model.cam_sensorsize[cam] > 0):
        pixels_per_length = np.asarray([w, h]) / model.cam_sensorsize[cam]
        fx, fy = model.cam_intrinsic[cam, :2] * pixels_per_length
        cx, cy = np.array([cx, cy]) - model.cam_intrinsic[cam, 2:] * pixels_per_length
    else:
        fx = fy = h / (2 * np.tan(np.deg2rad(model.cam_fovy[cam]) / 2))
    intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    transform = np.eye(4)
    transform[:3, :3] = data.cam_xmat[cam].reshape(3, 3) @ np.diag([1., -1., -1.])
    transform[:3, 3] = data.cam_xpos[cam]
    depth_m = None
    if depth:
        renderer.enable_depth_rendering()
        try:
            depth_m = renderer.render().copy()
        finally:
            renderer.disable_depth_rendering()
    return Frame(rgb, intrinsics, transform, depth_m)


@contextmanager
def mujoco_renderers(model):
    import mujoco

    sizes = {}
    for role in ("top", "wrist"):
        camera = model.camera(role).id
        sizes[role] = tuple(model.cam_resolution[camera]) if np.all(model.cam_sensorsize[camera] > 0) else (840, 630)
    with ExitStack() as stack:
        renderers = {size: stack.enter_context(mujoco.Renderer(model, width=size[0], height=size[1]))
                     for size in set(sizes.values())}
        yield {role: renderers[size] for role, size in sizes.items()}


class RgbStation:
    def __init__(self, driver, *, top: Camera, wrist: Camera):
        self.top = top
        self.wrist = wrist
        self.read_pose = driver.read_pose
        self.move_pose = driver.move_pose
        self.set_gripper = driver.set_gripper
        self.stop = driver.stop
        for capability in ("jaw_width_m", "contact_step", "withdraw_pose"):
            method = getattr(driver, capability, None)
            if callable(method):
                setattr(self, capability, method)

    def capture(self, role):
        if role == "top":
            return self.top.capture(np.eye(4))
        if role != "wrist":
            raise ValueError(f"unknown camera role: {role}")
        before = self.read_pose()
        world_from_tcp = np.eye(4)
        world_from_tcp[:3, :3] = Rotation.from_quat(before.wxyz, scalar_first=True).as_matrix()
        world_from_tcp[:3, 3] = before.xyz
        frame = self.wrist.capture(world_from_tcp)
        after = self.read_pose()
        if (np.linalg.norm(np.asarray(before.xyz) - after.xyz) > .001
                or abs(np.dot(before.wxyz, after.wxyz)) < np.cos(np.deg2rad(.25))):
            raise Failed("arm_moved_during_wrist_capture")
        return frame
