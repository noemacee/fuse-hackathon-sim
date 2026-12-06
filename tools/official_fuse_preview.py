"""Read the official Fuse camera and arm services without owning their devices."""

from contextlib import contextmanager
from functools import lru_cache
from http.client import HTTPException, parse_headers
import json
import os
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import cv2
import numpy as np

from yam_starter.core import Failed
from yam_starter.sim_calibration import CameraCalibration, native_camera_rays, native_render_intrinsics
from tools.mac_pose_views import PoseViews


def read_image(url):
    with urlopen(url, timeout=2.) as stream:
        for _ in range(3):
            line = stream.readline(128)
            if line == b"\r\n":
                line = stream.readline(128)
            if line.rstrip() != b"--frame":
                raise ValueError("invalid stream boundary")
            length = int(parse_headers(stream)["Content-Length"])
            if not 0 <= length <= 2_000_000:
                raise ValueError("invalid JPEG length")
            if length:
                jpeg = stream.read(length)
                break
        else:
            raise ValueError("no JPEG received")
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("invalid JPEG")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


@lru_cache(maxsize=4)
def sim_lens_map(path, role, size):
    camera = json.loads(Path(path).read_text())["cameras"][role]
    rays = native_camera_rays(camera, size)
    k = native_render_intrinsics(camera)
    pixels = rays * k.diagonal()[:2] + k[:2, 2]
    source = ((pixels + .5) * (np.asarray(size) / camera["resolution_px"]) - .5).astype(np.float32)
    return cv2.convertMaps(source, None, cv2.CV_16SC2)


class OfficialFusePreview:
    preview_only = True
    station_kind = "Official Fuse simulator"
    control_page = os.environ.get("YAM_OFFICIAL_SIM_URL", "http://127.0.0.1:8098").rstrip("/") + "/"

    def capture(self, role):
        if role not in ("top", "wrist"):
            raise Failed(f"Unknown simulator camera {role}")
        try:
            rgb = read_image(f"{self.control_page}stream?camera={role}")
            if path := os.environ.get("YAM_SIM_NATIVE_CAMERAS"):
                maps = sim_lens_map(path, role, rgb.shape[1::-1])
                rgb = cv2.remap(rgb, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            return SimpleNamespace(rgb=rgb)
        except (OSError, HTTPException, ValueError, TypeError) as exc:
            raise Failed(f"Official simulator {role} feed unavailable at {self.control_page}: {exc}") from exc


@contextmanager
def sim():
    yield OfficialFusePreview(), None, ()


class OfficialRealPreview:
    preview_only = True
    station_kind = "Official cameras · read-only arm state"

    def __init__(self):
        self.views = None
        path = os.environ.get("YAM_OFFICIAL_CAMERAS")
        self.camera_maps = {}
        if path:
            for role, data in json.loads(Path(path).read_text())["cameras"].items():
                camera = CameraCalibration.from_json(data, role)
                k, d = camera.intrinsics, np.asarray(data["distortion"], dtype=float)
                rectified = np.asarray(data.get("rectified_intrinsics", k), dtype=float)
                maps = cv2.initUndistortRectifyMap(k, d, None, rectified, camera.resolution, cv2.CV_16SC2)
                self.camera_maps[role] = (camera.resolution, maps, data.get("rotate_180", False))

    def capture(self, role):
        port = {"top": 8090, "wrist": 8091}[role]
        try:
            image = read_image(f"http://127.0.0.1:{port}/stream")
            if role in self.camera_maps:
                resolution, maps, rotate = self.camera_maps[role]
                if image.shape[1::-1] != resolution:
                    raise ValueError(f"frame size {image.shape[1::-1]} differs from calibration size {resolution}")
                image = cv2.remap(image, *maps, cv2.INTER_LINEAR)
                if rotate:
                    image = cv2.rotate(image, cv2.ROTATE_180)
            elif role == "wrist":
                image = cv2.rotate(image, cv2.ROTATE_180)
            return SimpleNamespace(rgb=image)
        except (OSError, HTTPException, ValueError, TypeError) as exc:
            raise Failed(f"Official {role} feed unavailable on port {port}: {exc}") from exc

    def preview_pose(self):
        try:
            with urlopen("http://127.0.0.1:8095/state", timeout=1.) as reply:
                state = json.load(reply)
            degrees = np.rad2deg(np.asarray(state["q"][:6]))
            tool = state["tool"]
            if len(degrees) != 6 or not np.isfinite(degrees).all():
                raise ValueError("invalid joint feedback")
        except (OSError, HTTPException, ValueError, KeyError, TypeError) as exc:
            return {"status": f"Official arm state unavailable · {exc}"}
        if self.views is None:
            self.views = PoseViews()
        ids = [self.views.model.joint(f"joint{i}").id for i in range(1, 7)]
        lower, upper = np.rad2deg(self.views.model.jnt_range[ids]).T
        return {
            "status": state.get("message") or "Live · official arm server",
            "joints_deg": degrees.tolist(),
            "tcp_xyz_m": tool["xyz"],
            "tcp_pitch_yaw_deg": [tool["pitch"], tool["yaw"]],
            "limit_margin_deg": np.minimum(degrees - lower, upper - degrees).tolist(),
        }

    def preview_pose_views(self, pose):
        return self.views.render(pose["joints_deg"]) if "joints_deg" in pose else {}


_real = OfficialRealPreview()


@contextmanager
def real():
    yield _real, None, ()
