"""Camera-only dashboard adapter for the USB cameras on the event Mac."""

import atexit
from contextlib import ExitStack, contextmanager
from shutil import which
from subprocess import DEVNULL, PIPE, Popen, TimeoutExpired
from threading import Condition, Thread
from time import monotonic
from types import SimpleNamespace

import numpy as np

from yam_starter.core import Failed
from tools.mac_yam_pose import YAMPose
from tools.mac_pose_views import PoseViews

FRAME_SHAPE = (360, 640, 3)
FRAME_BYTES = int(np.prod(FRAME_SHAPE))


class Feed:
    def __init__(self, executable, name, size, filters):
        self.name = name
        self.changed = Condition()
        self.latest = None
        self.updated_at = 0.
        self.process = Popen(
            [executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "avfoundation",
             "-framerate", "30", "-video_size", size, "-pixel_format", "uyvy422",
             "-i", f"{name}:none", "-vf", filters, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
            stdin=DEVNULL, stdout=PIPE,
        )
        Thread(target=self.read, daemon=True).start()

    def read(self):
        while data := self.process.stdout.read(FRAME_BYTES):
            if len(data) != FRAME_BYTES:
                break
            frame = np.frombuffer(data, np.uint8).reshape(FRAME_SHAPE)
            with self.changed:
                self.latest = frame
                self.updated_at = monotonic()
                self.changed.notify_all()
        with self.changed:
            self.changed.notify_all()

    def capture(self):
        with self.changed:
            self.changed.wait_for(lambda: self.latest is not None or self.process.poll() is not None, timeout=6)
            if self.latest is None or monotonic() - self.updated_at > 2.:
                raise Failed(f"No fresh RGB from {self.name}")
            return SimpleNamespace(rgb=self.latest)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()


class MacPreview:
    preview_only = True
    preview_rotation_deg = 180
    station_kind = "Live USB RGB · read-only YAM"

    def __init__(self, stack):
        executable = which("ffmpeg")
        if executable is None:
            raise Failed("Install FFmpeg to open the Mac camera preview.")
        self.feeds = {}
        for role, name, size, filters in (
            ("top", "Innomaker-U20CAM-1080p-S1", "1920x1080", "fps=12,scale=640:360"),
            ("wrist", "ZED-M", "2560x720", "crop=iw/2:ih:0:0,fps=12,scale=640:360"),
        ):
            feed = Feed(executable, name, size, filters)
            stack.callback(feed.close)
            self.feeds[role] = feed
        for feed in self.feeds.values():
            feed.capture()
        self.pose = YAMPose()
        stack.callback(self.pose.close)
        self.stack = stack
        self.views = None

    def capture(self, role):
        return self.feeds[role].capture()

    def preview_pose(self):
        return self.pose.snapshot()

    def preview_pose_views(self, pose):
        if "joints_deg" not in pose:
            return {}
        if self.views is None:
            self.views = PoseViews()
            self.stack.callback(self.views.close)
        return self.views.render(pose["joints_deg"])


_preview = None


@contextmanager
def real():
    global _preview
    if _preview is None:
        stack = ExitStack()
        try:
            _preview = MacPreview(stack)
        except BaseException:
            stack.close()
            raise
        atexit.register(stack.close)
    yield _preview, None, ()
