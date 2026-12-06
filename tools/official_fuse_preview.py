"""Read the official Fuse simulator's camera streams without owning its process."""

from contextlib import contextmanager
from http.client import HTTPException, parse_headers
from types import SimpleNamespace
from urllib.request import urlopen

import cv2
import numpy as np

from yam_starter.core import Failed


class OfficialFusePreview:
    preview_only = True
    station_kind = "Official Fuse simulator"
    control_page = "http://127.0.0.1:8098/"

    def capture(self, role):
        if role not in ("top", "wrist"):
            raise Failed(f"Unknown simulator camera {role}")
        try:
            with urlopen(f"{self.control_page}stream?camera={role}", timeout=2.) as stream:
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
            return SimpleNamespace(rgb=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        except (OSError, HTTPException, ValueError, TypeError) as exc:
            raise Failed(f"Official simulator {role} feed unavailable on port 8098: {exc}") from exc


@contextmanager
def sim():
    yield OfficialFusePreview(), None, ()
