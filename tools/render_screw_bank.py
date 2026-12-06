"""Build a MuJoCo screw and render silhouette references with known shaft axes."""

import argparse
import base64
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from tools.screw_camera import describe_contour


SIZE = 480
FOV = 42.
ELEVATIONS = (-55, -45, -35, -25, -15, -5, 5, 15, 25, 35, 45, 55)


def model_xml(views, *, shaft_length=.69, shaft_radius=.23):
    """Use head diameter as the unit of length."""
    theta = np.linspace(0., 2 * np.pi, 96, endpoint=False)
    flat_angle = (theta + np.pi / 6) % (np.pi / 3) - np.pi / 6
    socket = .18 / np.cos(flat_angle)
    end = .16 + shaft_length
    rings = [(0., -.006), (socket, -.006), (socket, -.035), (.445, -.035),
             (.49, -.013), (.50, .018), (.50, .105), (.46, .155),
             (.245, .16), (.216, .21)]
    for z in np.arange(.24, end - .045, .066):
        rings.extend(((shaft_radius - .022, z), (shaft_radius, z + .025)))
    rings.extend(((shaft_radius, end - .026), (shaft_radius - .04, end), (0., end)))
    vertices = np.concatenate([
        np.column_stack((radius * np.cos(theta), radius * np.sin(theta), np.full(theta.size, z)))
        for radius, z in rings
    ])
    sides = theta.size
    faces = []
    for ring in range(len(rings) - 1):
        for side in range(sides):
            a = ring * sides + side
            b = ring * sides + (side + 1) % sides
            if ring:
                faces.append((a, b, a + sides))
            if ring < len(rings) - 2:
                faces.append((b, b + sides, a + sides))
    cameras = "\n".join(
        f'<camera name="view{i}" pos="{numbers(position)}" xyaxes="{numbers(axes.ravel())}" fovy="{FOV}"/>'
        for i, (position, axes) in enumerate(views)
    )
    return f'''<mujoco model="round-head socket screw">
      <visual><global offwidth="{SIZE}" offheight="{SIZE}"/></visual>
      <asset><mesh name="screw" vertex="{numbers(vertices.ravel())}"
        face="{numbers(np.asarray(faces).ravel())}"/><material name="steel"
        rgba=".61 .63 .66 1" specular=".7" shininess=".55"/></asset>
      <worldbody>
        <light pos="1 -2 3" dir="-1 2 -2" diffuse=".8 .8 .8"/>
        <light pos="-2 1 1" dir="2 -1 -.6" diffuse=".45 .45 .45"/>
        <geom name="screw" type="mesh" mesh="screw" material="steel"/>
        {cameras}
      </worldbody>
    </mujoco>'''


def numbers(array):
    return " ".join(map(str, np.round(array, 7)))


def camera(elevation, roll):
    angle, roll = np.deg2rad([elevation, roll])
    forward = np.array([-np.cos(angle), 0., -np.sin(angle)])
    position = np.array([0., 0., .4]) - 2.75 * forward
    right = np.array([0., 1., 0.])
    up = np.cross(right, forward)
    axes = np.stack((np.cos(roll) * right + np.sin(roll) * up,
                     -np.sin(roll) * right + np.cos(roll) * up))
    return position, axes


def projected_shaft(view):
    position, axes = view
    points = np.array([[0, 0, .16], [0, 0, .70]]) - position
    distance = points @ np.cross(axes[1], axes[0])
    image = ((points @ axes.T) / distance[:, None]) * [1., -1.]
    dx, dy = image[1] - image[0]
    return float(np.degrees(np.arctan2(dy, dx)) % 180)


def render_views(views, xml):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=SIZE, width=SIZE) as renderer:
        for i, view in enumerate(views):
            renderer.update_scene(data, camera=f"view{i}")
            rgb = renderer.render()
            renderer.enable_segmentation_rendering()
            labels = renderer.render()
            renderer.disable_segmentation_rendering()
            mask = ((labels[:, :, 0] == 0) & (labels[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)).astype(np.uint8)
            yield cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), mask, projected_shaft(view)


def save_bank(directory):
    directory.mkdir(parents=True, exist_ok=True)
    views = [camera(elevation, 0) for elevation in ELEVATIONS]
    xml = model_xml(views)
    (directory / "screw.xml").write_text(xml)
    for elevation, (image, mask, shaft) in zip(ELEVATIONS, render_views(views, xml), strict=True):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outline = max(contours, key=cv2.contourArea)
        normalized, _, _, axis = describe_contour(outline, mask.shape)
        x, y, w, h = cv2.boundingRect(outline)
        _, jpeg = cv2.imencode(".jpg", image[y:y + h, x:x + w])
        entry = {"name": "MuJoCo screw", "mask": normalized.tolist(),
                 "shaft_offset_deg": (shaft - axis) % 180, "elevation_deg": elevation,
                 "crop_jpeg": base64.b64encode(jpeg).decode()}
        file = directory / f"sim-{elevation:+03}.json"
        temp = file.with_suffix(".tmp")
        temp.write_text(json.dumps(entry))
        temp.replace(file.with_suffix(".json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "outputs" / "sim-screw-assets")
    args = parser.parse_args()
    save_bank(args.output)
    print(f"Saved {len(ELEVATIONS)} MuJoCo references in {args.output}")


if __name__ == "__main__":
    main()
