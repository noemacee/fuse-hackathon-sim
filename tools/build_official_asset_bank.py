"""Index Fuse CAD and build measured candidates for MuJoCo."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from copy import deepcopy
from xml.etree.ElementTree import Element, SubElement, indent, ElementTree

import numpy as np
from scipy.spatial import ConvexHull


STL = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
FIXTURE_SOURCES = Path(__file__).resolve().parents[1] / "event-assets" / "fixtures"
MEASURED_MM = {"disc_outer_diameter": 91.85, "disc_thickness": 6.03, "bore_diameter": 20.5,
               "pin_shaft_diameter": 4.61, "pin_annotated_length": 49.19}
PIN_DIRECTIONS = np.array([[-2**-.5, -2**-.5, 0.], [0., -1., 0.]])
BOLT_MM = {"under_head_length": 49.17, "shaft_diameter": 9.77, "head_height": 7., "head_width": 16.83}
ELECTRODE_MM = {"cap_diameter": 25., "overall_length": 41.9, "tip_to_seal": 26.04, "tip_to_thread_start": 15.06}
ENCLOSURE_MM = {"outer_diameter": 127.08, "recess_diameter": 71.8, "bore_diameter": 20.5,
                "recessed_height": 39.93, "overall_height": 42.51, "step_span": 27.43}


def triangles(path):
    return np.fromfile(path, offset=84, dtype=STL)["vertices"].astype(float)


def save_stl(path, faces):
    data = np.zeros(len(faces), dtype=STL)
    data["vertices"] = faces
    with path.open("wb") as out:
        out.write(bytes(80))
        out.write(len(faces).to_bytes(4, "little"))
        data.tofile(out)


def bore_reference(disc):
    xy = np.unique(disc[:, :, :2].reshape(-1, 2), axis=0)
    xy = xy[np.linalg.norm(xy, axis=1) < .014]
    square = np.sum(xy * xy, axis=1)
    x, y, constant = np.linalg.lstsq(np.column_stack((2 * xy, np.ones(len(xy)))), square, rcond=None)[0]
    return np.array([x, y]), np.sqrt(constant + x*x + y*y)


def measured_disc(disc, center, bore, outer):
    vertices = disc.copy()
    v = vertices[:, :, :2] - center
    radius = np.linalg.norm(v, axis=-1)
    # Taper the correction away from the bore to preserve the surface detail on the rim.
    new_radius = np.interp(radius, [0, bore, outer], [0, .01025, .045925])
    new_radius += np.maximum(radius - outer, 0) * (.045925 / outer)
    vertices[:, :, :2] = center + v * (new_radius / radius)[..., None]
    vertices[:, :, 2] *= .00603 / np.ptp(disc[:, :, 2])
    return vertices


def collision_sectors(center, count=48):
    radius, outer, half_height = .01025, .045925, .00603 / 2
    half_angle = np.pi / count
    # Put each inner chord tangent to the measured bore so it stays passable.
    for angle in (np.arange(count) + .5) * 2 * half_angle:
        edges = angle + np.array([-half_angle, half_angle])
        directions = np.column_stack((np.cos(edges), np.sin(edges)))
        xy = np.vstack((center + radius / np.cos(half_angle) * directions, center + outer * directions))
        points = np.column_stack((np.repeat(xy, 2, axis=0), np.tile([-half_height, half_height], len(xy))))
        yield convex_faces(points)


def convex_faces(points):
    hull = ConvexHull(points)
    faces = points[hull.simplices].copy()
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    flip = np.sum(normals * hull.equations[:, :3], axis=1) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return faces


def add_photo_pins(body, center, part):
    shaft_radius = MEASURED_MM["pin_shaft_diameter"] / 2000
    ball_radius, collar_radius = .006, .0036
    rim = .045925
    tip = rim + MEASURED_MM["pin_annotated_length"] / 1000
    ball_center = tip - ball_radius
    collar_end = ball_center - ball_radius + .0005
    collar_start = collar_end - .0135
    origin = np.r_[center, 0.]

    def xyz(point):
        return " ".join(str(value) for value in point)

    for i, direction in enumerate(PIN_DIRECTIONS):
        mass = part["shapes"][i + 1]["mass"]
        for name, start, end, radius in (
            ("shaft", rim - .002, collar_start, shaft_radius),
            ("collar", collar_start, collar_end, collar_radius),
        ):
            endpoints = np.r_[origin + start * direction, origin + end * direction]
            SubElement(body, "geom", name=f"photo_pin_{i}_{name}", type="cylinder", material="brass",
                       fromto=xyz(endpoints), size=str(radius), mass=str(mass / 3))
        SubElement(body, "geom", name=f"photo_pin_{i}_ball", type="sphere", material="brass",
                   pos=xyz(origin + direction * ball_center), size=str(ball_radius), mass=str(mass / 3))


def build_midplane(source, output, part):
    output.mkdir(parents=True, exist_ok=True)
    disc = triangles(source / "midplane.stl")
    center, bore = bore_reference(disc)
    outer = np.ptp(disc[:, :, 0]) / 2
    save_stl(output / "disc.stl", measured_disc(disc, center, bore, outer))
    root = Element("mujoco", model="measured_midplane")
    SubElement(root, "option", gravity="0 0 0")
    assets = SubElement(root, "asset")
    SubElement(assets, "material", name="brass", rgba=".64 .43 .12 1", specular=".8", shininess=".75")
    body = SubElement(SubElement(root, "worldbody"), "body", name="midplane")
    SubElement(body, "freejoint")

    def geom(filename, **attributes):
        name = Path(filename).stem
        SubElement(assets, "mesh", name=name, file=filename)
        SubElement(body, "geom", name=name, type="mesh", mesh=name, **attributes)

    geom("disc.stl", material="brass", contype="0", conaffinity="0", mass="0")
    sectors = list(collision_sectors(center))
    for i, faces in enumerate(sectors):
        filename = f"disc_contact_{i:02d}.stl"
        save_stl(output / filename, faces)
        geom(filename, group="3", rgba="0 0 0 0", mass=str(part["shapes"][0]["mass"] / len(sectors)))

    photo = deepcopy(root)
    add_photo_pins(photo.find("worldbody/body"), center, part)
    indent(photo)
    ElementTree(photo).write(output / "midplane_photo_pins.xml", encoding="utf-8")

    pins = []
    for i, direction in enumerate(PIN_DIRECTIONS):
        shape = part["shapes"][i + 1]
        pin = triangles(source / shape["mesh"])
        projections = np.sum(pin * direction, axis=-1)
        pins.append({"cad_total_length_mm": round(float(np.ptp(projections)) * 1000, 2),
                     "cad_tip_to_nominal_rim_mm": round(float(projections.max() - outer) * 1000, 2)})
        for key in ("mesh", "hull"):
            copyfile(source / shape[key], output / shape[key])
        geom(shape["mesh"], material="brass", contype="0", conaffinity="0", mass="0")
        geom(shape["hull"], group="3", rgba="0 0 0 0", mass=str(shape["mass"]))

    indent(root)
    ElementTree(root).write(output / "midplane.xml", encoding="utf-8")
    return {"candidate_mjcf": "midplane/midplane.xml", "photo_measurements_mm": MEASURED_MM,
            "photo_pin_preview_mjcf": "midplane/midplane_photo_pins.xml",
            "photo_pin_assumptions": "49.19 mm from rim to ball tip; 12 mm ball and 7.2 × 13.5 mm collar estimated from one image; 45° separation from CAD",
            "official_disc_mm": {"outer_x_span": round(2 * outer * 1000, 3),
                                 "bore_diameter": round(2 * bore * 1000, 3),
                                 "thickness": round(float(np.ptp(disc[:, :, 2])) * 1000, 3)},
            "official_pins": pins, "pin_geometry": "Original CAD pending confirmation of length and profile",
            "collision": "48 convex sectors around a through-bore, with nominal CAD pin hulls",
            "mass": "Original CAD estimate"}


def bolt_shaft(length, radius, tip, thread_length, pitch):
    theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    height = np.linspace(0., length, int(np.ceil(12 * length / pitch)) + 1)
    phase = (height[:, None] / pitch - theta / (2 * np.pi) + .5) % 1 - .5
    groove = np.clip((np.abs(phase) - .11) / .24, 0., 1.)
    runout = np.clip(np.minimum(height, thread_length - height) / pitch, 0., 1.)
    radial = radius - .00076 * groove * runout[:, None]
    radial -= np.maximum(.00055 - height, 0.)[:, None]
    rings = np.stack((radial * np.cos(theta), radial * np.sin(theta),
                      np.broadcast_to((height + tip)[:, None], radial.shape)), axis=-1)
    nxt = np.roll(rings, -1, axis=1)
    lower = np.stack((rings[:-1], nxt[:-1], rings[1:]), axis=2).reshape(-1, 3, 3)
    upper = np.stack((nxt[:-1], nxt[1:], rings[1:]), axis=2).reshape(-1, 3, 3)
    tip_center = np.broadcast_to([0., 0., tip], rings[0].shape)
    base_center = np.broadcast_to([0., 0., tip + length], rings[-1].shape)
    return np.concatenate((lower, upper, np.stack((tip_center, nxt[0], rings[0]), axis=1),
                           np.stack((base_center, rings[-1], nxt[-1]), axis=1)))


def build_bolt(source, output, part):
    output.mkdir(parents=True, exist_ok=True)
    length, diameter, height, width = (value / 1000 for value in BOLT_MM.values())
    tip = -(length + height) / 2
    shoulder = tip + length
    pitch, thread_length = .0015, .026
    shaft = bolt_shaft(length, diameter / 2, tip, thread_length, pitch)
    save_stl(output / "shaft.stl", shaft)

    angles = np.arange(6) * np.pi / 3
    corners = width / np.sqrt(3) * np.column_stack((np.cos(angles), np.sin(angles)))
    chamfer = .00035
    head = np.vstack([np.column_stack((corners * scale, np.full(6, z))) for z, scale in (
        (shoulder, .96), (shoulder + chamfer, 1.), (shoulder + height - chamfer, 1.),
        (shoulder + height, .96),
    )])
    save_stl(output / "head.stl", convex_faces(head))

    root = Element("mujoco", model="measured_plastic_bolt")
    SubElement(root, "option", gravity="0 0 0")
    assets = SubElement(root, "asset")
    SubElement(assets, "material", name="plastic", rgba=".79 .81 .77 1", specular=".28", shininess=".25")
    for name in ("head", "shaft"):
        SubElement(assets, "mesh", name=name, file=f"{name}.stl")
    body = SubElement(SubElement(root, "worldbody"), "body", name="bolt")
    SubElement(body, "freejoint")
    shaft_volume = np.pi * (diameter / 2)**2 * length
    head_volume = np.sqrt(3) / 2 * width**2 * height
    head_mass = part["mass"] * head_volume / (shaft_volume + head_volume)
    SubElement(body, "geom", name="head", type="mesh", mesh="head", material="plastic", mass=str(head_mass))
    SubElement(body, "geom", name="shaft", type="mesh", mesh="shaft", material="plastic",
               contype="0", conaffinity="0", mass="0")
    SubElement(body, "geom", name="shaft_contact", type="cylinder", size=f"{diameter/2} {length/2}",
               pos=f"0 0 {tip + length/2}", group="3", rgba="0 0 0 0", mass=str(part["mass"] - head_mass))
    indent(root)
    ElementTree(root).write(output / "bolt.xml", encoding="utf-8")

    official = triangles(source / part["shapes"][0]["mesh"])
    return {"candidate_mjcf": "bolt/bolt.xml", "photo_measurements_mm": BOLT_MM,
            "length_including_head_mm": round((length + height) * 1000, 2),
            "official_dimensions_mm": {"under_head_length": 50., "shaft_major_diameter": 10., "head_height": 8.,
                                       "head_across_flats": 17.,
                                       "mesh_extents": np.round(np.ptp(official.reshape(-1, 3), axis=0) * 1000, 3).tolist()},
            "photo_assumptions": {"head_width_is_across_flats": True, "thread_pitch_mm": pitch * 1000,
                                  "threaded_length_mm": thread_length * 1000},
            "collision": "Hex head and cylindrical shaft for pickup and alignment",
            "mass": "Original CAD estimate"}


def thread_ridge(start, end, pitch, root_radius, major_radius):
    # Sweep a trapezoidal ridge around the outside without closing the CAD bore.
    z = np.linspace(start + pitch / 2, end - pitch / 2, int((end - start) / pitch * 64))
    theta = 2 * np.pi * (z - z[0]) / pitch
    taper = np.clip(np.minimum(z - z[0], z[-1] - z) / pitch, 0., 1.)
    crest = root_radius + .00004 + (major_radius - root_radius - .00004) * taper
    radii = np.column_stack((np.full(len(z), root_radius), crest, crest, np.full(len(z), root_radius)))
    axial = z[:, None] + pitch * np.array([-.43, -.14, .14, .43])
    section = np.stack((radii * np.cos(theta[:, None]), radii * np.sin(theta[:, None]), axial), axis=-1)
    nxt = np.roll(section, -1, axis=1)
    a = np.stack((section[:-1], section[1:], nxt[:-1]), axis=2).reshape(-1, 3, 3)
    b = np.stack((nxt[:-1], section[1:], nxt[1:]), axis=2).reshape(-1, 3, 3)
    caps = np.stack((section[0, [0, 1, 2]], section[0, [0, 2, 3]],
                     section[-1, [0, 2, 1]], section[-1, [0, 3, 2]]))
    return np.concatenate((a, b, caps))


def build_main_electrode(source, output, part):
    output.mkdir(parents=True, exist_ok=True)
    cap_diameter, length, tip_to_seal, tip_to_thread = (value / 1000 for value in ELECTRODE_MM.values())
    tip = length / 2
    seal_center = tip - tip_to_seal
    thread_start = tip - tip_to_thread
    cad = triangles(source / part["shapes"][0]["mesh"])
    electrode = cad.copy()
    electrode[:, :, 2] = np.interp(electrode[:, :, 2], [-.021, -.006, -.004, .0032, .006, .021],
                                   [-tip, seal_center - .001, seal_center + .001,
                                    thread_start - .0028, thread_start, tip])
    electrode[:, :, :2] *= cap_diameter / np.ptp(cad[:, :, 0])
    save_stl(output / "body.stl", electrode)

    pitch, major_radius, seal_outer_radius = .0015, .01045, .01225
    save_stl(output / "thread.stl", thread_ridge(thread_start, tip, pitch, .0099, major_radius))
    seal = triangles(source / "o_ring_21.stl")
    radii = np.linalg.norm(seal[:, :, :2], axis=-1)
    seal[:, :, :2] *= (1 + (seal_outer_radius - radii.max()) / radii)[..., None]
    seal[:, :, 2] += seal_center
    save_stl(output / "seal.stl", seal)

    root = Element("mujoco", model="measured_main_electrode")
    SubElement(root, "option", gravity="0 0 0")
    assets = SubElement(root, "asset")
    SubElement(assets, "material", name="metal", rgba=".67 .41 .16 1", specular=".76", shininess=".82")
    SubElement(assets, "material", name="rubber", rgba=".075 .078 .070 1", specular=".08")
    body = SubElement(SubElement(root, "worldbody"), "body", name="main_electrode")
    SubElement(body, "freejoint")
    for name, material in (("body", "metal"), ("thread", "metal"), ("seal", "rubber")):
        SubElement(assets, "mesh", name=name, file=f"{name}.stl")
        SubElement(body, "geom", name=name, type="mesh", mesh=name, material=material,
                   contype="0", conaffinity="0", mass="0")

    cap_end = seal_center - .001
    cap_points = electrode.reshape(-1, 3)
    cap_points = cap_points[cap_points[:, 2] <= cap_end + 1e-7]
    save_stl(output / "cap_contact.stl", convex_faces(np.unique(cap_points, axis=0)))
    SubElement(assets, "mesh", name="cap_contact", file="cap_contact.stl")
    SubElement(body, "geom", name="cap_contact", type="mesh", mesh="cap_contact", group="3",
               rgba="0 0 0 0", mass=str(.52 * part["mass"]))
    steps = (("shoulder", cap_end, thread_start - .0028, .010, .16),
             ("neck", thread_start - .0028, thread_start, .0088, .05),
             ("thread", thread_start, tip, major_radius, .27))
    for name, start, end, radius, fraction in steps:
        SubElement(body, "geom", name=f"{name}_contact", type="cylinder", size=f"{radius} {(end-start)/2}",
                   pos=f"0 0 {(start+end)/2}", group="3", rgba="0 0 0 0", mass=str(fraction * part["mass"]))
    indent(root)
    ElementTree(root).write(output / "main_electrode.xml", encoding="utf-8")

    return {"candidate_mjcf": "main_electrode/main_electrode.xml", "photo_measurements_mm": ELECTRODE_MM,
            "official_dimensions_mm": {"overall_length": 42., "cap_diameter": 25.,
                                       "tip_to_thread_end_landmark": 15.},
            "photo_assumptions": {"tip_to_seal_reference": "O-ring centerline",
                                  "thread_pitch_mm": 1.5, "thread_major_diameter_mm": 20.9,
                                  "seal_outer_diameter_mm": 24.5},
            "collision": "Stepped exterior for gripping and alignment; threads, seal, and axial bore are visual",
            "mass": "Original CAD estimate"}


def solid_mesh_grid(faces, step):
    """Sample CAD solids with vertical rays, preserving holes and recessed faces."""
    low = faces.min(axis=(0, 1))
    high = faces.max(axis=(0, 1))
    axes = [np.arange(start + step * phase, stop, step) for start, stop, phase in
            zip(low, high, (.513, .537, .521))]
    x, y, z = axes
    columns = [[[] for _ in y] for _ in x]
    for triangle in faces:
        a, b, c = triangle
        u, v = b - a, c - a
        area = u[0] * v[1] - v[0] * u[1]
        if abs(area) < 1e-14:
            continue
        i, j = np.searchsorted(x, [triangle[:, 0].min(), triangle[:, 0].max()])
        k, l = np.searchsorted(y, [triangle[:, 1].min(), triangle[:, 1].max()])
        dx, dy = x[i:j, None] - a[0], y[None, k:l] - a[1]
        alpha = (dx * v[1] - dy * v[0]) / area
        beta = (dy * u[0] - dx * u[1]) / area
        for row, col in np.argwhere((alpha >= 0) & (beta >= 0) & (alpha + beta <= 1)):
            columns[i + row][k + col].append(a[2] + alpha[row, col] * u[2] + beta[row, col] * v[2])
    grid = np.zeros(tuple(map(len, axes)), dtype=bool)
    for i, row in enumerate(columns):
        for j, hits in enumerate(row):
            heights = np.unique(np.round(hits, 8))
            if len(heights) % 2 == 0:
                grid[i, j] = np.searchsorted(heights, z) % 2 == 1
    return axes, grid


def grid_boxes(axes, solid, step):
    """Merge contiguous cells into box geoms in a deterministic order."""
    for x, y, z in np.argwhere(solid):
        if not solid[x, y, z]:
            continue
        end_x, end_y, end_z = x + 1, y + 1, z + 1
        while end_x < solid.shape[0] and solid[end_x, y, z]:
            end_x += 1
        while end_y < solid.shape[1] and solid[x:end_x, end_y, z].all():
            end_y += 1
        while end_z < solid.shape[2] and solid[x:end_x, y:end_y, end_z].all():
            end_z += 1
        solid[x:end_x, y:end_y, z:end_z] = False
        first, last = (x, y, z), (end_x - 1, end_y - 1, end_z - 1)
        pos = np.array([(axis[i] + axis[j]) / 2 for axis, i, j in zip(axes, first, last)])
        size = step * (np.array(last) - first + 1) / 2
        yield pos, size


def build_enclosure(source, output, part):
    output.mkdir(parents=True, exist_ok=True)
    od, recess, bore, recessed_height, height, span = (v / 1000 for v in ENCLOSURE_MM.values())
    cad = triangles(source / part["shapes"][0]["mesh"])
    mesh = cad.copy()
    xy = mesh[:, :, :2]
    radius = np.linalg.norm(xy, axis=-1)
    new_radius = np.interp(radius, [0, .012, .036, .0635], [0, bore / 2, recess / 2, od / 2])
    np.multiply(xy, np.divide(new_radius, radius, out=np.ones_like(radius), where=radius > 0)[..., None], out=xy)
    bottom, top = -height / 2, height / 2
    old_levels = [-.02125, -.00625, .01875, .02125]
    new_levels = [bottom, top - span, bottom + recessed_height, top]

    def axial(z):
        return np.interp(z, old_levels, new_levels)

    mesh[:, :, 2] = axial(mesh[:, :, 2])
    save_stl(output / "shell.stl", mesh)
    ring = triangles(source / "o_ring_89.stl")
    ring[:, :, 2] += axial(.01875) + .0007
    save_stl(output / "seal.stl", ring)

    root = Element("mujoco", model="measured_clear_enclosure")
    assets = SubElement(root, "asset")
    SubElement(assets, "material", name="acrylic", rgba=".79 .84 .90 .48", specular=".72", shininess=".8")
    SubElement(assets, "material", name="rubber", rgba=".09 .10 .095 1")
    body = SubElement(SubElement(root, "worldbody"), "body", name="enclosure")
    SubElement(body, "freejoint")
    for name, material in (("shell", "acrylic"), ("seal", "rubber")):
        SubElement(assets, "mesh", name=name, file=f"{name}.stl")
        SubElement(body, "geom", name=name, type="mesh", mesh=name, material=material,
                   mass="0", contype="0", conaffinity="0")

    step = .00175
    axes, solid = solid_mesh_grid(mesh, step)
    x, y, z = axes
    # Replace the cells nearest the narrow bore with a smooth contact collar.
    collar_bottom, collar_top = axial(-.01425), axial(-.00225)
    collar_outer = .0145
    cell_distance = np.hypot(np.maximum(np.abs(x)-step/2, 0)[:, None],
                             np.maximum(np.abs(y)-step/2, 0)[None, :])
    solid &= cell_distance[:, :, None] >= bore / 2
    overlaps_z = (z + step/2 > collar_bottom) & (z - step/2 < collar_top)
    solid &= ~((cell_distance[:, :, None] < collar_outer) & overlaps_z)
    boxes = list(grid_boxes(axes, solid, step))
    contact_volume = sum(float(np.prod(2 * size)) for _, size in boxes)
    collar_volume = np.pi * (collar_outer**2 - (bore / 2)**2) * (collar_top - collar_bottom)
    density = part["mass"] / (contact_volume + collar_volume)
    for i, (pos, size) in enumerate(boxes):
        SubElement(body, "geom", name=f"shell_contact_{i}", type="box", pos=" ".join(map(str, pos)),
                   size=" ".join(map(str, size)), group="3", rgba="0 0 0 0",
                   mass=str(float(np.prod(2 * size)) * density))
    segments = 40
    angle = np.pi / segments
    for i in range(segments):
        sides = (2 * i + np.array([0., 2.])) * angle
        unit = np.column_stack((np.cos(sides), np.sin(sides)))
        xy = np.vstack((unit * (bore / 2 / np.cos(angle)), unit * collar_outer))
        points = np.column_stack((np.repeat(xy, 2, axis=0), np.tile([collar_bottom, collar_top], 4)))
        name = f"bore_contact_{i:02d}"
        save_stl(output / f"{name}.stl", convex_faces(points))
        SubElement(assets, "mesh", name=name, file=f"{name}.stl")
        SubElement(body, "geom", name=name, type="mesh", mesh=name, group="3", rgba="0 0 0 0",
                   mass=str(collar_volume * density / segments))
    indent(root)
    ElementTree(root).write(output / "enclosure.xml", encoding="utf-8")
    return {"candidate_mjcf": "enclosure/enclosure.xml", "photo_measurements_mm": ENCLOSURE_MM,
            "official_dimensions_mm": {"outer_diameter": 127., "overall_height": 42.5, "recess_diameter": 72.,
                                       "bore_minimum": 24., "recessed_height": 40., "step_span": 27.5},
            "photo_assumptions": "71.8 mm arrow is the countersink mouth; 27.43 mm is the outer step span",
            "collision": {"contact_boxes": len(boxes), "surface_sampling_mm": step * 1000,
                          "smooth_center_bore_mm": bore * 1000, "threads_and_seal": "visual only"},
            "mass": "Original CAD estimate"}


def build_fixture(source, output):
    output.mkdir(parents=True, exist_ok=True)
    raw = triangles(source)
    low, high = raw.min(axis=(0, 1)), raw.max(axis=(0, 1))
    origin = np.r_[(low[:2] + high[:2]) / 2, low[2]]
    mesh = (raw - origin) / 1000
    save_stl(output / "visual.stl", mesh)

    name = source.stem
    root = Element("mujoco", model=name)
    assets = SubElement(root, "asset")
    SubElement(assets, "mesh", name=f"{name}_visual", file="visual.stl")
    body = SubElement(SubElement(root, "worldbody"), "body", name=name)
    SubElement(body, "geom", name=f"{name}_surface", type="mesh", mesh=f"{name}_visual",
               rgba=".53 .57 .62 1", contype="0", conaffinity="0")

    step = .001
    axes, solid = solid_mesh_grid(mesh, step)
    boxes = list(grid_boxes(axes, solid, step))
    for i, (pos, size) in enumerate(boxes):
        SubElement(body, "geom", name=f"{name}_contact_{i:03d}", type="box", pos=" ".join(map(str, pos)),
                   size=" ".join(map(str, size)), group="3", rgba="0 0 0 0")
    indent(root)
    ElementTree(root).write(output / f"{name}.xml", encoding="utf-8")
    return {"mjcf": f"fixtures/{name}/{name}.xml", "source_stl": f"event-assets/fixtures/{source.name}",
            "source_units": "millimetres (inferred from STL scale)", "size_mm": (high - low).round(3).tolist(),
            "frame": "Source orientation, XY centered on the footprint, bottom at Z=0",
            "collision": {"contact_boxes": len(boxes), "surface_sampling_mm": step * 1000}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official_sim", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.official_sim / "yam_sim/assets/pieces"
    official = json.loads((source / "pieces.json").read_text())
    catalog = {"geometry_units": "metres", "official_source": official["source"],
               "official_relative_root": "yam_sim/assets/pieces", "parts": official["types"]}
    for name, part in catalog["parts"].items():
        part["status"] = "measured disc candidate, pins pending" if name == "midplane" else "nominal CAD, unverified"
        for shape in part["shapes"]:
            for key in ("mesh", "hull"):
                if not (source / shape[key]).is_file():
                    raise FileNotFoundError(source / shape[key])
    part = catalog["parts"]["midplane"]
    part.update(build_midplane(source, args.output / "midplane", part))
    bolt = catalog["parts"]["bolt"]
    bolt["status"] = "measured candidate, thread dimensions and head width convention pending"
    bolt.update(build_bolt(source, args.output / "bolt", bolt))
    electrode = catalog["parts"]["main_electrode"]
    electrode["status"] = "measured candidate, thread and seal dimensions pending"
    electrode.update(build_main_electrode(source, args.output / "main_electrode", electrode))
    enclosure = catalog["parts"]["enclosure"]
    enclosure["status"] = "measured candidate, peripheral openings retain CAD dimensions"
    enclosure.update(build_enclosure(source, args.output / "enclosure", enclosure))
    catalog["fixtures"] = {path.stem: build_fixture(path, args.output / "fixtures" / path.stem)
                           for path in sorted(FIXTURE_SOURCES.glob("*.stl"))}
    (args.output / "index.json").write_text(json.dumps(catalog, indent=2) + "\n")


if __name__ == "__main__":
    main()
