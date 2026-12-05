"""Interactive MuJoCo practice scene based on Fuse's public assembly illustration."""

import argparse
from itertools import product
from math import acos, atan2, cos, pi, sin, sqrt
from xml.etree.ElementTree import SubElement

import numpy as np
import robosuite as suite
from PIL import Image
from robosuite.environments.manipulation.two_arm_env import TwoArmEnv
from robosuite.models.arenas import EmptyArena
from robosuite.models.tasks import ManipulationTask
from shapely import Point, Polygon, constrained_delaunay_triangles
from shapely.affinity import rotate
from shapely.ops import unary_union

from rgb_practice import CAMERAS, IMAGE_OBSERVATIONS, rgb_views


# Coordinates are layout units from the illustration, scaled for the simulator.
SCALE = 0.0014
TABLE_Z = 570
IMAGE_SIZE = 512
TABLE = (0.35, 0.38, 0.40, 1)
FRAME = (0.53, 0.56, 0.59, 1)
FIXTURE = (0.16, 0.20, 0.24, 1)
STEEL = (0.63, 0.66, 0.68, 1)
RIM = (0.28, 0.34, 0.39, 1)
INSULATOR = (0.59, 0.75, 0.78, 1)
MATERIALS = {
    TABLE: ("bench_finish", "0.12", "0.20"),
    FRAME: ("aluminum_finish", "0.50", "0.45"),
    FIXTURE: ("anodized_finish", "0.21", "0.28"),
    STEEL: ("steel_finish", "0.71", "0.60"),
    RIM: ("machined_finish", "0.45", "0.43"),
    INSULATOR: ("insulator_finish", "0.29", "0.48"),
}
TIE_ANGLES = (32.5, 212.5, 302.5, 122.5, 347.5, 167.5, 77.5, 257.5)
TIE_BORE_RADII = (4.7,) * 4 + (8.5,) * 4
TIE_BORE_SEGMENTS = 16
TIE_ROD_SHAFT_RADIUS = 3.5
SIDE_ANGLES = (55, 100, 8, 185, 358, 178)
BOSS_DEPTH = 8
MATING_FRICTION = "0.12 0.003 0.0001"
BORE_PROFILES = ((49.17, 41.32), (48.90, 41.10), (44.0, 38.0))

# List order is the illustrated assembly order. Each pose is staged on the table.
PIECES = (
    ("lower_electrode", "electrode_lower", (-200, 170), 0.5),
    ("lower_insulator", "insulator", (180, -190), 0.4),
    ("midplane", "midplane", (-330, 170), 0.3),
    ("upper_insulator", "insulator", (40, 195), 0.2),
    ("upper_electrode", "electrode_upper", (-230, -170), 0.5),
    ("tie_rod_01", "rod_up", (300, -205), 0.5),
    ("tie_rod_02", "rod_up", (-465, 5), -0.5),
    ("tie_rod_03", "rod_up", (340, -205), 0.4),
    ("tie_rod_04", "rod_up", (-465, 40), -0.4),
    ("tie_rod_05", "rod_down", (380, -205), 0.5),
    ("tie_rod_06", "rod_down", (-465, 75), -0.5),
    ("tie_rod_07", "rod_down", (420, -205), 0.4),
    ("tie_rod_08", "rod_down", (-465, 110), -0.4),
    ("trigger_rod_01", "trigger", (340, 220), 55 * pi / 180 + 1.2),
    ("trigger_rod_02", "trigger", (-320, -200), 100 * pi / 180 - 1.4),
    ("gas_fitting_01", "fitting", (320, -40), 8 * pi / 180 + 1.1),
    ("gas_fitting_02", "fitting", (-320, 20), 185 * pi / 180 - 0.8),
    ("gas_fitting_03", "fitting", (300, 15), 358 * pi / 180 + 2.2),
    ("gas_fitting_04", "fitting", (-300, -40), 178 * pi / 180 + 2.0),
)


def vector(values, scale=1):
    return " ".join(f"{value * scale:.9g}" for value in values)


def geom(parent, shape, size, pos, color, yaw=0, visual=False, **attributes):
    if visual:
        attributes.update(contype="0", conaffinity="0", density="0")
    if color in MATERIALS:
        attributes["material"] = MATERIALS[color][0]
    return SubElement(
        parent,
        "geom",
        type=shape,
        pos=vector(pos, SCALE),
        size=vector(size, SCALE),
        quat=vector((cos(yaw / 2), 0, 0, sin(yaw / 2))),
        rgba=vector(color),
        group="1",
        **attributes,
    )


def hex_mesh(arena):
    vertices = [
        (cos(index * pi / 3), sin(index * pi / 3), z)
        for z, index in product((-1, 1), range(6))
    ]
    faces = [(0, index + 1, index) for index in range(1, 5)]
    faces += [(6, 6 + index, 7 + index) for index in range(1, 5)]
    for index in range(6):
        nxt = (index + 1) % 6
        faces.extend(((index, nxt, nxt + 6), (index, nxt + 6, index + 6)))
    for name, radius, half_length in (("nut", 7, 3.5), ("fitting", 9, 6)):
        SubElement(
            arena.asset,
            "mesh",
            name=f"prop_{name}",
            scale=vector((radius, radius, half_length), SCALE),
            vertex=vector(np.ravel(vertices)),
            face=" ".join(str(i) for face in faces for i in face),
        )


def nut(body, pos, horizontal=False, fitting=False):
    SubElement(
        body,
        "geom",
        type="mesh",
        mesh="prop_fitting" if fitting else "prop_nut",
        pos=vector(pos, SCALE),
        quat="0.707106781 0 0.707106781 0" if horizontal else "1 0 0 0",
        rgba=vector(RIM),
        material=MATERIALS[RIM][0],
        group="1",
    )


def horizontal_cylinder(body, radius, half_length, x, z, color):
    shape = geom(body, "cylinder", (radius, half_length), (x, 0, z), color)
    shape.set("quat", "0.707106781 0 0.707106781 0")


def collision_mesh(asset, body, label, vertices, faces, color, **attributes):
    mesh_name = f"{body.attrib['name']}_{label}"
    if body.attrib["name"] in {"lower_insulator", "midplane", "upper_insulator"}:
        attributes.update(solref="0.005 1", solimp="0.95 0.99 0.0005")
    SubElement(
        asset, "mesh", name=mesh_name,
        vertex=vector(np.ravel(vertices), SCALE), face=faces,
    )
    SubElement(
        body, "geom", type="mesh", mesh=mesh_name,
        rgba=vector(color), material=MATERIALS[color][0], group="1", **attributes,
    )


def add_prisms(asset, body, outline, z0, z1, color, layer, **attributes):
    # Each triangle becomes a convex collision mesh. A single concave mesh
    # would be replaced by its convex hull for contact and seal the openings.
    for index, triangle in enumerate(constrained_delaunay_triangles(outline).geoms):
        points = list(triangle.exterior.coords)[:3]
        if not triangle.exterior.is_ccw:
            points.reverse()
        vertices = [(x, y, z) for z in (z0, z1) for x, y in points]
        collision_mesh(
            asset, body, f"{layer}_{index}", vertices,
            "0 2 1 3 4 5 0 1 4 0 4 3 1 2 5 1 5 4 2 0 3 2 3 5",
            color, **attributes,
        )


def profile_angles():
    corners = [acos(flat / radius) for radius, flat in BORE_PROFILES]
    return sorted({*np.linspace(0, 2 * pi, 49), *corners, *(2 * pi - a for a in corners)})


def profile_point(angle, radius, flat):
    x = cos(angle)
    length = min(radius, flat / x) if x > 0 else radius
    return length * x, length * sin(angle)


def add_male_boss(asset, body, angles):
    # The flat is integral to the boss. It passes through the middle plate
    # and engages the matching flat in the lower socket.
    faces = "0 2 1 0 3 2 4 5 6 4 6 7 0 1 5 0 5 4 1 2 6 1 6 5 2 3 7 2 7 6 3 0 4 3 4 7"
    sections = ((-BOSS_DEPTH, BORE_PROFILES[2]), (-4.1, BORE_PROFILES[1]), (0, BORE_PROFILES[1]))
    for layer, (lower, upper) in enumerate(zip(sections, sections[1:])):
        for index, (start, end) in enumerate(zip(angles, angles[1:])):
            vertices = []
            for z, (radius, flat) in (lower, upper):
                vertices.extend((
                    (36 * cos(start), 36 * sin(start), z),
                    (*profile_point(start, radius, flat), z),
                    (*profile_point(end, radius, flat), z),
                    (36 * cos(end), 36 * sin(end), z),
                ))
            collision_mesh(
                asset, body, f"male_boss_{layer}_{index}", vertices, faces, INSULATOR,
                friction=MATING_FRICTION,
            )


def add_receiver(asset, body, kind, name):
    outline = Point(0, 0).buffer(76, quad_segs=12)
    for angle, radius in zip(TIE_ANGLES, TIE_BORE_RADII):
        theta = angle * pi / 180
        # Nut-down pieces have to pass their wider head through the opening.
        bore = Point(66 * cos(theta), 66 * sin(theta)).buffer(radius, quad_segs=TIE_BORE_SEGMENTS // 4)
        outline = outline.difference(bore)

    receiver_bore = Point(0, 0).buffer(50, quad_segs=10)
    angles = profile_angles()
    socket = Polygon([profile_point(angle, *BORE_PROFILES[0]) for angle in angles[:-1]])
    if kind == "midplane":
        for angle in SIDE_ANGLES[:2]:
            notch = Polygon([(67, -3.6), (80, -3.6), (80, 3.6), (67, 3.6)])
            outline = outline.difference(rotate(notch, angle, origin=(0, 0)))
        add_prisms(
            asset, body, outline.difference(socket), 0, 3.5, RIM, "bore",
            friction=MATING_FRICTION,
        )
        return

    outline = outline.difference(receiver_bore)
    ports = SIDE_ANGLES[2:4] if name == "lower_insulator" else SIDE_ANGLES[4:]
    lower = name == "lower_insulator"
    if lower:
        add_prisms(
            asset, body, receiver_bore.difference(socket), 34, 41, INSULATOR, "female_socket",
            friction=MATING_FRICTION,
        )
    else:
        shoulder = receiver_bore.difference(Point(0, 0).buffer(36, quad_segs=12))
        add_prisms(asset, body, shoulder, 0, 2, INSULATOR, "boss_shoulder", friction=MATING_FRICTION)
        add_male_boss(asset, body, angles)
    center, radius = 20.5, 6.4
    port_strip = Polygon([(46, -9), (80, -9), (80, 9), (46, 9)])
    port_regions = unary_union([rotate(port_strip, angle, origin=(0, 0)) for angle in ports])
    add_prisms(
        asset, body, outline.difference(port_regions), 0, 41, INSULATOR, "wall",
        friction=MATING_FRICTION,
    )
    outline = outline.intersection(port_regions)
    heights = (0, center - radius, center - 4.5, center - 2.2,
               center + 2.2, center + 4.5, center + radius, 41)
    for layer, (z0, z1) in enumerate(zip(heights, heights[1:])):
        cross_section = outline
        if z0 >= center - radius and z1 <= center + radius:
            nearest = min(abs(z0 - center), abs(z1 - center)) if not z0 < center < z1 else 0
            half_width = sqrt(radius**2 - nearest**2)
            slot = Polygon([(46, -half_width), (80, -half_width), (80, half_width), (46, half_width)])
            for angle in ports:
                cross_section = cross_section.difference(rotate(slot, angle, origin=(0, 0)))
        add_prisms(asset, body, cross_section, z0, z1, INSULATOR, layer, friction=MATING_FRICTION)


def add_piece(arena, name, kind, xy, yaw):
    staging_z = TABLE_Z + 0.15 + (BOSS_DEPTH if name == "upper_insulator" else 0)
    body = SubElement(
        arena.worldbody,
        "body",
        name=name,
        pos=vector((*xy, staging_z), SCALE),
        quat=vector((cos(yaw / 2), 0, 0, sin(yaw / 2))),
    )
    SubElement(body, "freejoint", name=f"{name}_free")
    if kind in {"insulator", "midplane"}:
        add_receiver(arena.asset, body, kind, name)
    elif kind.startswith("electrode"):
        upper = kind == "electrode_upper"
        geom(body, "cylinder", (34, 8), (0, 0, 13 if upper else 22), STEEL)
        geom(body, "cylinder", (14, 7), (0, 0, 25 if upper else 7), RIM)
        geom(body, "ellipsoid", (30, 30, 7), (0, 0, 7 if upper else 29), STEEL)
        if upper:
            geom(body, "cylinder", (5, 8), (0, 0, 34), STEEL)
            nut(body, (0, 0, 41))
    elif kind.startswith("rod"):
        lower_nut = kind == "rod_down"
        offset = 7 if lower_nut else 0
        geom(body, "cylinder", (TIE_ROD_SHAFT_RADIUS, 42), (0, 0, 42 + offset), STEEL)
        nut(body, (0, 0, 3.5 if lower_nut else 87.5))
    elif kind == "trigger":
        horizontal_cylinder(body, 2.5, 14, 0, 6, STEEL)
        nut(body, (-3, 0, 6), horizontal=True)
        geom(body, "sphere", (6,), (16, 0, 6), STEEL)
    else:
        horizontal_cylinder(body, 5, 11, -10, 9, STEEL)
        nut(body, (6, 0, 9), horizontal=True, fitting=True)


def add_table(arena):
    world = arena.worldbody
    geom(world, "box", (540, 280, 15), (0, 0, TABLE_Z - 15), TABLE, name="workbench")
    leg_top = TABLE_Z - 30
    geom(world, "box", (516, 257, 11), (0, 0, TABLE_Z - 41), FRAME)
    for x, y in product((-500, 500), (-240, 240)):
        geom(world, "box", (17, 17, (leg_top - 10) / 2), (x, y, (leg_top + 10) / 2), FRAME)
        geom(world, "cylinder", (25, 5), (x, y, 5), FIXTURE)
        groove = (0.29, 0.31, 0.33, 1)
        geom(world, "box", (1, 0.2, (leg_top - 32) / 2),
             (x, y + np.sign(y) * 17.1, (leg_top + 18) / 2), groove, visual=True)
    for y in (-240, 240):
        geom(world, "box", (484, 15, 13), (0, y, 115), FRAME)
    for x in (-500, 500):
        geom(world, "box", (15, 224, 13), (x, 0, 115), FRAME)
    grid = (0.44, 0.47, 0.49, 1)
    for x in range(-480, 481, 80):
        geom(world, "box", (0.30, 280, 0.03), (x, 0, TABLE_Z + 0.05), grid, visual=True)
    for y in range(-240, 241, 80):
        geom(world, "box", (540, 0.30, 0.03), (0, y, TABLE_Z + 0.05), grid, visual=True)
    geom(world, "box", (110, 110, 6), (0, 0, TABLE_Z + 6), FIXTURE, name="fixture")
    for x, y in product((-97, 97), (-97, 97)):
        geom(world, "cylinder", (7.5, 0.22), (x, y, TABLE_Z + 12.3), RIM, visual=True)
        geom(world, "cylinder", (3.9, 0.14), (x, y, TABLE_Z + 12.6), STEEL, visual=True)
    for degrees in (45, 165, 285):
        theta = degrees * pi / 180
        geom(
            world, "cylinder", (4, 1),
            (96 * cos(theta), 96 * sin(theta), TABLE_Z + 13), STEEL,
        )

    for name, kind, (x, y), _ in PIECES:
        if kind.startswith("rod"):
            holder = SubElement(
                world, "body", name=f"{name}_holder", pos=vector((x, y, TABLE_Z), SCALE),
            )
            ring = Point(0, 0).buffer(12, quad_segs=4).difference(Point(0, 0).buffer(8.2, quad_segs=4))
            add_prisms(arena.asset, holder, ring, 0, 6, FIXTURE, 0)


def point_camera(camera, position, target, fovy, up_axis=(0, 0, 1)):
    back = np.subtract(position, target)
    back /= np.linalg.norm(back)
    right = np.cross(up_axis, back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    camera.attrib.pop("quat", None)
    camera.set("pos", vector(position))
    camera.set("xyaxes", vector((*right, *up)))
    camera.set("fovy", str(fovy))


def workcell_arena():
    arena = EmptyArena()
    arena.floor.attrib.pop("material", None)
    arena.floor.set("rgba", "0.26 0.28 0.30 1")
    for wall in arena.worldbody.findall("./geom"):
        if wall.attrib.get("material") == "walls_mat":
            del wall.attrib["material"]
            wall.set("rgba", "0.48 0.50 0.51 1")
    light = arena.worldbody.find("./light")
    light.attrib.update(pos="-0.7 -0.9 2.8", dir="0.26 0.34 -1",
                        diffuse="0.68 0.66 0.62", specular="0.31 0.30 0.28", castshadow="true")
    SubElement(
        arena.worldbody, "light", name="workcell_fill", directional="true",
        pos="0.8 1.1 2.35", dir="-0.30 -0.60 -1", diffuse="0.33 0.38 0.46", castshadow="false",
    )
    visual = SubElement(arena.root, "visual")
    SubElement(visual, "quality", shadowsize="4096")
    for name, specular, shininess in MATERIALS.values():
        SubElement(arena.asset, "material", name=name, specular=specular, shininess=shininess)
    geom(arena.worldbody, "box", (625, 8, 0.04), (0, -490, 0.08), (0.58, 0.47, 0.16, 1), visual=True)
    hex_mesh(arena)
    add_table(arena)
    for piece in PIECES:
        add_piece(arena, *piece)
    return arena


class FuseAssemblyPractice(TwoArmEnv):
    def _load_model(self):
        super()._load_model()
        arena = workcell_arena()

        for index, (robot, (x, y)) in enumerate(zip(self.robots, ((-420, -90), (420, 90)))):
            robot.robot_model.set_base_xpos(SCALE * np.array((x, y, TABLE_Z)))
            robot.robot_model.set_base_ori(np.array((0, 0, atan2(-y, -x))))
            robot.init_qpos = np.array((0, -0.50, 0, -2.50, 0, 2.0, pi / 4))
            hand = robot.robot_model.worldbody.find(f".//body[@name='robot{index}_right_hand']")
            camera = hand.find(f"./camera[@name='robot{index}_eye_in_hand']")
            point_camera(camera, (0.071, 0, 0.025), (0, 0, 0.23), 69, up_axis=(1, 0, 0))
            geom(hand, "box", (10, 14, 8), (50, 0, 8), FIXTURE, visual=True)
        overhead = arena.worldbody.find("./camera[@name='agentview']")
        surface = TABLE_Z * SCALE
        point_camera(overhead, (0.54, -1.44, surface + 1.41), (0, 0, surface + 0.15), 49)
        self.model = ManipulationTask(
            mujoco_arena=arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
        )
        self.model.root.find("compiler").set("inertiagrouprange", "0 1")
        SubElement(self.model.root.find("visual"), "quality", shadowsize="4096")

    def reward(self, action):
        return 0.0

    def _check_success(self):
        return False



def make_env():
    suite.macros.IMAGE_CONVENTION = "opencv"
    env = FuseAssemblyPractice(
        robots=["Panda", "Panda"],
        base_types="NullMount",
        initialization_noise=None,
        use_camera_obs=True,
        has_renderer=False,
        has_offscreen_renderer=True,
        camera_names=list(CAMERAS.values()),
        camera_heights=IMAGE_SIZE,
        camera_widths=IMAGE_SIZE,
        camera_depths=False,
        camera_segmentations=None,
        hard_reset=False,
        seed=42,
    )
    for name in env.observation_names - IMAGE_OBSERVATIONS:
        env.modify_observable(name, "active", False)
    return env


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", help="Write a PNG with the overview and both wrists")
    args = parser.parse_args()
    env = make_env()
    try:
        obs = env.reset()
        initial = {}
        for name, _, _, _ in PIECES:
            pose = env.sim.data.get_joint_qpos(f"{name}_free")
            assert len(pose) == 7, name
            initial[name] = pose[:3].copy()
        for _ in range(20):
            obs, _, _, _ = env.step(np.zeros_like(env.action_spec[0]))
        for name, position in initial.items():
            settled = env.sim.data.get_joint_qpos(f"{name}_free")[:3]
            assert np.linalg.norm(settled - position) < 0.015, name
        assert IMAGE_OBSERVATIONS <= set(obs) <= IMAGE_OBSERVATIONS | {"image-state"}
        frames = rgb_views(obs)
        for name, image in frames.items():
            assert image.shape == (IMAGE_SIZE, IMAGE_SIZE, 3) and image.dtype == np.uint8
            assert image.min() < image.max(), name
        if args.preview:
            Image.fromarray(np.concatenate(list(frames.values()), axis=1)).save(args.preview)
        print(f"{len(PIECES)} movable pieces, {len(frames)} RGB cameras, {env.action_dim} actions")
    finally:
        env.close()
