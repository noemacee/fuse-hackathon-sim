"""Standalone peg-and-socket workcell for the shared YAM contact skills."""

from dataclasses import replace
from time import perf_counter
from xml.etree.ElementTree import SubElement, tostring

import numpy as np

from .calibration import FixtureFit
from .contact_trial import ContactStation, RodInsertion, open_contact_scene, tune_contact_gripper
from .fuse_workcell import (
    PROFILES, TABLE, add_yam_cameras_and_collision, add_yam_riser, build_yam_template, locate_fixture_circle, xyz, yaw,
)

PEG_RADIUS = .0055
PEG_LENGTH = .062
SOCKET_DEPTH = .038
SOCKET_FLOOR_Z = TABLE + .010
BORE_RADIUS = .0065
MOUTH_RADIUS = .008
SOCKET_RADIUS = .024
PLACEMENT = {
    "name": "round_peg",
    "source": (-.270, -.245, TABLE + .008),
    "target": (.058, .016, SOCKET_FLOOR_Z),
    "yaw": 0.,
}
CONFIG = RodInsertion("round_peg", "occupant", PEG_RADIUS, PEG_LENGTH, .055, MOUTH_RADIUS,
                      bore_height_m=SOCKET_FLOOR_Z + SOCKET_DEPTH, round_tip=True,
                      release_tcp_clearance_m=.014, max_axial_grip_shift_m=.005, max_bore_core_ratio=.75)


def add_socket(world, assets, center, obstruction_m, *, name="socket"):
    fixture = SubElement(world, "body", name=name, pos=xyz(center))
    SubElement(fixture, "geom", type="box", pos="0 0 -.005", size=".032 .032 .005",
               rgba=".22 .27 .31 1", conaffinity="3")
    if obstruction_m:
        SubElement(fixture, "geom", type="cylinder", name="seat_obstruction",
                   pos=xyz([0., 0., obstruction_m / 2]), size=xyz([BORE_RADIUS, obstruction_m / 2]),
                   rgba=".22 .27 .31 1", conaffinity="3")
    angles = np.linspace(0., 2. * np.pi, 17)
    rim = (.72, .75, .77, 1.)
    for layer, (z0, z1, inner0, inner1) in enumerate((
        (0., SOCKET_DEPTH - .003, BORE_RADIUS, BORE_RADIUS),
        (SOCKET_DEPTH - .003, SOCKET_DEPTH, BORE_RADIUS, MOUTH_RADIUS),
    )):
        for segment, (a, b) in enumerate(zip(angles[:-1], angles[1:])):
            vertices = [(r * np.cos(theta), r * np.sin(theta), z)
                        for z, inner in ((z0, inner0), (z1, inner1))
                        for theta in (a, b) for r in (inner, SOCKET_RADIUS)]
            mesh_name = f"{name}_{layer}_{segment}"
            SubElement(assets, "mesh", name=mesh_name, vertex=xyz(np.ravel(vertices)))
            SubElement(fixture, "geom", type="mesh", mesh=mesh_name, rgba=xyz(rim), conaffinity="3")


def build_peg_scene(profile, *, occupied=False, obstruction_m=0.):
    root, meshes = build_yam_template()
    tune_contact_gripper(root)
    world, assets = root.find("worldbody"), root.find("asset")
    rotation = yaw(np.deg2rad(profile.yaw_deg))
    displacement = np.r_[profile.xy, 0.]
    center = rotation.apply(PLACEMENT["target"]) + displacement
    SubElement(world, "geom", name="bench", type="box", pos=xyz([0., 0., TABLE - .018]),
               size=".44 .40 .018", rgba=".22 .24 .26 1", conaffinity="3")
    add_yam_riser(world)
    SubElement(world, "light", pos="-.5 -.5 1.8", dir=".2 .2 -1", diffuse=".85 .85 .85")
    SubElement(world, "light", pos=".32 .15 1.55", dir="-.2 -.1 -1", diffuse=".35 .35 .35", castshadow="false")
    SubElement(world, "geom", name="rack_pad", type="box",
               pos=xyz([*PLACEMENT["source"][:2], TABLE + .004]),
               size=".038 .036 .004", rgba=".16 .2 .23 1", conaffinity="3")
    add_socket(world, assets, center, obstruction_m)
    for name, base in ((CONFIG.rod, PLACEMENT["source"]), (CONFIG.matching_rod, center)):
        if name != CONFIG.rod and not occupied:
            continue
        body = SubElement(world, "body", name=name, pos=xyz(base))
        if name == CONFIG.rod:
            SubElement(body, "freejoint")
        SubElement(body, "geom", type="cylinder", pos=xyz([0., 0., PEG_LENGTH / 2]),
                   size=xyz([PEG_RADIUS, PEG_LENGTH / 2]), rgba=".62 .68 .74 1", conaffinity="3")
    add_yam_cameras_and_collision(root, profile)
    return tostring(root, encoding="unicode"), meshes


class PegStation(ContactStation):
    def calibrate(self):
        start = perf_counter()
        prior = np.r_[PLACEMENT["target"][:2], CONFIG.bore_height_m]
        center = locate_fixture_circle(self.capture("top"), prior, SOCKET_RADIUS)
        # The single round socket constrains translation at its center. Its yaw is irrelevant.
        elapsed = perf_counter() - start
        return FixtureFit(0., center[:2] - prior[:2], 0., elapsed), elapsed


def open_peg_workcell(profile="nominal", *, occupied=False, obstruction_m=0.):
    fixture = PROFILES[profile]
    fixture = replace(fixture, top_offset=tuple(np.array(fixture.top_offset) + [0., 0., -.18]))
    xml, assets = build_peg_scene(fixture, occupied=occupied, obstruction_m=obstruction_m)
    return open_contact_scene(xml, assets, fixture, CONFIG, PLACEMENT, station_type=PegStation)
