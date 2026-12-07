"""Stage measured assets in their holders on the AprilTag table."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


STAND2_HOLE_Y_M = (-.070463, -.023463, .023537, .070537)
STAND2_HEIGHT_M = .032
BOLT_LENGTH_M = .05617


def place_asset(spec, filename, name, plane_from_asset, *, tracked=False):
    asset = mujoco.MjSpec.from_file(str(filename))
    asset.option.gravity = spec.option.gravity
    asset.option.timestep = spec.option.timestep
    body = asset.bodies[1]
    body.name = "body"
    if tracked:
        asset.joints[0].name = "free"
        old = spec.body(name)
        if old is not None:
            spec.delete(old)
    # Resolve each asset's mesh directory before attaching it to the station.
    for mesh in asset.meshes:
        mesh.file = str(filename.parent / mesh.file)
    frame = spec.worldbody.add_frame(pos=plane_from_asset[:3, 3],
                                     quat=Rotation.from_matrix(plane_from_asset[:3, :3]).as_quat(scalar_first=True))
    prefix = f"{name}_loaded_"
    spec.attach(asset, prefix=prefix, frame=frame)
    spec.body(prefix + "body").name = name
    if tracked:
        spec.joint(prefix + "free").name = name


def arrange_fixtures(spec, asset_bank, layout, base_from_plane):
    up = Rotation.identity()
    heads_down = Rotation.from_euler("x", 180, degrees=True)

    def place(relative_file, name, center, rotation=up, tracked=False):
        pose = np.eye(4)
        pose[:3, :3] = rotation.as_matrix()
        pose[:3, 3] = center
        place_asset(spec, asset_bank / relative_file, name, base_from_plane @ pose, tracked=tracked)

    for row, stand in enumerate(layout["screw_stands"]):
        x, y = stand["center_m"]
        screw_rotation = Rotation.from_euler("z", stand["yaw_deg"], degrees=True)
        stand_rotation = screw_rotation * heads_down
        place("fixtures/stand2/stand2.xml", f"screw_stand_{row}", (x, y, STAND2_HEIGHT_M), stand_rotation)
        # The deck guides the long shafts, whose tips rest on the table.
        bolt_z = BOLT_LENGTH_M / 2 + .0004
        for slot, hole_y in enumerate(STAND2_HOLE_Y_M):
            center = np.array([x, y, bolt_z]) + stand_rotation.apply([.000013, hole_y, 0.])
            place("bolt/bolt.xml", f"piece_bolt_{row*len(STAND2_HOLE_Y_M)+slot}", center,
                  screw_rotation, tracked=True)

    holder = layout["brass_holder"]
    x, y = holder["center_m"]
    heading = Rotation.from_euler("z", holder["yaw_deg"], degrees=True)
    place("fixtures/brass_holder/brass_holder.xml", "brass_holder", (x, y, 0.), heading)
    # Rest the lower ball near the mat so the off-center pin mass cannot roll the disk out of its cradle.
    vertical = heading * Rotation.from_euler("x", 30, degrees=True) * Rotation.from_euler("y", 90, degrees=True)
    place("midplane/midplane_photo_pins.xml", "piece_midplane_0", (x, y, .0505), vertical, tracked=True)
    place("enclosure/enclosure.xml", "piece_enclosure_0", (*layout["enclosure_center_m"], .04251/2 + .0004), tracked=True)
    place("main_electrode/main_electrode.xml", "piece_main_electrode_0",
          (*layout["main_electrode_center_m"], .0419/2 + .0004), heads_down, tracked=True)
