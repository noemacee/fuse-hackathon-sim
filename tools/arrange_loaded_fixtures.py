"""Stage measured assets in their holders on the AprilTag table."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


SCREW_STAND_HOLES_M = {
    "screw_stand": (0., (-.032, -.0107, .0107, .032)),
    "stand2": (.000013, (-.070463, -.023463, .023537, .070537)),
}
SCREW_STAND_HEIGHT_M = .032
BOLT_LENGTH_M = .05617


def screw_slot_xy(stand, asset):
    x, holes = SCREW_STAND_HOLES_M[asset]
    offset = np.column_stack((np.full(len(holes), x), -np.asarray(holes)))
    rotation = Rotation.from_euler("z", stand["yaw_deg"], degrees=True).as_matrix()[:2, :2]
    return np.asarray(stand["center_m"]) + offset @ rotation.T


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
    if layout.get("snapshot_only"):
        for body in list(spec.bodies):
            if body.name == "bin" or body.name.startswith("piece_"):
                spec.delete(body)
        for geom in list(spec.geoms):
            if geom.name in ("plate_cream", "plate_grey"):
                spec.delete(geom)

    def place(relative_file, name, center, rotation=up, tracked=False):
        pose = np.eye(4)
        pose[:3, :3] = rotation.as_matrix()
        pose[:3, 3] = center
        place_asset(spec, asset_bank / relative_file, name, base_from_plane @ pose, tracked=tracked)

    stand_asset = layout.get("screw_stand_asset", "stand2")
    slots_per_stand = len(SCREW_STAND_HOLES_M[stand_asset][1])
    for row, stand in enumerate(layout["screw_stands"]):
        x, y = stand["center_m"]
        screw_rotation = Rotation.from_euler("z", stand["yaw_deg"], degrees=True)
        stand_rotation = screw_rotation * heads_down
        place(f"fixtures/{stand_asset}/{stand_asset}.xml", f"screw_stand_{row}",
              (x, y, SCREW_STAND_HEIGHT_M), stand_rotation)
        # The deck guides the long shafts, whose tips rest on the table.
        bolt_z = BOLT_LENGTH_M / 2 + .0004
        for slot, xy in enumerate(screw_slot_xy(stand, stand_asset)):
            if slot not in stand.get("occupied_slots", range(slots_per_stand)):
                continue
            place("bolt/bolt.xml", f"piece_bolt_{row*slots_per_stand+slot}", (*xy, bolt_z),
                  screw_rotation, tracked=True)

    holder = layout["brass_holder"]
    x, y = holder["center_m"]
    heading = Rotation.from_euler("z", holder["yaw_deg"], degrees=True)
    place("fixtures/brass_holder/brass_holder.xml", "brass_holder", (x, y, 0.), heading)
    # Rest the lower ball near the mat so the off-center pin mass cannot roll the disk out of its cradle.
    vertical = (heading * Rotation.from_euler("x", holder.get("plate_roll_deg", 30), degrees=True)
                * Rotation.from_euler("y", 90, degrees=True))
    place("midplane/midplane_photo_pins.xml", "piece_midplane_0", (x, y, holder.get("plate_center_height_m", .0505)),
          vertical, tracked=True)
    enclosure = Rotation.from_euler("z", layout.get("enclosure_yaw_deg", 0), degrees=True)
    place("enclosure/enclosure.xml", "piece_enclosure_0", (*layout["enclosure_center_m"], .04251/2 + .0004),
          enclosure, tracked=True)
    for index, part in enumerate(layout.get("extra_enclosures", []), 1):
        rotation = Rotation.from_euler("z", part["yaw_deg"], degrees=True)
        if part.get("upside_down"):
            rotation *= heads_down
        place("enclosure/enclosure.xml", f"piece_snapshot_enclosure_{index}",
              (*part["center_m"], .04251/2 + .0004), rotation, tracked=True)
    place("main_electrode/main_electrode.xml", "piece_main_electrode_0",
          (*layout["main_electrode_center_m"], .0419/2 + .0004), heads_down, tracked=True)
    for index, xy in enumerate(layout.get("extra_main_electrodes_m", []), 1):
        place("main_electrode/main_electrode.xml", f"piece_snapshot_electrode_{index}",
              (*xy, .0419/2 + .0004), heads_down, tracked=True)
