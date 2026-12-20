"""Run the official arm server in simulation with measured cameras."""

import argparse
import json
import runpy
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yam_starter.sim_calibration import CameraCalibration, OPTICAL_AXES, native_render_intrinsics, rigid_transform
from tools.arrange_loaded_fixtures import arrange_fixtures


def apply_photographed_arm(spec, raw_wrist=False):
    for geom in spec.geoms:
        if geom.meshname in {"link2", "link3"}:
            geom.rgba = [.88, .89, .9, 1.]
        elif geom.meshname in {"gripper", "tip_left", "tip_right"}:
            geom.rgba = [.045, .047, .052, 1.]

    camera = spec.camera("wrist")
    gripper = camera.parent
    orientation = Rotation.from_quat(camera.quat, scalar_first=True)
    if raw_wrist:
        orientation *= Rotation.from_rotvec([0, 0, np.pi])
    mount = gripper.add_frame(pos=camera.pos, quat=orientation.as_quat(scalar_first=True))
    box = mujoco.mjtGeom.mjGEOM_BOX
    cylinder = mujoco.mjtGeom.mjGEOM_CYLINDER
    # The physical camera is inverted. In the upright sim view the other
    # lens is 63 mm to the left of the active optical center.
    gripper.add_geom(name="zed_mini_housing", type=box, pos=[-.0315, 0, .01425],
                     size=[.06225, .01525, .01325], rgba=[.05, .052, .058, 1.],
                     contype=2, conaffinity=1, mass=0.).set_frame(mount)
    gripper.add_geom(name="zed_mini_bracket", type=box, pos=[-.0315, -.018, .033],
                     size=[.017, .018, .010], rgba=[.075, .076, .085, 1.],
                     contype=2, conaffinity=1, mass=0.).set_frame(mount)
    for name, x in (("active", 0.), ("other", -.063)):
        gripper.add_geom(name=f"zed_mini_{name}_lens", type=cylinder, pos=[x, 0, .001],
                         size=[.008, .001, 0], rgba=[.18, .23, .11, 1.],
                         contype=0, conaffinity=0, mass=0.).set_frame(mount)


def apply_cameras(spec, calibration):
    pose_keys = {"top": "base_from_top", "wrist": "tcp_from_wrist"}
    for role, entry in calibration["cameras"].items():
        pose_key = pose_keys[role]
        fit = CameraCalibration.from_json(entry, role)
        camera = spec.camera(role)
        k, (width, height) = fit.intrinsics, fit.resolution
        camera.resolution = fit.resolution
        camera.sensor_size = np.asarray(fit.resolution) * .0001
        camera.focal_pixel = [k[0, 0], k[1, 1]]
        camera.principal_pixel = [(width - 1) / 2 - k[0, 2], (height - 1) / 2 - k[1, 2]]
        if pose_key in calibration:
            pose = rigid_transform(calibration[pose_key], pose_key)
            if role == "wrist":
                model = spec.compile()
                site = model.site("grasp_site")
                if site.bodyid[0] != model.camera(role).bodyid[0]:
                    raise ValueError("The official wrist camera and grasp site must share a body")
                gripper_from_tcp = np.eye(4)
                gripper_from_tcp[:3, :3] = Rotation.from_quat(site.quat, scalar_first=True).as_matrix()
                gripper_from_tcp[:3, 3] = site.pos
                pose = gripper_from_tcp @ pose
            camera.pos = pose[:3, 3]
            camera.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
            camera.quat = Rotation.from_matrix(pose[:3, :3] @ OPTICAL_AXES).as_quat(scalar_first=True)
    return spec


def register_table(spec, table, calibration):
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:6] = table["q"]
    mujoco.mj_forward(model, data)
    wrist = model.camera("wrist").id
    raw_from_upright = np.diag([-1., -1., 1.])
    base_from_raw = np.eye(4)
    base_from_raw[:3, :3] = data.cam_xmat[wrist].reshape(3, 3) @ OPTICAL_AXES @ raw_from_upright
    base_from_raw[:3, 3] = data.cam_xpos[wrist]
    raw_from_plane = rigid_transform(table["camera_from_plane"]["wrist"], "wrist_from_plane")
    guess = base_from_raw @ raw_from_plane
    base_from_plane = np.eye(4)
    yaw = np.arctan2(guess[1, 0], guess[0, 0])
    base_from_plane[:3, :3] = Rotation.from_rotvec([0., 0., yaw]).as_matrix()
    base_from_plane[:2, 3] = guess[:2, 3]
    if "base_from_plane" in table:
        base_from_plane = rigid_transform(table["base_from_plane"], "base_from_plane")

    base_from_tcp = np.eye(4)
    base_from_tcp[:3, :3] = Rotation.from_quat(table["tcp"]["wxyz"], scalar_first=True).as_matrix()
    base_from_tcp[:3, 3] = table["tcp"]["xyz"]
    tcp_from_upright = np.linalg.inv(base_from_tcp) @ base_from_plane @ np.linalg.inv(raw_from_plane)
    tcp_from_upright[:3, :3] = tcp_from_upright[:3, :3] @ raw_from_upright
    top_from_plane = rigid_transform(table["camera_from_plane"]["top"], "top_from_plane")
    cameras = table.get("preview_cameras", {"wrist": calibration["cameras"]["wrist"],
                                             "top": table["overhead_work_surface_projection"]})
    wrist_fit = dict(cameras["wrist"])
    k = np.array(wrist_fit.get("rectified_intrinsics", wrist_fit["intrinsics"]))
    k[:2, 2] = np.array(wrist_fit["resolution_px"]) - 1 - k[:2, 2]
    wrist_fit["intrinsics"] = k.tolist()
    top_fit = dict(cameras["top"])
    top_fit["intrinsics"] = top_fit.get("rectified_intrinsics", top_fit["intrinsics"])
    calibration["cameras"] = {**calibration["cameras"], "wrist": wrist_fit,
                              "top": top_fit}
    calibration["base_from_top"] = (base_from_plane @ np.linalg.inv(top_from_plane)).tolist()
    calibration["tcp_from_wrist"] = tcp_from_upright.tolist()
    calibration["wrist_image_orientation"] = "upright-left"
    return base_from_plane


def apply_table(spec, table, base_from_plane):
    board = spec.worldbody.add_body(name="fixed_tag_layout", pos=base_from_plane[:3, 3],
                                    quat=Rotation.from_matrix(base_from_plane[:3, :3]).as_quat(scalar_first=True))
    box = mujoco.mjtGeom.mjGEOM_BOX
    no_contact = dict(contype=0, conaffinity=0, mass=0.)
    spec.geom("table").rgba = [.88, .88, .86, 1.]
    if table.get("clear_mat") and any(obj.name == "bin" for obj in spec.bodies):
        # Keep the official parts available in a staging area past the mat.
        deck = spec.geom("table")
        deck.size[0] += .16
        deck.pos[0] += .16
        for obj in spec.bodies:
            if obj.name == "bin" or obj.name.startswith("piece_"):
                obj.pos[0] += .38
        for name in ("plate_cream", "plate_grey"):
            spec.geom(name).pos[0] += .46
    if "mat" in table:
        mat = table["mat"]
        board.add_geom(name="black_work_mat", type=box, pos=[*mat["center_m"], -.00035],
                       size=[*(np.asarray(mat["size_m"]) / 2), .00055],
                       quat=Rotation.from_rotvec([0., 0., mat["yaw_rad"]]).as_quat(scalar_first=True),
                       rgba=[.032, .034, .037, 1.], **no_contact)
    spec.add_material(name="tag_paper", rgba=[.85, .85, .85, 1.], emission=.55)
    spec.add_material(name="tag_ink", rgba=[.018, .018, .018, 1.], emission=.25)
    width = table["black_square_m"]
    cell = width / 8
    for tag, (x, y, yaw) in table["tags"].items():
        frame = board.add_frame(pos=[x, y, 0.],
                                quat=Rotation.from_rotvec([0., 0., yaw]).as_quat(scalar_first=True))
        board.add_geom(name=f"tag_{tag}_paper", type=box, pos=[0., 0., .00025],
                       size=[width * .5625, width * .5625, .00010],
                       material="tag_paper", **no_contact).set_frame(frame)
        for row, col in np.argwhere(np.asarray(table["patterns"][tag]) == 0):
            board.add_geom(type=box, pos=[(col-3.5)*cell, (3.5-row)*cell, .00038],
                           size=[cell/2, cell/2, .00003], material="tag_ink", **no_contact).set_frame(frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official_sim", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--rig", type=Path, help="AprilTag rig solve in the official arm base and grasp-site frames")
    parser.add_argument("--table", type=Path, help="Measured tag layout and camera registration at one stationary pose")
    parser.add_argument("--native-preview", type=Path, help="Lens profile used by YAM_SIM_NATIVE_CAMERAS")
    parser.add_argument("--loaded-fixtures", type=Path, help="Fixture placement in the table's AprilTag frame")
    parser.add_argument("--asset-bank", type=Path, default=Path("outputs/official-asset-bank"))
    parser.add_argument("--photographed-arm", action="store_true", help="White covers and an estimated ZED Mini mount")
    parser.add_argument("--captured-arm-start", action="store_true", help="Start the simulated arm at the saved table capture pose")
    parser.add_argument("--port", type=int, default=8108)
    parser.add_argument("--layout", default="bin", choices=("bin", "kit"))
    args = parser.parse_args()
    if args.rig and args.table:
        parser.error("Choose the independent rig solve or the single-pose table registration")
    if args.loaded_fixtures and not args.table:
        parser.error("--loaded-fixtures requires the AprilTag table configuration")
    if args.captured_arm_start and not args.table:
        parser.error("--captured-arm-start requires the saved table capture")
    calibration = json.loads(args.calibration.read_text())
    table = json.loads(args.table.read_text()) if args.table else None
    fixtures = json.loads(args.loaded_fixtures.read_text()) if args.loaded_fixtures else None
    native_cameras = json.loads(args.native_preview.read_text())["cameras"] if args.native_preview else {}
    if args.rig:
        rig = json.loads(args.rig.read_text())
        for key in ("base_from_top", "tcp_from_wrist", "wrist_image_orientation"):
            if key in rig:
                calibration[key] = rig[key]
    sim_root = args.official_sim.resolve()
    sys.path.insert(0, str(sim_root))
    from yam_sim import scene
    from yam_sim.backends.sim import SimBackend

    original_build = scene.build_model
    original_reset = SimBackend.reset

    def reset_from_capture(backend, seed=None):
        original_reset(backend, seed)
        joints = [backend.model.joint(f"joint{i}").qposadr[0] for i in range(1, 7)]
        actuators = [backend.model.actuator(f"joint{i}").id for i in range(1, 7)]
        backend.data.qpos[joints] = table["q"]
        backend.data.ctrl[actuators] = table["q"]
        backend.data.qvel[:] = 0.
        mujoco.mj_forward(backend.model, backend.data)

    def build_model(config=None):
        spec = scene.build_spec(config)
        if table:
            base_from_plane = register_table(spec, table, calibration)
            apply_table(spec, table, base_from_plane)
            if fixtures:
                arrange_fixtures(spec, args.asset_bank.resolve(), fixtures, base_from_plane)
        for role, profile in native_cameras.items():
            calibration["cameras"][role] = {**profile, "intrinsics": native_render_intrinsics(profile).tolist()}
        apply_cameras(spec, calibration)
        if args.photographed_arm:
            apply_photographed_arm(spec, raw_wrist=calibration.get("wrist_image_orientation") == "raw-left")
        return spec.compile()

    scene.build_model = build_model
    if args.captured_arm_start:
        SimBackend.reset = reset_from_capture
    server = sim_root / "scripts" / "arm_server.py"
    sys.argv = [str(server), "--sim", "--port", str(args.port), "--layout", args.layout]
    try:
        runpy.run_path(str(server), run_name="__main__")
    finally:
        scene.build_model = original_build
        SimBackend.reset = original_reset


if __name__ == "__main__":
    main()
