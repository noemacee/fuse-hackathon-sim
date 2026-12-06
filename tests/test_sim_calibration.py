import json
from xml.etree.ElementTree import Element, SubElement, tostring

import numpy as np
from scipy.spatial.transform import Rotation

from yam_starter.contact_trial import open_contact_trial
from yam_starter.rgb_station import mujoco_frame
from yam_starter.sim_calibration import CameraCalibration, SimCalibration


def test_off_center_intrinsics_match_mujoco_rendering():
    import mujoco

    root = Element("mujoco")
    SubElement(SubElement(root, "visual"), "global", offwidth="320", offheight="240")
    world = SubElement(root, "worldbody")
    asset = SubElement(root, "asset")
    SubElement(asset, "material", name="red", rgba="1 0 0 1", emission="1")
    SubElement(world, "geom", type="sphere", size=".02", pos="0 0 1", material="red")
    k = np.array([[300., 0., 131.], [0., 280., 96.], [0., 0., 1.]])
    CameraCalibration(k, (320, 240)).add_camera(world, "top", np.eye(4))
    model = mujoco.MjModel.from_xml_string(tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, width=320, height=240) as renderer:
        frame = mujoco_frame(model, data, renderer, "top")
    pixels = frame.rgb.astype(float)
    red = np.argwhere(pixels[:, :, 0] > pixels[:, :, 1] + 70.)
    assert np.allclose(frame.intrinsics, k, atol=.001)
    assert np.allclose(frame.world_from_camera, np.eye(4))
    assert np.allclose(red.mean(axis=0)[::-1], [131, 96], atol=1.)


def test_fuse_loads_json_camera_mounts_and_per_camera_sizes(tmp_path):
    with open_contact_trial() as nominal:
        reference = {role: nominal.capture(role).world_from_camera for role in ("top", "wrist")}
        arm = nominal.data.body("arm")
        world_from_base = np.eye(4)
        world_from_base[:3, :3] = arm.xmat.reshape(3, 3)
        world_from_base[:3, 3] = arm.xpos
        pose = nominal.read_pose()
        world_from_tcp = np.eye(4)
        world_from_tcp[:3, :3] = Rotation.from_quat(pose.wxyz, scalar_first=True).as_matrix()
        world_from_tcp[:3, 3] = pose.xyz
    cameras = {
        "top": {"intrinsics": [[400, 0, 290], [0, 445, 220], [0, 0, 1]], "resolution_px": [600, 450]},
        "wrist": {"intrinsics": [[290, 0, 208], [0, 300, 145], [0, 0, 1]], "resolution_px": [420, 300]},
    }
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({
        "cameras": cameras,
        "base_from_top": (np.linalg.inv(world_from_base) @ reference["top"]).tolist(),
        "tcp_from_wrist": (np.linalg.inv(world_from_tcp) @ reference["wrist"]).tolist(),
        "base_from_board": np.eye(4).tolist(),
    }))
    with open_contact_trial(calibration=SimCalibration.load(path)) as calibrated:
        for role in cameras:
            frame = calibrated.capture(role)
            assert frame.rgb.shape[:2][::-1] == tuple(cameras[role]["resolution_px"])
            assert np.allclose(frame.intrinsics, cameras[role]["intrinsics"], atol=.001)
            assert np.allclose(frame.world_from_camera, reference[role], atol=1e-6)
