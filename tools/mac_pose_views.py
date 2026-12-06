"""Render a few views of the nominal YAM model from measured joint angles."""

from xml.etree import ElementTree

import cv2
import mujoco
import numpy as np

from tools.mac_yam_pose import MODEL

VIEWS = {"oblique": (135, -27), "side": (90, -10), "above": (90, -89)}


class PoseViews:
    def __init__(self):
        xml = ElementTree.parse(MODEL)
        xml.find("compiler").set("meshdir", str(MODEL.parent / "assets"))
        ElementTree.SubElement(xml.find("asset"), "texture", name="preview_sky", type="skybox",
                               builtin="gradient", rgb1=".94 .95 .97", rgb2=".82 .85 .90",
                               width="128", height="128")
        self.model = mujoco.MjModel.from_xml_string(ElementTree.tostring(xml.getroot(), encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.qpos = [self.model.jnt_qposadr[self.model.joint(f"joint{i}").id] for i in range(1, 7)]
        self.links = [self.model.body(f"link_{i}").id for i in range(1, 7)]
        self.model.vis.headlight.ambient[:] = [.60, .60, .60]
        self.model.vis.headlight.diffuse[:] = [.75, .75, .75]
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3] = False
        self.options.sitegroup[4] = True
        self.model.site_rgba[:, 3] = 0
        marker = self.model.site("grasp_site").id
        self.model.site_rgba[marker] = [.04, .44, .95, 1.]
        self.model.site_size[marker] = .014
        camera_body = self.model.body("wrist_camera")
        start = int(self.model.body_geomadr[camera_body.id])
        count = int(self.model.body_geomnum[camera_body.id])
        self.model.geom_group[start:start + count] = 5
        self.options.geomgroup[5] = False
        self.renderer = mujoco.Renderer(self.model, height=360, width=600)
        self.pose_key = None
        self.images = {}

    def close(self):
        self.renderer.close()

    def render(self, joints):
        key = tuple(round(value, 1) for value in joints)
        if key == self.pose_key:
            return self.images
        self.data.qpos[self.qpos] = np.deg2rad(joints)
        mujoco.mj_forward(self.model, self.data)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        points = np.vstack(([0., 0., 0.], self.data.xpos[self.links], self.data.site("grasp_site").xpos))
        center = (points.max(axis=0) + points.min(axis=0)) / 2
        camera.lookat[:] = center
        camera.distance = max(.55, 3.2 * np.linalg.norm(points - center, axis=1).max())
        images = {}
        for name, (azimuth, elevation) in VIEWS.items():
            camera.azimuth, camera.elevation = azimuth, elevation
            self.renderer.update_scene(self.data, camera=camera, scene_option=self.options)
            bgr = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
            ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 87])
            if ok:
                images[name] = jpeg.tobytes()
        self.images, self.pose_key = images, key
        return images
