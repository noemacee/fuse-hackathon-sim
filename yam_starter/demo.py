"""Two RGB-verified placements on a MuJoCo test fixture with a mocap tool."""

from contextlib import contextmanager

import numpy as np

from .core import Bounds, Marker, Pose, Step
from .rgb_station import mujoco_frame


SCENE = """
<mujoco>
  <visual><global offwidth="640" offheight="480"/></visual>
  <option timestep=".002" gravity="0 0 -9.81"/>
  <worldbody>
    <light pos="0 0 1" dir="0 0 -1" diffuse=".9 .9 .9"/>
    <geom type="plane" size="1 1 .1" rgba=".24 .24 .24 1"/>
    <camera name="top" pos="0 0 .82" xyaxes="1 0 0 0 1 0" fovy="45"/>
    <geom type="box" size=".022 .022 .001" pos=".063 .055 .001" rgba=".5 .5 .5 1" contype="0" conaffinity="0"/>
    <geom type="box" size=".022 .022 .001" pos="-.064 .059 .001" rgba=".5 .5 .5 1" contype="0" conaffinity="0"/>
    <body name="tcp" mocap="true" pos="0 0 .19">
      <camera name="wrist" pos=".13 -.055 .38" xyaxes="1 0 0 0 1 0" fovy="64"/>
    </body>
    <body name="pink" pos="-.070 -.066 .015">
      <freejoint/>
      <geom type="box" size=".014 .014 .013" rgba=".22 .22 .22 1"/>
      <geom type="box" pos="0 0 .0131" size=".009 .009 .0001" rgba="1 .02 1 1" contype="0" conaffinity="0"/>
    </body>
    <body name="cyan" pos=".060 -.071 .015">
      <freejoint/>
      <geom type="box" size=".014 .014 .013" rgba=".22 .22 .22 1"/>
      <geom type="box" pos="0 0 .0131" size=".009 .009 .0001" rgba=".02 1 1 1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <equality>
    <weld name="hold_pink" body1="tcp" body2="pink" active="false" relpose="0 0 -.027 1 0 0 0"/>
    <weld name="hold_cyan" body1="tcp" body2="cyan" active="false" relpose="0 0 -.027 1 0 0 0"/>
  </equality>
</mujoco>
"""

BOUNDS = Bounds((-.22, -.22, .02), (.22, .22, .48))
STEPS = (
    Step("place pink", Marker((144, 110, 100), (163, 255, 255)), (.063, .055, .026), .014, (.008, .008), .09),
    Step("place cyan", Marker((81, 110, 100), (98, 255, 255)), (-.064, .059, .026), .014, (.008, .008), .09),
)


class DemoStation:
    def __init__(self, mj, renderer, model, data):
        self.mj, self.renderer, self.model, self.data = mj, renderer, model, data
        self.width = .06

    def physics(self, steps):
        self.mj.mj_step(self.model, self.data, nstep=steps)

    def read_pose(self):
        return Pose(tuple(self.data.mocap_pos[0]), tuple(self.data.mocap_quat[0]))

    def move_pose(self, pose):
        start = self.data.mocap_pos[0].copy()
        for fraction in np.linspace(0., 1., 35):
            self.data.mocap_pos[0] = start + fraction * (np.asarray(pose.xyz) - start)
            self.data.mocap_quat[0] = pose.wxyz
            self.physics(4)
        self.physics(50)
        return True

    def set_gripper(self, opened):
        self.data.eq_active[:] = 0
        self.width = .06 if opened else .0
        if not opened:
            point = self.data.mocap_pos[0] - [0., 0., .027]
            distances = [np.linalg.norm(self.data.body(name).xpos - point) for name in ("pink", "cyan")]
            if min(distances) < .012:
                self.data.eq_active[np.argmin(distances)] = 1
                self.width = .028
        self.physics(125)

    def jaw_width_m(self):
        return self.width

    def stop(self):
        pass

    def capture(self, role):
        return mujoco_frame(self.model, self.data, self.renderer, role)


@contextmanager
def demo_station():
    import mujoco

    model = mujoco.MjModel.from_xml_string(SCENE)
    data = mujoco.MjData(model)
    with mujoco.Renderer(model, width=640, height=480) as renderer:
        station = DemoStation(mujoco, renderer, model, data)
        station.physics(150)
        yield station, BOUNDS, STEPS
