# Fuse assembly practice in MuJoCo

This workcell follows the [public Fuse Robotics Hackathon walkthrough](https://hackathon.f.energy/#assembly). It has 19 movable parts, a fixture, two Franka Panda stand-ins, and three RGB views. The upper ring's integral lip passes through the middle plate into the lower ring's socket. One flat on the mating profile registers the tie-rod hole pattern. The geometry and robot selection are practice assumptions from the public illustration.

[Watch the full 19-step replay](fuse_male_female_trajectory.mp4)

![The lower socket, upper lip, and seated stack](fuse_male_female_alignment.png)

![Overview, left wrist, and right wrist RGB observations](fuse_scene_preview.png)

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and use Python 3.11 or 3.12. The lockfile pins both the simulator and its dependencies. The placement checks run without a renderer.

```bash
uv sync --project practice-env --locked --python 3.12
uv run --project practice-env --locked python verify_insertions.py
```

The validation seats the mock stack from a small lateral and rotational offset, then checks all 14 insertion paths against MuJoCo collision geometry. It also checks that offset paths contact their receivers.

## Run one closed-loop insertion

```bash
# No renderer or camera required
uv run --project practice-env --locked python tie_rod_trial.py --pose ground-truth

# Wrist RGB with a nominal fixture location and calibrated camera
mkdir -p outputs
MUJOCO_GL=egl uv run --project practice-env --locked python tie_rod_trial.py --pose wrist-rgb --wrist-image outputs/bore.png

# Optional metric depth refines the estimated top plane
MUJOCO_GL=egl uv run --project practice-env --locked python tie_rod_trial.py --pose wrist-rgb --depth
```

The trial starts with the stack fixtured and the rod already held. A simulated weld represents the initial grasp. The arm moves using robosuite's Cartesian controller, the rod participates in MuJoCo contact, and the trial checks that it stays seated after the weld is released and the arm retreats. Selecting `wrist-rgb` replaces the ground-truth mouth estimate with a bore fit in the wrist image. The estimated insertion axis comes from the fixture calibration in both wrist modes.

`insertion_skills.py` provides alignment and guarded insertion against a pose source and an arm interface. `wrist_bore.py` fits the visible opening near the nominal location using RGB contours, so the baseline has no learned segmentation dependency. The trial shifts the fixture slightly from its nominal location and uses ground truth for scoring.

### High and low alignment

High alignment moves the tip to an 18 mm hover above the estimated bore. If the tip stalls on contact near the entrance, low alignment holds a shallow downward command and tries lateral offsets within a 3 mm radius. The search uses a fixed random seed for its starting direction. It resumes insertion when the tip advances into the opening and stops if the search is exhausted or the force limit is exceeded. Search settings apply to the simulation trial.

```bash
# Inject an offset and exercise recovery
uv run --project practice-env --locked python tie_rod_trial.py --bias-mm 2.8

# Repeat with straight insertion only for comparison
uv run --project practice-env --locked python tie_rod_trial.py --bias-mm 2.8 --no-low-align
```

### Check the hole before moving

Each tie-rod step requests a specific fixture slot and size class. The ground-truth source checks the bore and fitted rods in the scene. The wrist source searches only near the requested slot and requires an opening of the expected projected size with a visible rim and a clear center. Optional depth can rule out a surface across the opening. An unconfirmed slot stops the step before alignment, so the skill never falls back to a neighboring hole.

Both of these wrist RGB cases should report rejection before motion.

```bash
MUJOCO_GL=egl uv run --project practice-env --locked python tie_rod_trial.py --pose wrist-rgb --case fitted
MUJOCO_GL=egl uv run --project practice-env --locked python tie_rod_trial.py --pose wrist-rgb --case wrong-size
```

```bash
uv run --project practice-env --locked pytest -q
```

## Render the replay and camera views

Run these commands on a headless Linux host with an NVIDIA driver and EGL available.

```bash
mkdir -p outputs
MUJOCO_GL=egl uv run --project practice-env --locked python fuse_demo.py --video outputs/assembly.mp4
MUJOCO_GL=egl uv run --project practice-env --locked python fuse_scene.py --preview outputs/cameras.png
```

The trajectory uses privileged simulator state, scripted grasps, and the simplified arms shown in the walkthrough. The interactive workcell uses the Panda arms.

## Use the RGB workcell

```python
import numpy as np

from fuse_scene import make_env
from rgb_practice import rgb_views

env = make_env()
try:
    views = rgb_views(env.reset())
    action_low, _ = env.action_spec
    observation, reward, done, info = env.step(np.zeros_like(action_low))
    views = rgb_views(observation)
finally:
    env.close()
```

`rgb_views` returns the fixed overview, left wrist, and right wrist as named `512 × 512 × 3` RGB arrays. The workcell supplies a scene and an action interface. Competition scoring and the event's hardware interface are still unverified.
