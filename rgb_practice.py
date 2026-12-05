import numpy as np
import robosuite as suite


CAMERAS = {
    "overview": "agentview",
    "left_wrist": "robot0_eye_in_hand",
    "right_wrist": "robot1_eye_in_hand",
}
IMAGE_SIZE = 256
IMAGE_OBSERVATIONS = {f"{camera}_image" for camera in CAMERAS.values()}


def make_env():
    suite.macros.IMAGE_CONVENTION = "opencv"
    env = suite.make(
        "TwoArmPegInHole",
        robots=["Panda", "Panda"],
        env_configuration="opposed",
        use_camera_obs=True,
        use_object_obs=False,
        has_renderer=False,
        has_offscreen_renderer=True,
        camera_names=list(CAMERAS.values()),
        camera_heights=IMAGE_SIZE,
        camera_widths=IMAGE_SIZE,
        camera_depths=False,
        camera_segmentations=None,
        seed=42,
    )
    for name in env.observation_names - IMAGE_OBSERVATIONS:
        env.modify_observable(name, "active", False)
    return env


def rgb_views(observation):
    return {name: observation[f"{camera}_image"] for name, camera in CAMERAS.items()}


if __name__ == "__main__":
    env = make_env()
    try:
        initial = env.reset()
        assert IMAGE_OBSERVATIONS <= set(initial) <= IMAGE_OBSERVATIONS | {"image-state"}
        before = rgb_views(initial)
        action_low, action_high = env.action_spec
        action = np.clip(np.zeros_like(action_low), action_low, action_high)
        for _ in range(5):
            observation, _, _, _ = env.step(action)
        assert set(observation) == set(initial)
        after = rgb_views(observation)
        for name, frame in after.items():
            assert frame.shape == before[name].shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
            assert frame.dtype == before[name].dtype == np.uint8
            assert frame.min() < frame.max()
            print(f"{name}: {frame.shape}, {frame.dtype}")
        assert not np.array_equal(after["left_wrist"], after["right_wrist"])
    finally:
        env.close()
