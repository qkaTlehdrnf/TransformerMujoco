from gym.envs.registration import register

register(
    id="XiaoTianWheel-v0",
    entry_point="wheel_robot.XiaoTian:XiaoTianEnv",
    max_episode_steps=1000,
    reward_threshold=6000.0,
)
