from gym.envs.registration import register

register(
    id="XiaoTian-v0",
    entry_point="custom_env.XiaoTian:XiaoTianEnv",
    max_episode_steps=1000,
    reward_threshold=6000.0,
)

# Self-driven learning ("newborn foal"): no termination on falling, random fallen
# starts, small task reward. Use with curiosity.AutoencoderCuriosityPolicy.
register(
    id="XiaoTianStand-v0",
    entry_point="custom_env.XiaoTianExplore:XiaoTianExploreEnv",
    max_episode_steps=1000,
    kwargs={"goal": "stand"},
)
register(
    id="XiaoTianWalk-v0",
    entry_point="custom_env.XiaoTianExplore:XiaoTianExploreEnv",
    max_episode_steps=1000,
    kwargs={"goal": "walk"},
)
register(
    id="XiaoTianCurious-v0",
    entry_point="custom_env.XiaoTianExplore:XiaoTianExploreEnv",
    max_episode_steps=1000,
    kwargs={"goal": "none"},
)
