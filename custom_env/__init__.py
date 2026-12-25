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

# Changing form between crawl / walk / roll to cross varied terrain
# (see custom_env/XiaoTianMorph.py and morph_train.py).
# Low level: random commanded mode, flat ground or one obstacle segment, learns each form and the
# transformations between them.
register(
    id="XiaoTianMorph-v0",
    entry_point="custom_env.XiaoTianMorph:XiaoTianMorphEnv",
    max_episode_steps=500,
    kwargs={"segments": (0, 1)},
)
# High level: mixed courses (flat, rough, step, tunnel) to cross with mode choices.
register(
    id="XiaoTianMorphCourse-v0",
    entry_point="custom_env.XiaoTianMorph:XiaoTianMorphEnv",
    max_episode_steps=1500,
    kwargs={"segments": (2, 3), "mode_switch_prob": 0.0},
)

# Foal stage 1: stand up from a random fallen state (see custom_env/XiaoTianFoal.py, foal_train.py).
register(
    id="XiaoTianFoal-v0",
    entry_point="custom_env.XiaoTianFoal:XiaoTianFoalEnv",
    max_episode_steps=500,
)

# Seeing: camera on the head, random obstacle yard, glowing goal (see vision_nav.py).
register(
    id="XiaoTianVision-v0",
    entry_point="custom_env.XiaoTianVision:XiaoTianVisionEnv",
    max_episode_steps=2000,
)
