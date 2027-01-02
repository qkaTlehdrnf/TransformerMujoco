# TransformerMujoco

MuJoCo simulation and reinforcement learning for the XiaoTian transformer robot
(Onshape → URDF → MJCF, 4 legs × 5 joints = 20 torque motors).

| Folder | What it is |
| --- | --- |
| `custom_env/` | Gym env `custom_env:XiaoTian-v0` (walking mode, 20 motors) |
| `wheel_robot/` | Gym env `wheel_robot:XiaoTianWheel-v0` (wheel mode, 12 motors) |
| `tianshou_test.py` | DDPG / SAC training with Tianshou |
| `tianshou_test.ipynb`, `mujoco.ipynb` | Earlier experiments, kept as a record (they predate the fixes) |
| `curiosity.py` | Autoencoder curiosity: novelty bonus = reconstruction error of the robot's posture |
| `explore_eval.py` | Measures how often a trained policy stands and saves a GIF |
| `tools/make_home_keyframe.py` | Regenerates the resting start pose after the model changes |

## Install

```bash
pip install "gym[mujoco]==0.26.2" "mujoco>=2.3.1,<3" "tianshou==0.4.11" "numpy<1.24" tensorboard torch
```

mujoco-py is not needed. The tianshou source edits described in `secret.md`
are no longer needed either.

## Train

Run from the repository root so that `custom_env` can be imported:

```bash
python tianshou_test.py --algo sac            # or --algo ddpg
tensorboard --logdir log
python tianshou_test.py --algo sac --watch log/sac/policy.pth
```

## Self-driven learning ("newborn foal")

The robot learns like a foal: it moves, notices when nothing new happens, tries a
different movement, and slowly ends up doing what we want (stand up, then walk).

- `curiosity.py` trains an autoencoder online on the postures the robot reaches
  (torso height, orientation, 20 joint angles). Reconstruction error is the
  novelty bonus: high = unfamiliar, low = "already adapted", so repeating the same
  thing stops paying and the policy tries something else.
- The bonus weight decays from 1.0 to 0.1 (`--ae-decay-updates`), so a small task
  reward takes over later.
- Task envs (no termination on falling, half of the episodes start from a random
  fallen pose):
  - `XiaoTianStand-v0`: reward = righting term (0..0.3, for turning upright even
    while lying down) + rise from resting height (9 cm) towards 20 cm × uprightness
  - `XiaoTianWalk-v0`: the original forward-velocity reward, scaled by how well it stands
  - `XiaoTianCurious-v0`: no task reward, curiosity only
- The original forward velocity + survival reward is still `XiaoTian-v0`.

```bash
python tianshou_test.py --algo sac --env XiaoTianStand-v0 --curiosity --epochs 50
MUJOCO_GL=egl python explore_eval.py --env XiaoTianStand-v0 --curiosity \
    --policy log/XiaoTianStand-v0/sac_curious/policy.pth --gif stand.gif
```

## Model notes

- Every motor has `ctrlrange="-5 5"` (N·m). Set it to the real servo stall torque.
- Every joint gets `armature=0.01`, `damping=0.1`; the exported links are too light
  for stable torque control without it.
- Episodes start from `<key name="home">`, the pose the robot rests in on the floor
  with no torque. After changing the model, run
  `python tools/make_home_keyframe.py custom_env/assets/scene.xml custom_env/assets/mjmodel.xml`.
- The episode ends when the torso's centre of mass drops below 5 cm or the torso
  tilts more than 60° (`healthy_z_range`, `min_upright`).

## Onshape export

`onshape-to-robot` reads the API keys from the environment, not from `config.json`:

```bash
export ONSHAPE_API=https://cad.onshape.com
export ONSHAPE_ACCESS_KEY=...
export ONSHAPE_SECRET_KEY=...
```

## Changing form ("transformer" locomotion)

The robot has three forms: `crawl` (legs flat, 7.7 cm tall, fits under low
ceilings), `walk` (legged) and `roll` (the legs on each side close into a ring,
the `wheel_robot/` shape, and the robot rolls). A two-level policy learns to move
in each form, to transform between them, and to choose the form from a terrain
scan on courses with bumps, steps and tunnels. Design, reward and architecture:
[docs/morph.md](docs/morph.md).

```bash
python tools/make_morph_model.py        # only after changing the robot model
python morph_train.py low --epochs 200  # stage 1: gaits + transformations
python morph_train.py high --low log/morph/low/policy.pth
python morph_train.py eval --low log/morph/low/policy.pth --high log/morph/high/policy.pth --gif course.gif
```
