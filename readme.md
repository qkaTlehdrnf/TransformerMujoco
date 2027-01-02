# TransformerMujoco

MuJoCo simulation and reinforcement learning for the XiaoTian transformer robot
(Onshape → URDF → MJCF, 4 legs × 5 joints = 20 torque motors).

| Folder | What it is |
| --- | --- |
| `custom_env/` | Gym env `custom_env:XiaoTian-v0` (walking mode, 20 motors) |
| `wheel_robot/` | Gym env `wheel_robot:XiaoTianWheel-v0` (wheel mode, 12 motors) |
| `tianshou_test.py` | DDPG / SAC training with Tianshou |
| `tianshou_test.ipynb`, `mujoco.ipynb` | Earlier experiments, kept as a record (they predate the fixes) |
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
